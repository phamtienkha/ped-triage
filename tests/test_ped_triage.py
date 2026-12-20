"""Automated verification & GEMINI.md Section 5 sanity tests for ped-triage."""
import numpy as np
import pytest

import ped_triage as pt


def test_benchmark_loads_complete_80_and_60():
    df80 = pt.load_benchmark("full80")
    df60 = pt.load_benchmark("modern60")
    assert len(df80) == 80
    assert int(df80["fda_approved"].sum()) == 40
    assert len(df60) == 60
    assert int(df60["fda_approved"].sum()) == 20
    assert df80["can_smi"].notna().all()


def test_exact_m13_reproduction():
    ax1 = pt.evaluate_model(pt.compute_m13_axis1_score, endpoint="infant_dose_shift", subset="full80")
    dk_ind = pt.evaluate_model(pt.compute_m13_dk_zerotrain_score, endpoint="fda_approval", subset="full80")
    ax2_ind = pt.evaluate_model(pt.compute_m13_axis2_safety_score, endpoint="fda_approval", subset="modern60")
    dk_orig = pt.evaluate_model(lambda d: pt.compute_m13_dk_zerotrain_score(d, inductive=False), endpoint="fda_approval", subset="full80")

    assert ax1["auroc"] == pytest.approx(0.8967, abs=0.002)
    assert dk_ind["auroc"] == pytest.approx(0.6981, abs=0.002)
    assert ax2_ind["auroc"] == pytest.approx(0.6925, abs=0.002)
    assert dk_orig["auroc"] == pytest.approx(0.6819, abs=0.002)
    # Single-molecule inductive invariance: scoring row 0 alone must equal scoring row 0 inside full80
    df80 = pt.load_benchmark("full80")
    s_batch = pt.compute_m13_dk_zerotrain_score(df80, inductive=True)[0]
    s_single = pt.compute_m13_dk_zerotrain_score(df80.iloc[[0]], inductive=True)[0]
    assert s_single == pytest.approx(s_batch, abs=1e-12)
    # Shuffled null controls must be near chance (0.50)
    assert 0.40 <= ax1["shuffled_null_5seed_mean"] <= 0.60
    assert 0.40 <= dk_ind["shuffled_null_5seed_mean"] <= 0.60


def test_section5_sanity_perfect_and_random():
    oracle = pt.evaluate_model(lambda d: d["fda_approved"].values, endpoint="fda_approval", subset="full80")
    assert oracle["auroc"] == 1.0

    rng = np.random.default_rng(123)
    rand = pt.evaluate_model(lambda d: rng.random(len(d)), endpoint="fda_approval", subset="full80")
    assert 0.35 <= rand["auroc"] <= 0.65


def test_three_line_smiles_triage_age_inversion():
    # Venetoclax-like high-MW CYP3A4 substrate (violates Lipinski Ro5, FDA pediatric-used)
    larotrectinib_smi = "O=C(Nc1ccc2c(c1)nccn2)N1CCC[C@H]1c1cc(F)ccc1F"
    inf = pt.triage_smiles(larotrectinib_smi, targets=["NTRK1", "NTRK2", "NTRK3"], age_yr=0.5, fm_cyp3a4=0.85, t_half_hr=2.9)
    adol = pt.triage_smiles(larotrectinib_smi, targets=["NTRK1", "NTRK2", "NTRK3"], age_yr=15.0, fm_cyp3a4=0.85, t_half_hr=2.9)

    assert inf["axis1_pbpk_disposition"]["cl_ratio_vs_adult"] < adol["axis1_pbpk_disposition"]["cl_ratio_vs_adult"]
    assert inf["axis1_pbpk_disposition"]["requires_age_dose_adjustment"] is True
    assert adol["axis1_pbpk_disposition"]["requires_age_dose_adjustment"] is False
    assert inf["age_bracket"] == "infant_lt2y"
    assert adol["age_bracket"] == "adolescent_12_18y"


def test_expanded_openfda_92_and_72():
    df92 = pt.load_benchmark("full92")
    df72 = pt.load_benchmark("modern72")
    assert len(df92) == 92 and int(df92["fda_approved"].sum()) == 52
    assert len(df72) == 72 and int(df72["fda_approved"].sum()) == 32
    r72 = pt.evaluate_model(pt.compute_m13_axis2_safety_score, endpoint="fda_approval", subset="modern72")
    r92 = pt.evaluate_model(pt.compute_m13_dk_zerotrain_score, endpoint="fda_approval", subset="full92")
    assert r72["auroc"] == pytest.approx(0.7195, abs=0.002)
    assert r72["ci95_lo"] >= 0.56
    assert r92["auroc"] == pytest.approx(0.7024, abs=0.002)


def test_leaderboard_holm_significance():
    lb = pt.benchmark_leaderboard("full80")
    fda_rows = lb[lb["endpoint"] == "fda_approval"]
    static_rows = fda_rows[fda_rows["method"].str.startswith("Static:")]
    assert (static_rows["p_holm"] <= 0.015).all()
