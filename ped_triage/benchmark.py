"""Standardized 80-drug Pediatric Oncology Triage Benchmark & Leaderboard Evaluator."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_SEEDS = (42, 137, 2026, 31415, 99991)

# Frozen strictly inductive background scaling constants computed on 323 disjoint PRISM drugs
# (ZERO overlap with the 80-drug clinical benchmark; enables single-molecule scoring without test stats)
FROZEN_BG_STATS = {
    "pan_ess_max": (0.150303, 0.299141),
    "postnatal_plus_bm_burden": (5.564824, 2.081617),
    "infant_unbound_auc_surge": (1.528089, 0.104261),
    "log_thalf": (2.5, 1.1),
}


def load_benchmark(subset: str = "full80") -> pd.DataFrame:
    """Load the locked pediatric oncology benchmark corpus.

    Args:
        subset: 'full80' (original 40 FDA + 40 failures),
                'modern60' (original 20 modern FDA + 40 failures),
                'full92' (expanded with 12 openFDA-verified modern approvals: 52 FDA + 40 failures),
                'modern72' (expanded modern targeted: 32 FDA + 40 failures).
    """
    if subset in ("full92", "modern72"):
        path = DATA_DIR / "pediatric_clinical_corpus_92.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Bundled 92-drug corpus not found at {path}")
        df = pd.read_parquet(path)
        return df.copy() if subset == "full92" else df[df["drug_class"] != "SOC_Chemo"].reset_index(drop=True)
    path = DATA_DIR / "pediatric_clinical_corpus_80.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Bundled benchmark corpus not found at {path}")
    df = pd.read_parquet(path)
    if subset == "full80":
        return df.copy()
    if subset == "modern60":
        return df[df["drug_class"] != "SOC_Chemo"].reset_index(drop=True)
    raise ValueError(f"Unknown subset={subset!r}; choose 'full80', 'modern60', 'full92', or 'modern72'.")


def bootstrap_auc_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score, dtype=float)
    auc_obs = float(roc_auc_score(y_true, y_score))
    n = len(y_true)
    aucs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    return {
        "auroc": round(auc_obs, 4),
        "ci95_lo": round(float(np.percentile(aucs, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(aucs, 97.5)), 4),
    }


def paired_auc_diff_p(
    y_true: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    score_a = np.asarray(score_a, dtype=float)
    score_b = np.asarray(score_b, dtype=float)
    diff_obs = float(roc_auc_score(y_true, score_a) - roc_auc_score(y_true, score_b))
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        diffs.append(float(roc_auc_score(y_true[idx], score_a[idx]) - roc_auc_score(y_true[idx], score_b[idx])))
    diffs_arr = np.asarray(diffs)
    p_two = 2.0 * min(float((diffs_arr <= 0).mean()), float((diffs_arr >= 0).mean()))
    p_two = max(p_two, 1.0 / (len(diffs_arr) + 1))
    return {
        "delta_auroc": round(diff_obs, 4),
        "ci95_lo": round(float(np.percentile(diffs_arr, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(diffs_arr, 97.5)), 4),
        "p_value": round(min(p_two, 1.0), 4),
    }


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    order = np.argsort(p_values)
    adj = np.zeros(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p_values[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = round(running_max, 4)
    return adj.tolist()


def _zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - np.mean(x)) / (np.std(x) + 1e-8)


def _inductive_z(x: np.ndarray, col: str) -> np.ndarray:
    mu, sd = FROZEN_BG_STATS[col]
    return (np.asarray(x, dtype=float) - mu) / sd


def compute_m13_axis1_score(df: pd.DataFrame) -> np.ndarray:
    """Zero-training M13 Axis 1 score for Infant (<2y) clearance/dose shift (PBPK AUC surge + 0.15*log1p(t1/2))."""
    return df["infant_auc_surge"].values.astype(float) + 0.15 * df["log_thalf"].values.astype(float)


def compute_m13_dk_zerotrain_score(df: pd.DataFrame, inductive: bool = True) -> np.ndarray:
    """Zero-training M13 4-pillar Developmental-Kinetic safety score (higher = safer/FDA-like).

    By default (`inductive=True`), uses frozen background scaling constants from 323 disjoint
    PRISM drugs (zero test-set statistics; single-molecule invariant). Set `inductive=False`
    to reproduce the original M13 Spiral 3 cohort-standardized z-score.
    """
    fn = _inductive_z if inductive else (lambda arr, _c: _zscore(arr))
    risk = (
        fn(df["pan_ess_max"].values, "pan_ess_max")
        + fn(df["postnatal_plus_bm_burden"].values, "postnatal_plus_bm_burden")
        + fn(df["infant_unbound_auc_surge"].values, "infant_unbound_auc_surge")
        + fn(df["log_thalf"].values, "log_thalf")
    ) / 4.0
    return -risk


def compute_m13_axis2_safety_score(df: pd.DataFrame, inductive: bool = True) -> np.ndarray:
    """Zero-training M13 Axis 2 intrinsic therapeutic-index safety score (3 pillars, no CYP3A4)."""
    fn = _inductive_z if inductive else (lambda arr, _c: _zscore(arr))
    risk = (
        fn(df["pan_ess_max"].values, "pan_ess_max")
        + fn(df["postnatal_plus_bm_burden"].values, "postnatal_plus_bm_burden")
        + fn(df["log_thalf"].values, "log_thalf")
    ) / 3.0
    return -risk


def evaluate_model(
    score_fn: Callable[[pd.DataFrame], np.ndarray],
    endpoint: str = "fda_approval",
    subset: str = "full80",
    name: str = "UserModel",
) -> dict:
    """Evaluate any custom scoring function on the locked pediatric benchmark.

    Args:
        score_fn: Callable taking the benchmark DataFrame and returning 1D float scores
                  (higher = positive class for the selected endpoint).
        endpoint: One of 'fda_approval', 'dev_dlt_tox', or 'infant_dose_shift'.
        subset: 'full80' or 'modern60'.
    """
    df = load_benchmark(subset=subset)
    col_map = {
        "fda_approval": "fda_approved",
        "dev_dlt_tox": "ped_dev_dlt_tox",
        "infant_dose_shift": "infant_dose_shift",
    }
    if endpoint not in col_map:
        raise ValueError(f"Unknown endpoint={endpoint!r}; choose from {list(col_map)}")

    y = df[col_map[endpoint]].values.astype(int)
    scores = np.asarray(score_fn(df), dtype=float)
    if scores.shape != (len(df),):
        raise ValueError(f"Expected score shape {(len(df),)}, got {scores.shape}")
    if not np.all(np.isfinite(scores)):
        raise ValueError("Scores contain NaN or Inf values.")

    stats = bootstrap_auc_ci(y, scores)
    shuf = [float(roc_auc_score(y, np.random.default_rng(s).permutation(scores))) for s in DEFAULT_SEEDS]

    # Compare against M13 reference for the chosen endpoint
    ref_score = (
        compute_m13_axis1_score(df)
        if endpoint == "infant_dose_shift"
        else (compute_m13_axis2_safety_score(df) if endpoint == "fda_approval" else -compute_m13_axis2_safety_score(df))
    )
    vs_m13 = paired_auc_diff_p(y, scores, ref_score)
    return {
        "model": name,
        "endpoint": endpoint,
        "subset": subset,
        "n_drugs": int(len(df)),
        **stats,
        "shuffled_null_5seed_mean": round(float(np.mean(shuf)), 4),
        "vs_m13_reference": vs_m13,
    }


def benchmark_leaderboard(subset: str = "full80") -> pd.DataFrame:
    """Run the standardized pediatric oncology triage leaderboard (Static vs M13)."""
    df = load_benchmark(subset=subset)
    y_app = df["fda_approved"].values.astype(int)
    y_inf = df["infant_dose_shift"].values.astype(int)
    y_tox = df["ped_dev_dlt_tox"].values.astype(int)

    m13_ax1 = compute_m13_axis1_score(df)
    m13_dk = compute_m13_dk_zerotrain_score(df)
    m13_ax2 = compute_m13_axis2_safety_score(df)
    ref_app = m13_dk if subset == "full80" else m13_ax2
    ref_label = "M13 DK-Triage 4-Pillar (Zero-Training)" if subset == "full80" else "M13 Axis 2 Intrinsic TI (Zero-Training)"

    models_app = [
        ("Static: Lipinski Ro5", df["static_ro5_pass"].values),
        ("Static: QED (GuacaMol/MOSES)", df["static_qed"].values),
        ("Static: Adult HPA Expression", -df["static_adult_hpa"].values),
        ("Static: Prenatal Descartes", -df["static_prenatal_fetal"].values),
        ("Static: Fetal/Adult Ratio", -df["static_fa_ratio"].values),
        ("Static: Combined 5-Fold CV", -df["oof_static_tox"].values),
        (ref_label, ref_app),
    ]

    rows = []
    p_raws = []
    for label, sc in models_app:
        ci = bootstrap_auc_ci(y_app, sc)
        if label.startswith("M13"):
            delta, p_val = 0.0, 1.0
        else:
            cmp = paired_auc_diff_p(y_app, ref_app, sc)
            delta, p_val = cmp["delta_auroc"], cmp["p_value"]
            p_raws.append(p_val)
        rows.append(
            {
                "subset": subset,
                "endpoint": "fda_approval",
                "method": label,
                "auroc": ci["auroc"],
                "ci95_lo": ci["ci95_lo"],
                "ci95_hi": ci["ci95_hi"],
                "m13_gain_over_method": delta,
                "p_raw": p_val,
            }
        )

    p_holms = holm_bonferroni(p_raws)
    idx_h = 0
    for r in rows:
        if r["method"].startswith("M13"):
            r["p_holm"] = None
        else:
            r["p_holm"] = p_holms[idx_h]
            idx_h += 1

    # Add Axis 1 Infant <2y Dose-Shift row (on full80)
    if subset == "full80":
        ci_inf = bootstrap_auc_ci(y_inf, m13_ax1)
        rows.append(
            {
                "subset": subset,
                "endpoint": "infant_lt2y_dose_shift",
                "method": "M13 Axis 1 Age-PBPK (Zero-Training)",
                "auroc": ci_inf["auroc"],
                "ci95_lo": ci_inf["ci95_lo"],
                "ci95_hi": ci_inf["ci95_hi"],
                "m13_gain_over_method": 0.0,
                "p_raw": None,
                "p_holm": None,
            }
        )

    # Add Dev/DLT toxicity row
    ci_tox_st = bootstrap_auc_ci(y_tox, df["oof_static_tox"].values)
    ci_tox_m13 = bootstrap_auc_ci(y_tox, -m13_ax2)
    cmp_tox = paired_auc_diff_p(y_tox, -m13_ax2, df["oof_static_tox"].values)
    rows.append(
        {
            "subset": subset,
            "endpoint": "dev_dlt_tox",
            "method": "Static: Combined 5-Fold CV",
            "auroc": ci_tox_st["auroc"],
            "ci95_lo": ci_tox_st["ci95_lo"],
            "ci95_hi": ci_tox_st["ci95_hi"],
            "m13_gain_over_method": cmp_tox["delta_auroc"],
            "p_raw": cmp_tox["p_value"],
            "p_holm": cmp_tox["p_value"],
        }
    )
    rows.append(
        {
            "subset": subset,
            "endpoint": "dev_dlt_tox",
            "method": "M13 Axis 2 (Zero-Training)",
            "auroc": ci_tox_m13["auroc"],
            "ci95_lo": ci_tox_m13["ci95_lo"],
            "ci95_hi": ci_tox_m13["ci95_hi"],
            "m13_gain_over_method": 0.0,
            "p_raw": None,
            "p_holm": None,
        }
    )

    return pd.DataFrame(rows)
