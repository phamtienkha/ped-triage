# `ped-triage` — Age-Resolved Developmental-Kinetic Drug Triage & 80-Drug Pediatric Oncology Benchmark

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

`ped-triage` is an open-source, zero-friction Python package and standardized clinical benchmark designed to replace static adult-oral drug filters (`Lipinski Ro5`, `QED`, `SwissADME/MOSES` cutoffs, adult-only expression) in pediatric oncology hit triage.

## Why `ped-triage`?
Across 5 canonical public AI drug-discovery benchmarks (**TDC, MoleculeNet, GuacaMol, MOSES, SwissADME/ADMETlab 2.0**; 106 ADMET/generation tasks total), **0/106 tasks** incorporate pediatric age-resolved clearance maturation or postnatal 0–18y organ expression. Applying verbatim static gates to 40 FDA/EMA-approved pediatric oncology drugs rejects:
- **32.5%** under Lipinski Ro5 (`13/40`)
- **67.5%** under GuacaMol/MOSES `QED >= 0.50` (`27/40`)
- **87.5%** under a strict combined early-AI gate (`Ro5 + QED >= 0.50 + No PAINS/Brenk`, `35/40`)
- **100.0%** under a static prenatal `<= 20 TPM` cutoff (`40/40`)

`ped-triage` bundles:
1. **Locked 80-Drug Pediatric Oncology Clinical Corpus** (`40` FDA/EMA pediatric oncology approvals + `40` pediatric Phase I/II DLT/developmental-toxicity failures; 80/80 RDKit SMILES, 70/80 verified ClinicalTrials.gov pediatric trials) plus the `modern60` targeted/precision subset.
2. **Closed-Form Pediatric PBPK Ontogeny Engine (Axis 1 — Zero Training):** Published maturation curves for CYP3A4, CYP2C9, CYP2D6 (Johnson 2006), UGT1A1 (Miyagi & Collier), GFR (Rhodin 2009), P-gp BBB, and AAG (McNamara & Alcorn). Achieves **`AUROC = 0.8967`** on Infant (`<2y`) clearance/dose-shift prediction.
3. **Cardoso-Moreira 0–18y 24-Cell Postnatal Organ-Age Atlas (Axis 2 — Zero Training):** 39,331 genes × 24 organ-age cells (`forebrain`, `heart`, `liver`, `kidney`, `gonad` across `prenatal`, `infant <2y`, `child 2–11y`, `adolescent 12–18y`, `adult >=19y`). Achieves **`AUROC = 0.6819`** (`max p_Holm = 0.0100` vs. all 6 static baselines) on FDA pediatric oncology approval.

## Installation

```bash
pip install "ped-triage @ git+https://github.com/phamtienkha/ped-triage.git"
# Or editable local install:
pip install -e ".[chem,dev]"
```

## 3-Line Quickstart

### 1. Drop-In Replacement for Static `QED` / `Lipinski` Screening
```python
import ped_triage as pt

# Evaluate larotrectinib in a 6-month infant vs. 15-year adolescent
inf  = pt.triage_smiles("O=C(Nc1ccc2c(c1)nccn2)N1CCC[C@H]1c1cc(F)ccc1F",
                        targets=["NTRK1", "NTRK2", "NTRK3"], age_yr=0.5, fm_cyp3a4=0.85, t_half_hr=2.9)
adol = pt.triage_smiles("O=C(Nc1ccc2c(c1)nccn2)N1CCC[C@H]1c1cc(F)ccc1F",
                        targets=["NTRK1", "NTRK2", "NTRK3"], age_yr=15.0, fm_cyp3a4=0.85, t_half_hr=2.9)

print(inf["axis1_pbpk_disposition"])   # requires_age_dose_adjustment=True (CL ratio < 0.70)
print(adol["axis1_pbpk_disposition"])  # requires_age_dose_adjustment=False
```

### 2. Evaluate Your Own AI Model on the Locked 80-Drug Leaderboard
```python
import ped_triage as pt

# Print the official Static vs. M13 leaderboard (paired bootstrap 95% CI + Holm-Bonferroni)
lb = pt.benchmark_leaderboard(subset="full80")
print(lb.to_string(index=False))

# Benchmark any custom scoring function (higher = predicted FDA-safe)
res = pt.evaluate_model(lambda df: df["static_qed"].values, endpoint="fda_approval", name="MyQED")
print(res)
```

## Verification & Sanity Checks

```bash
pytest -v ped-triage/tests/test_ped_triage.py
```
