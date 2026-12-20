"""Cardoso-Moreira 0-18y organ-age postnatal atlas lookup & age-resolved triage API."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .pbpk import (
    compute_cl_ratio,
    compute_static_rdkit_descriptors,
    compute_unbound_auc_surge,
    pbpk_maturation,
)

DATA_DIR = Path(__file__).resolve().parent / "data"

AGE_BRACKETS = {
    "infant_lt2y": 0.5,
    "child_2_11y": 6.0,
    "adolescent_12_18y": 15.0,
}


@lru_cache(maxsize=1)
def load_cardoso_atlas() -> pd.DataFrame:
    """Load Cardoso-Moreira (E-MTAB-6814) 39,331 genes x 24 organ-age cells (TPM)."""
    path = DATA_DIR / "cardoso_moreira_0_18y_brackets.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Bundled Cardoso-Moreira atlas not found at {path}")
    return pd.read_parquet(path)


def age_to_bracket(age_yr: float) -> str:
    if age_yr < 2.0:
        return "infant_lt2y"
    if age_yr < 12.0:
        return "child_2_11y"
    return "adolescent_12_18y"


def score_target_organ_age_burden(
    targets: Iterable[str],
    age_yr: float = 6.0,
    bbb_penetrant: bool = False,
) -> dict[str, float]:
    """Compute log2(TPM+1) postnatal vital-organ target burden at a specified pediatric age."""
    cm = load_cardoso_atlas()
    tlist = [str(g).strip().upper() for g in targets if str(g).strip()]
    bracket = age_to_bracket(age_yr)
    m = pbpk_maturation(age_yr)

    def _max_log2(col: str) -> float:
        if col not in cm.columns or not tlist:
            return 0.0
        vals = [float(cm.loc[g, col]) for g in tlist if g in cm.index]
        return float(np.log2(max(vals) + 1.0)) if vals else 0.0

    # Infant immature BBB allows higher passive/efflux-reduced CNS exposure
    bbb_weight = 1.0 if bbb_penetrant else (1.0 - m["pgp_bbb"]) * 0.55
    fb = bbb_weight * _max_log2(f"forebrain_{bracket}")
    ht = _max_log2(f"heart_{bracket}")
    lv = _max_log2(f"liver_{bracket}")
    kd = _max_log2(f"kidney_{bracket}") if f"kidney_{bracket}" in cm.columns else 0.0
    gn = _max_log2(f"gonad_{bracket}")
    pre = max(
        _max_log2("forebrain_prenatal"),
        _max_log2("heart_prenatal"),
        _max_log2("liver_prenatal"),
        _max_log2("kidney_prenatal"),
    )

    return {
        "age_yr": float(age_yr),
        "age_bracket": bracket,
        "forebrain_weighted_log2": round(fb, 4),
        "heart_log2": round(ht, 4),
        "liver_log2": round(lv, 4),
        "kidney_log2": round(kd, 4),
        "gonad_log2": round(gn, 4),
        "max_postnatal_vital_log2": round(max(fb, ht, lv, kd), 4),
        "static_prenatal_max_log2": round(pre, 4),
    }


def triage_smiles(
    smiles: str,
    targets: Iterable[str] = (),
    age_yr: float = 6.0,
    fm_cyp3a4: float = 0.0,
    fm_cyp2c9: float = 0.0,
    fm_cyp2d6: float = 0.0,
    fm_ugt: float = 0.0,
    fe_renal: float = 0.0,
    t_half_hr: float = 12.0,
    bbb_penetrant: bool = False,
) -> dict:
    """Drop-in 1-call pediatric age-resolved triage alongside static baselines.

    Returns both legacy static descriptors (Ro5, QED, PAINS, Brenk) and M13
    Two-Axis age-resolved outputs:
      - Axis 1 (Age-PBPK Disposition): CL(age)/CL(adult), unbound AUC surge, dose-shift flag
      - Axis 2 (Postnatal Organ-Age Burden): Cardoso-Moreira 0-18y vital-organ burden & half-life
    """
    static_desc = compute_static_rdkit_descriptors(smiles)
    cl_ratio = compute_cl_ratio(fm_cyp3a4, fm_cyp2c9, fm_cyp2d6, fm_ugt, fe_renal, age_yr)
    auc_surge = compute_unbound_auc_surge(fm_cyp3a4, fm_cyp2c9, fm_cyp2d6, fm_ugt, fe_renal, age_yr)
    organ = score_target_organ_age_burden(targets=targets, age_yr=age_yr, bbb_penetrant=bbb_penetrant)

    # Clear actionable disposition flag (Axis 1): manageable dose adjustment vs standard dosing
    dose_shift_flag = (cl_ratio < 0.70) or (auc_surge >= 1.50)

    return {
        "smiles": smiles,
        "age_yr": float(age_yr),
        "age_bracket": organ["age_bracket"],
        "static_filters": static_desc,
        "axis1_pbpk_disposition": {
            "cl_ratio_vs_adult": round(cl_ratio, 4),
            "unbound_auc_surge": round(auc_surge, 4),
            "log1p_t_half_hr": round(float(np.log1p(max(t_half_hr, 0.0))), 4),
            "requires_age_dose_adjustment": bool(dose_shift_flag),
        },
        "axis2_organ_age_biology": organ,
    }
