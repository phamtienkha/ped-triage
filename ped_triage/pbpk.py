"""Closed-form pediatric PBPK ontogeny equations (zero free parameters) & static descriptors."""
from __future__ import annotations

from typing import Any

import numpy as np


def pbpk_maturation(age_yr: float) -> dict[str, float]:
    """Published human developmental maturation fractions [0, 1] relative to adult (=1.0).

    References:
      - CYP3A4: Johnson et al., Clin. Pharmacokinet. 2006 (TM50=0.31y, Hill=0.83)
      - CYP2C9: Johnson et al., Clin. Pharmacokinet. 2006 (baseline=0.21, TM50=0.02y, Hill=1.0)
      - CYP2D6: Johnson et al., Clin. Pharmacokinet. 2006 (TM50=0.10y, Hill=1.0)
      - UGT1A1: Miyagi & Collier / Edginton (TM50=0.30y, Hill=1.5)
      - GFR:    Rhodin et al., Pediatr. Nephrol. 2009 (PMA50=47.7 wks, Hill=3.4)
      - P-gp BBB: Infant BBB efflux maturation (baseline=0.35, TM50=0.50y)
      - AAG:    McNamara & Alcorn plasma alpha-1-acid glycoprotein (baseline=0.38, TM50=0.40y)
    """
    a = max(float(age_yr), 0.01)
    pma_wk = 40.0 + 52.0 * a
    return {
        "cyp3a4": float((a ** 0.83) / (0.31 ** 0.83 + a ** 0.83)),
        "cyp2c9": float(0.21 + 0.79 * (a / (0.02 + a))),
        "cyp2d6": float(a / (0.10 + a)),
        "ugt1a1": float((a ** 1.5) / (0.30 ** 1.5 + a ** 1.5)),
        "gfr": float((pma_wk ** 3.4) / (47.7 ** 3.4 + pma_wk ** 3.4)),
        "pgp_bbb": float(0.35 + 0.65 * (a / (0.50 + a))),
        "aag": float(0.38 + 0.62 * (a / (0.40 + a))),
    }


def compute_cl_ratio(
    fm_cyp3a4: float = 0.0,
    fm_cyp2c9: float = 0.0,
    fm_cyp2d6: float = 0.0,
    fm_ugt: float = 0.0,
    fe_renal: float = 0.0,
    age_yr: float = 0.5,
) -> float:
    """Compute pediatric-to-adult clearance ratio CL(age) / CL(adult) in [0.10, 1.0]."""
    m = pbpk_maturation(age_yr)
    f_other = max(0.0, 1.0 - (fm_cyp3a4 + fm_cyp2c9 + fm_cyp2d6 + fm_ugt + fe_renal))
    cl = (
        fm_cyp3a4 * m["cyp3a4"]
        + fm_cyp2c9 * m["cyp2c9"]
        + fm_cyp2d6 * m["cyp2d6"]
        + fm_ugt * m["ugt1a1"]
        + fe_renal * m["gfr"]
        + f_other * 0.85
    )
    return float(max(cl, 0.10))


def compute_unbound_auc_surge(
    fm_cyp3a4: float = 0.0,
    fm_cyp2c9: float = 0.0,
    fm_cyp2d6: float = 0.0,
    fm_ugt: float = 0.0,
    fe_renal: float = 0.0,
    age_yr: float = 0.5,
) -> float:
    """Unbound exposure surge factor relative to adult (1 / CL_ratio adjusted by AAG)."""
    cl_ratio = compute_cl_ratio(fm_cyp3a4, fm_cyp2c9, fm_cyp2d6, fm_ugt, fe_renal, age_yr)
    m = pbpk_maturation(age_yr)
    fu_boost = 1.0 / max(m["aag"], 0.35)
    return float((1.0 / cl_ratio) * (0.5 + 0.5 * fu_boost))


def compute_static_rdkit_descriptors(smiles: str) -> dict[str, Any]:
    """Compute standard static physicochemical descriptors & structural alerts via RDKit."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, FilterCatalog, QED
    except ImportError as exc:
        raise ImportError(
            "RDKit is required for SMILES scoring. Install with `pip install rdkit`."
        ) from exc

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles!r}")

    mw = float(Descriptors.MolWt(mol))
    logp = float(Descriptors.MolLogP(mol))
    hbd = int(Descriptors.NumHDonors(mol))
    hba = int(Descriptors.NumHAcceptors(mol))
    tpsa = float(Descriptors.TPSA(mol))
    rotb = int(Descriptors.NumRotatableBonds(mol))
    qed_val = float(QED.qed(mol))
    ro5_viol = int(mw > 500) + int(logp > 5) + int(hbd > 5) + int(hba > 10)

    pains_params = FilterCatalog.FilterCatalogParams()
    pains_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    pains_alert = bool(FilterCatalog.FilterCatalog(pains_params).HasMatch(mol))

    brenk_params = FilterCatalog.FilterCatalogParams()
    brenk_params.AddCatalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    brenk_alert = bool(FilterCatalog.FilterCatalog(brenk_params).HasMatch(mol))

    return {
        "mw": round(mw, 2),
        "logp": round(logp, 3),
        "hbd": hbd,
        "hba": hba,
        "tpsa": round(tpsa, 2),
        "rot_bonds": rotb,
        "qed": round(qed_val, 4),
        "ro5_violations": ro5_viol,
        "ro5_pass": ro5_viol <= 1,
        "veber_pass": (tpsa <= 140.0) and (rotb <= 10),
        "pains_alert": pains_alert,
        "brenk_alert": brenk_alert,
        "static_strict_pass": (ro5_viol <= 1) and (qed_val >= 0.50) and (not pains_alert) and (not brenk_alert),
    }
