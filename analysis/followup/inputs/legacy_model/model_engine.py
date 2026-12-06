"""OCCUPY-CINV model engine."""

import numpy as np
from scipy.linalg import expm
from model_parameters import (RECEPTORS, PK, KI, KI_MET, ALPHA_D2, ALPHA_M1,
                    EC50_D2_PET, EC50_5HT2A_PET)


# --------------------------------------------------------------------------
# PK: analytical one-compartment oral, with dose superposition
# --------------------------------------------------------------------------

def conc_1cmt_oral(t, dose_mg, ka, CL, V, tlag=0.0, F=1.0):
    """Plasma concentration (ng/mL) after a single oral dose."""
    ke = CL / V
    tt = np.clip(np.asarray(t, dtype=float) - tlag, 0.0, None)
    amt_ng = dose_mg * 1e6 * F                      # mg -> ng
    delta = abs(ka - ke)
    factor = tt if delta == 0 else -np.expm1(-delta * tt) / delta
    c = amt_ng * ka / (V * 1000.0) * np.exp(-min(ka, ke) * tt) * factor
    return np.clip(c, 0.0, None)                    # ng/mL  (V in L -> mL)


def conc_metabolite(t, dose_mg, ka, CL, V, fm, CLm, Vm, MW, MWm, tlag=0.0):
    """Sequential first-order metabolite concentration (ng/mL)."""
    ke = CL / V
    kem = CLm / Vm
    tt = np.clip(np.asarray(t, dtype=float) - tlag, 0.0, None)
    amt_nmol = (dose_mg * 1e6 / MW)                 # mg -> nmol-equivalent scale
    rates = np.array([ka, ke, kem])
    separation = np.abs(rates[:, None] - rates[None, :])
    np.fill_diagonal(separation, np.inf)
    if separation.min() < 1e-5 * rates.max():
        # Exact linear-system solution also handles coincident kinetic rates.
        system = np.array([[-ka, 0, 0], [ka, -ke, 0], [0, fm * ke, -kem]])
        values = np.array([expm(system * x)[2, 0] for x in tt.reshape(-1)])
        return np.clip(values.reshape(tt.shape) * amt_nmol * MWm / (Vm * 1000.0), 0, None)
    A = fm * amt_nmol * ka * ke / (Vm * 1000.0)
    c = A * (
        np.exp(-ka * tt) / ((ke - ka) * (kem - ka))
        + np.exp(-ke * tt) / ((ka - ke) * (kem - ke))
        + np.exp(-kem * tt) / ((ka - kem) * (ke - kem))
    )
    # c is in nmol/mL; 1 nmol of a species of MW g/mol weighs MW ng
    return np.clip(c, 0.0, None) * MWm              # -> ng/mL


def simulate_profile(drug, t, scale=None):
    """Return dict with parent and (optional) metabolite ng/mL over t."""
    p = PK[drug]
    s = scale or {}
    ka = p["ka"] * s.get("ka", 1.0)
    CL = p["CL"] * s.get("CL", 1.0)
    V = p["V"] * s.get("V", 1.0)

    cp = np.zeros_like(t, dtype=float)
    for t0 in p["regimen"]:
        cp += conc_1cmt_oral(t - t0, p["dose"], ka, CL, V, p["tlag"])

    out = {"parent": cp, "parent_name": drug}
    if "met" in p:
        m = p["met"]
        cm = np.zeros_like(t, dtype=float)
        for t0 in p["regimen"]:
            cm += conc_metabolite(t - t0, p["dose"], ka, CL, V,
                                  m["fm"], m["CLm"] * s.get("CLm", 1.0),
                                  m["Vm"], p["MW"], m["MWm"], p["tlag"])
        out["met"] = cm
        out["met_name"] = m["name"]
    return out


# --------------------------------------------------------------------------
# EC50 assignment with provenance grading + global Ki->EC50 calibration
# --------------------------------------------------------------------------

def ki_predicted_ec50(ki_nM, MW, fu, kappa=1.0):
    """Grade C prediction: total-plasma EC50 (ng/mL) from Ki and fu."""
    return ki_nM * MW / (1000.0 * fu) * kappa


def calibrate_kappa(verbose=False):
    """
    Estimate the global scaling factor kappa relating Ki/fu-predicted EC50 to
    PET-observed EC50, and the residual geometric SD, using Grade A D2 anchors.
    Returns (kappa, gsd, per-drug table).
    """
    rows = []
    for d, rec in EC50_D2_PET.items():
        if rec["grade"] != "A":
            continue
        if d == "olanzapine_10":
            continue
        p = PK[d]
        pred = ki_predicted_ec50(KI[d][0], p["MW"], p["fu"])
        rows.append((d, pred, rec["value"], rec["value"] / pred))
    ratios = np.array([r[3] for r in rows])
    logr = np.log(ratios)
    kappa = float(np.exp(logr.mean()))
    gsd = float(np.exp(logr.std(ddof=1)))
    if verbose:
        for d, pred, obs, r in rows:
            print(f"  {d:<14} Ki-pred {pred:9.1f}  PET {obs:8.1f}  ratio {r:7.3f}")
    return kappa, gsd, rows


def qualified_calibration():
    """Return the release calibration and held-out potency-anchor residuals.

    The active-moiety risperidone D2 anchor is not commensurate with the
    parent-only Ki/fu predictor, so the global scale is estimated from the
    other four Grade-A parent D2 anchors. Grade-C uncertainty is the empirical
    geometric SD of all D2 and 5-HT2A PET-anchor residuals not used to estimate
    that scale. This pure helper is shared by the main and prospective
    workflows so the calibration cannot drift between analyses.
    """
    _, _, d2_rows = calibrate_kappa()
    calibration_rows = [row for row in d2_rows if row[0] != "risperidone"]
    log_ratios = np.log([row[3] for row in calibration_rows])
    kappa = float(np.exp(log_ratios.mean()))
    calibration_drugs = {row[0] for row in calibration_rows}

    residual_rows = []
    for receptor, anchors in (("D2", EC50_D2_PET), ("5HT2A", EC50_5HT2A_PET)):
        receptor_index = RECEPTORS.index(receptor)
        for drug, anchor in anchors.items():
            if drug == "olanzapine_10":
                continue
            predicted = ki_predicted_ec50(
                KI[drug][receptor_index], PK[drug]["MW"], PK[drug]["fu"], kappa
            )
            ratio = anchor["value"] / predicted
            is_calibrator = receptor == "D2" and drug in calibration_drugs
            residual_rows.append(
                {
                    "drug": drug,
                    "receptor": receptor,
                    "anchor_grade": anchor["grade"],
                    "ki_fu_predicted_ec50": predicted,
                    "pet_anchor_ec50": anchor["value"],
                    "anchor_to_prediction_ratio": ratio,
                    "calibration_anchor": is_calibrator,
                    "held_out_for_uncertainty": not is_calibrator,
                }
            )

    held_out = [
        row["anchor_to_prediction_ratio"]
        for row in residual_rows
        if row["held_out_for_uncertainty"]
    ]
    grade_c_gsd = float(np.exp(np.std(np.log(held_out), ddof=1)))
    return kappa, grade_c_gsd, residual_rows, calibration_rows


def build_ec50_table(kappa):
    """
    For every drug x receptor, return (EC50 ng/mL, grade).
    PET anchors override predictions where available.
    """
    table = {}
    for drug in KI:
        p = PK[drug]
        row = {}
        for j, rec in enumerate(RECEPTORS):
            pred = ki_predicted_ec50(KI[drug][j], p["MW"], p["fu"], kappa)
            grade = "C"
            if rec == "D2" and drug in EC50_D2_PET:
                pred = EC50_D2_PET[drug]["value"]
                grade = EC50_D2_PET[drug]["grade"]
            elif rec == "5HT2A" and drug in EC50_5HT2A_PET:
                pred = EC50_5HT2A_PET[drug]["value"]
                grade = EC50_5HT2A_PET[drug]["grade"]
            row[rec] = (pred, grade)
        table[drug] = row

    for met, kis in KI_MET.items():
        parent = next(d for d in PK if PK[d].get("met", {}).get("name") == met)
        m = PK[parent]["met"]
        row = {}
        for j, rec in enumerate(RECEPTORS):
            row[rec] = (ki_predicted_ec50(kis[j], m["MWm"], m["fum"], kappa), "C")
        # Keep metabolite predictions separate from directly dosed PET anchors.
        table[f"met:{met}"] = row
    return table


# --------------------------------------------------------------------------
# Occupancy
# --------------------------------------------------------------------------

def occupancy(conc, ec50, emax=1.0, gamma=1.0):
    return emax * conc**gamma / (ec50**gamma + conc**gamma)


def co_occupancy(cp, ec50_p, cm, ec50_m):
    """Competitive co-occupancy by parent and metabolite."""
    r = cp / ec50_p + cm / ec50_m
    return r / (1.0 + r)


def effective_blockade(drug, t, ec50_table, scale=None):
    """
    Returns dict receptor -> effective blockade B(t) in [0,1]
    (negative where the drug is an agonist at that receptor).
    """
    prof = simulate_profile(drug, t, scale)
    cp = prof["parent"]
    has_met = "met" in prof
    cm = prof.get("met")
    met_name = prof.get("met_name")

    out = {}
    for rec in RECEPTORS:
        e_p = ec50_table[drug][rec][0]
        if has_met:
            e_m = ec50_table[f"met:{met_name}"][rec][0]
            # The risperidone D2 PET anchor is an active-moiety relationship.
            # Apply the same anchor to parent and 9-hydroxyrisperidone so the
            # general competitive co-occupancy equation is used consistently.
            if drug == "risperidone" and rec == "D2":
                e_m = e_p
            ro = co_occupancy(cp, e_p, cm, e_m)
            a_p = _alpha(drug, rec)
            a_m = _alpha(met_name, rec)
            # exposure-weighted intrinsic activity
            w_p = cp / e_p
            w_m = cm / e_m
            tot = np.clip(w_p + w_m, 1e-12, None)
            alpha = (a_p * w_p + a_m * w_m) / tot
        else:
            ro = occupancy(cp, e_p)
            alpha = _alpha(drug, rec)
        out[rec] = ro * (1.0 - alpha)
    return out


def _alpha(name, rec):
    if rec in ("D2", "D3"):
        return ALPHA_D2.get(name, 0.0)
    if rec == "M1":
        return ALPHA_M1.get(name, 0.0)
    return 0.0


def grade_of(drug, rec, ec50_table):
    return ec50_table[drug][rec][1]
