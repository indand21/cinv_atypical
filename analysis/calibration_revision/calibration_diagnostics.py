"""Paired legacy-model sensitivity and held-out residual diagnostics for JPKPD v3.2."""
import argparse
import hashlib
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RECEPTORS = ("D2", "5HT3", "H1", "M1")
SCENARIOS = ("frozen", "amisulpride_sentinels_zero_binding", "grade_c_medians_shifted")
RHOS = (0.0, 1.0)
TIME = np.arange(0.0, 120.25, 0.5)
WINDOWS = {"acute": (0.0, 24.0), "delayed": (24.0, 120.0)}


def load_legacy(legacy):
    # Keep imported frozen inputs read-only, including Python bytecode.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(legacy / "scripts"))
    return importlib.import_module("revision_analysis")


def calibration_summary(anchors):
    held = anchors.loc[anchors.held_out_for_uncertainty]
    amis_d2 = (held.drug == "amisulpride") & (held.receptor == "D2")
    risperidone_anchors = (held.drug == "risperidone") & held.receptor.isin(["D2", "5HT2A"])
    subsets = {
        "all_held_out": held,
        "minus_amisulpride_D2": held.loc[~amis_d2],
        "minus_amisulpride_D2_risperidone_D2_5HT2A": held.loc[~amis_d2 & ~risperidone_anchors],
    }
    rows = []
    for name, frame in subsets.items():
        log_ratio = np.log(frame.anchor_to_prediction_ratio.to_numpy())
        rows.append(dict(subset=name, n=len(log_ratio), n_above_one=int((log_ratio > 0.0).sum()),
                         mean_log_ratio=log_ratio.mean(), geometric_mean_ratio=np.exp(log_ratio.mean()),
                         centered_sample_gsd=np.exp(log_ratio.std(ddof=1)),
                         uncentered_geometric_rmse=np.exp(np.sqrt(np.mean(log_ratio**2)))))
    return pd.DataFrame(rows)


def window_weights():
    weights = np.zeros((len(TIME), len(WINDOWS)))
    for i, (start, end) in enumerate(WINDOWS.values()):
        idx = np.flatnonzero((TIME >= start) & (TIME <= end))
        weights[idx, i] = (TIME[1] - TIME[0]) / (end - start)
        weights[idx[[0, -1]], i] *= 0.5
    return weights


def amisulpride_occupancy(model, table, full_width):
    drug = "amisulpride"
    concentration = model.E.simulate_profile(drug, TIME)["parent"]
    weights = window_weights()
    rows = []
    for receptor in ("D2", "D3", "5HT3", "H1", "M1"):
        nominal, grade = table[drug][receptor]
        ki = model.KI[drug][model.RECEPTORS.index(receptor)]
        multipliers = {"nominal": 1.0}
        if receptor in ("5HT3", "H1", "M1"):
            multipliers["negative_one_full_width_SD"] = 1.0 / full_width
        for condition, scale in multipliers.items():
            ec50 = nominal * scale
            signal = 100 * concentration / (ec50 + concentration)
            for i, (window, (start, end)) in enumerate(WINDOWS.items()):
                rows.append(dict(drug=drug, receptor=receptor, grade=grade, legacy_ki_nm=ki,
                                 potency_condition=condition, ec50_ng_ml=ec50, window=window,
                                 mean_occupancy_pct=signal @ weights[:, i],
                                 peak_occupancy_pct=signal[(TIME >= start) & (TIME <= end)].max()))
    return pd.DataFrame(rows)


def scaled_potency(entry, z, slot, grade_c_gsd):
    nominal, grade = entry
    gsd = {"A": 1.25, "B": 1.8, "C": grade_c_gsd}[grade]
    return nominal * np.exp(z[:, slot] * np.log(gsd))


def core_profiles(model, table, drug, z, exposures, full_width, grade_c_shift, weights):
    # Columns are the legacy order: four receptors in acute, then four in delayed.
    cp, cm = exposures
    output = np.empty((2, len(z), 2, len(RECEPTORS)))
    metabolite = model.PK[drug].get("met")
    for j, receptor in enumerate(RECEPTORS):
        slot = model.RECEPTORS.index(receptor)
        p_entry = table[drug][receptor]
        parent = cp / scaled_potency(p_entry, z, slot, full_width)[:, None]
        parent_activity = 1.0 - model.E._alpha(drug, receptor)
        met = 0.0
        met_grade_c = False
        met_activity = 0.0
        if metabolite:
            name = metabolite["name"]
            m_entry = table["met:" + name][receptor]
            if drug == "risperidone" and receptor == "D2":
                # PET anchor describes the combined active moiety.
                m_potency = scaled_potency(p_entry, z, slot, full_width)
                met_grade_c = p_entry[1] == "C"
            else:
                m_potency = scaled_potency(m_entry, z, 8 + slot, full_width)
                met_grade_c = m_entry[1] == "C"
            met = cm / m_potency[:, None]
            met_activity = 1.0 - model.E._alpha(name, receptor)
        for condition, factor in enumerate((1.0, grade_c_shift)):
            up = parent / factor if p_entry[1] == "C" else parent
            um = met / factor if met_grade_c else met
            blockade = (parent_activity * up + met_activity * um) / (1.0 + up + um)
            output[condition, :, :, j] = blockade @ weights
    return output.reshape(2, len(z), -1)


def batch_distances(model, table, full_width, shift, batch, n):
    candidates = model.NON_OLANZAPINE
    drugs = ["olanzapine", *candidates]
    weights = window_weights()
    profiles = {rho: np.empty((2, len(drugs), n, 8)) for rho in RHOS}
    for i, drug in enumerate(drugs):
        independent = model.draws(n, batch, drug, 0.0)
        exposure = model.exposures(drug, TIME, independent)  # PK slots are identical at both rho values.
        for rho in RHOS:
            z = independent if rho == 0.0 else model.draws(n, batch, drug, rho)
            profiles[rho][:, i] = core_profiles(model, table, drug, z, exposure, full_width, shift, weights)
    result = {}
    ami = candidates.index("amisulpride")
    # The no-binding limit changes only these six coordinates in amisulpride.
    sentinel = [i for i in range(8) if RECEPTORS[i % 4] in ("5HT3", "H1", "M1")]
    for rho, arrays in profiles.items():
        ref = arrays[:, 0:1]
        distances = 100 * np.sqrt(np.mean((arrays[:, 1:] - ref) ** 2, axis=-1))
        alternative = distances[0].copy()
        profile = arrays[0, ami + 1].copy()
        profile[:, sentinel] = 0
        alternative[ami] = 100 * np.sqrt(np.mean((profile - ref[0, 0])**2, axis=-1))
        for scenario, draws in zip(SCENARIOS, (distances[0], alternative, distances[1])):
            result[rho, scenario] = draws
    return result


def rank_results(model, table, full_width, shift, batches, n):
    by_scenario = {(rho, name): [] for rho in RHOS for name in SCENARIOS}
    batch_rows = []
    for batch in range(batches):
        draws = batch_distances(model, table, full_width, shift, batch, n)
        for (rho, scenario), distances in draws.items():
            by_scenario[rho, scenario].append(distances)
            winners = np.argmin(distances, axis=0)
            frozen_winners = np.argmin(draws[rho, "frozen"], axis=0)
            for i, drug in enumerate(model.NON_OLANZAPINE):
                med = np.median(distances[i])
                is_winner = (winners == i).astype(float)
                delta = is_winner - (frozen_winners == i)
                batch_rows.append(dict(batch=batch, rho=rho, scenario=scenario, drug=drug,
                                       distance_median_pp=med, p_closest=is_winner.mean(),
                                       delta_p_closest_vs_frozen=delta.mean(),
                                       delta_median_vs_frozen_pp=med - np.median(draws[rho, "frozen"][i])))
    replicates = pd.DataFrame(batch_rows)
    out = []
    for (rho, scenario), chunks in by_scenario.items():
        draws = np.concatenate(chunks, axis=1)
        base = np.concatenate(by_scenario[rho, "frozen"], axis=1)
        winners = np.argmin(draws, axis=0)
        frozen_winners = np.argmin(base, axis=0)
        for i, drug in enumerate(model.NON_OLANZAPINE):
            rr = replicates[(replicates.rho == rho) & (replicates.scenario == scenario) & (replicates.drug == drug)]
            mcse = rr[["distance_median_pp", "p_closest", "delta_p_closest_vs_frozen", "delta_median_vs_frozen_pp"]].std(ddof=1) / np.sqrt(batches)
            lower, median, upper = np.quantile(draws[i], [.025, .5, .975])
            probability = np.mean(winners == i)
            out.append(dict(scenario=scenario, rho=rho, drug=drug, draws=batches*n,
                            distance_lo_pp=lower, distance_median_pp=median, distance_hi_pp=upper,
                            distance_median_mcse_pp=mcse.distance_median_pp,
                            p_closest=probability, p_closest_mcse=mcse.p_closest,
                            delta_median_vs_frozen_pp=median - np.median(base[i]),
                            delta_median_paired_mcse_pp=mcse.delta_median_vs_frozen_pp,
                            delta_p_closest_vs_frozen=probability - np.mean(frozen_winners == i),
                            delta_p_closest_paired_mcse=mcse.delta_p_closest_vs_frozen))
    return pd.DataFrame(out), replicates


def run(legacy, output, batches=20, n=1000):
    legacy, output = Path(legacy).resolve(), Path(output).resolve()
    if batches < 2 or n < 1:
        raise ValueError("At least two batches and one draw per batch are required.")
    if output.exists() or output.is_relative_to(legacy):
        raise ValueError("Supply a fresh output path outside the frozen legacy inputs.")
    model = load_legacy(legacy)
    source = legacy / "results" / "potency_anchors.csv"
    anchors = pd.read_csv(source)
    summary = calibration_summary(anchors)
    kappa, widths, _, _ = model.calibration()
    full_width = widths["full"]
    table = model.E.build_ec50_table(kappa)
    shift = summary.set_index("subset").loc["minus_amisulpride_D2", "geometric_mean_ratio"]
    occupancy = amisulpride_occupancy(model, table, full_width)
    ranks, replicates = rank_results(model, table, full_width, shift, batches, n)
    deviations = {}
    if (batches, n) == (20, 1000):
        frozen = pd.read_csv(legacy / "results" / "comparison_summary.csv")
        frozen = frozen[(frozen.width == "full") & (frozen.feature_set == "core_8") & frozen.rho.isin(RHOS)]
        paired = ranks[ranks.scenario == "frozen"].merge(frozen, on=["rho","drug"], suffixes=("", "_legacy"), validate="one_to_one")
        if len(paired) != len(RHOS) * len(model.NON_OLANZAPINE):
            raise ValueError("Baseline comparison is missing frozen candidate rows.")
        for current, prior in [("distance_median_pp","median_pp"), ("p_closest","p_closest_legacy"),
                               ("distance_median_mcse_pp","median_mcse_pp"), ("p_closest_mcse","p_closest_mcse_legacy")]:
            deviations[current] = float((paired[current] - paired[prior]).abs().max())
        if max(deviations.values()) > 1e-8:
            raise ArithmeticError(f"Reference scenario disagrees with frozen release: {deviations}")
    metadata = dict(seed=model.SEED, batches=batches, draws_per_batch=n, full_grade_c_gsd=full_width,
                    kappa=kappa, grade_c_shift_factor=float(shift), core_receptors=list(RECEPTORS),
                    hours={"acute":[0,24], "delayed":[24,120]}, step_hours=0.5, rho=list(RHOS),
                    rank_population=model.NON_OLANZAPINE, anchors_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    verified_frozen_max_abs_differences=deviations,
                    calibration="Log residual is log(PET EC50 / converted EC50). Centered SD uses n-1. Geometric RMS error about zero uses n.",
                    rank_estimand="Probability of smallest eight-coordinate RMS distance to olanzapine 5 mg among 18 candidates under a specified scenario.",
                    scenarios={"frozen":"Original inputs and full Grade C width.",
                               "amisulpride_sentinels_zero_binding":"Keep the panel and D2 profile. Set amisulpride blockade for all three 10000 nM sentinel receptors to zero in both windows. Leave every other drug unchanged.",
                               "grade_c_medians_shifted":"Multiply all affinity-derived EC50 medians, including metabolites, by the held-out geometric mean excluding amisulpride/D2. Retain PET anchors, PK, grade-specific widths and normal draws. This is a directional sensitivity, not a validated recalibration."},
                    mcse="Independent-batch standard deviation divided by sqrt(batches). Deltas use paired batch differences. Median differences compare pooled medians. These are simulation precision estimates.",
                    interpretation="Counterfactuals test sensitivity of the model ordering. A zero-binding limit is not an assay estimate. Heterogeneous held-out D2/5-HT2A anchors do not identify a common shift for all receptors. D3 is outside the tested panel.")
    # Publish the directory only after calculation, validation and all writes succeed.
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        for filename, frame in [("calibration_summary",summary), ("amisulpride_occupancy",occupancy),
                                ("paired_rank_sensitivity",ranks), ("rank_replicates",replicates)]:
            frame.to_csv(staging / (filename + ".csv"), index=False)
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        staging.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy", type=Path, required=True, help="directory containing the frozen legacy_case analysis")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    run(args.legacy, args.output, args.batches, args.draws)
