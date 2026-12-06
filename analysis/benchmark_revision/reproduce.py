"""Replay the archived benchmark and test missing-observation handling in two geometries."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit


BASE_DESIGN = "archived_independent_windows"
STRESS_DESIGN = "nonparallel_correlated_windows"
ALL_CANDIDATES = (1, 2, 3, 4)
FIRST_TWO = (1, 2)
MISSING_FEATURES = (1, 5)
TIME_CORRELATION = 0.65
# Added to the old offsets for each profile at D2, 5-HT3, H1 and M1.
RECEPTOR_OFFSETS = np.array([
    [0, 0, 0, 0],
    [.5, -.5, .2, -.2],
    [-.25, .35, -.4, .3],
    [.4, .3, -.5, -.2],
    [-.6, -.1, .35, .35],
])
LEAKED = "missing_5HT3_fixed_placeholder"
REFERENCE_ONLY = "missing_5HT3_reference_decoupled"
INDEPENDENT = "missing_5HT3_independent_placeholder"
ASYM_PROP = "two_missing_propagated"
ASYM_FILL = "two_missing_independent_placeholder"
PROP = "missing_5HT3_propagated"
METRICS = ("coverage", "interval_width_pp", "brier", "correct_p_closest")


def load_frozen(followup):
    spec = importlib.util.spec_from_file_location("frozen_benchmark", followup / "scripts" / "benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    # The archived directory may be read-only and should never acquire bytecode.
    previous = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(mod)
    finally:
        sys.dont_write_bytecode = previous
    return mod


def read_cases(path, features):
    frame = pd.read_csv(path, float_precision="round_trip")
    index = pd.MultiIndex.from_product(
        [range(frame["case"].nunique()), range(5), features],
        names=["case", "synthetic_drug", "feature"],
    )
    frame = frame.set_index(index.names).reindex(index)
    if frame.isna().any().any():
        raise ValueError("Incomplete archive case, profile or feature")
    return tuple(frame[col].to_numpy().reshape(-1, 5, 8) for col in ("true_log_u", "observed_log_u"))


def make_geometry(frozen, truth, obs, design):
    if design == BASE_DESIGN:
        return frozen.MU, truth, obs
    # Reuse archived standard-normal innovations and measurement errors. The two
    # windows of one receptor share a latent component within each profile.
    mu = frozen.MU + np.tile(RECEPTOR_OFFSETS, (1, 2))
    innovation = (truth - frozen.MU) / frozen.TAU
    residual = innovation.copy()
    residual[:, :, 4:] = (TIME_CORRELATION * innovation[:, :, :4]
                           + np.sqrt(1 - TIME_CORRELATION ** 2) * innovation[:, :, 4:])
    modified_truth = mu + frozen.TAU * residual
    return mu, modified_truth, modified_truth + (obs - truth)


def condition(prior_cov, noise_cov, observed):
    indices = np.flatnonzero(observed)
    cross = prior_cov[:, indices]
    y_cov = (prior_cov + noise_cov)[np.ix_(indices, indices)]
    gain = np.linalg.solve(y_cov, cross.T).T
    cov = prior_cov - gain @ cross.T
    return indices, gain, (cov + cov.T) / 2


def response_operator(frozen, design, method):
    temporal = design == STRESS_DESIGN
    groups = [[r, r+4] for r in range(4)] if temporal else [[j] for j in range(8)]
    # Arrays below follow feature-major, profile-minor order within each block.
    gain_rows = []
    ops = []
    for group in groups:
        count = 5 * len(group)
        prior = np.eye(count) * frozen.TAU ** 2
        if temporal:
            cross = np.eye(5) * TIME_CORRELATION * frozen.TAU ** 2
            prior[:5, 5:] = cross
            prior[5:, :5] = cross
        observed = np.ones(count, dtype=bool)
        filled = np.zeros(count, dtype=bool)
        noise = np.zeros((count, count))
        for n, feature in enumerate(group):
            start = 5*n
            candidates = FIRST_TWO if method in (ASYM_PROP, ASYM_FILL) else ALL_CANDIDATES
            missing = (feature in MISSING_FEATURES and method in
                       (PROP, LEAKED, REFERENCE_ONLY, INDEPENDENT, ASYM_PROP, ASYM_FILL))
            sd = frozen.SIGMA[:, feature].copy()
            rho = {"complete_independent": 0., "complete_high_correlation": .9}.get(method, .5)
            if method == "complete_understated_noise":
                sd *= .5
            if missing:
                affected = np.array(candidates)
                if method in (PROP, ASYM_PROP):
                    observed[start+affected] = False
                else:
                    filled[start+affected] = True
                    sd[affected] = .02
            cov = frozen.error_cov(sd, rho)
            if filled[start:start+5].any():
                if method == REFERENCE_ONLY:
                    cov[0, affected] = 0.
                    cov[affected, 0] = 0.
                elif method in (INDEPENDENT, ASYM_FILL):
                    cov[affected, :] = 0.
                    cov[:, affected] = 0.
                    cov[affected, affected] = .02 ** 2
            noise[start:start+5, start:start+5] = cov
        indices, gain, posterior = condition(prior, noise, observed)
        positions = (np.array(group)[:, None] * 5 + np.arange(5)).ravel()
        ops.append((positions, indices, gain, frozen.factor(posterior), filled))
        for i in np.flatnonzero(filled):
            feature = group[i//5]
            ref = (i//5)*5
            gain_rows.append({"design": design, "method": method, "feature": frozen.FEATURES[feature],
                              "artificial_profile": i % 5, "gain_to_reference": gain[ref, np.where(indices == i)[0][0]]})
    return ops, gain_rows


def summarize_sample(true_d, draws):
    low, median, high = np.quantile(draws, [.025, .5, .975], axis=0)
    p = np.bincount(draws.argmin(axis=1), minlength=4) / len(draws)
    winner = true_d.argmin()
    record = {
        "coverage": np.mean((low <= true_d) & (true_d <= high)),
        "interval_width_pp": np.mean(high - low),
        "brier": np.sum((p - np.eye(4)[winner]) ** 2),
        "correct_p_closest": int(p.argmax() == winner),
        "true_closest": int(winner+1), "picked_closest": int(p.argmax()+1),
    }
    return record, p, median


def prepare(frozen, design, methods, archived_truth, archived_obs):
    mean, truth, obs = make_geometry(frozen, archived_truth, archived_obs, design)
    distances = frozen.distances(expit(truth))
    truth = truth.transpose(0, 2, 1).reshape(-1,40)
    observations = obs.transpose(0, 2, 1).reshape(-1,40)
    means = mean.T.ravel()
    jobs = {}
    gains = []
    for method in methods:
        blocks, rows = response_operator(frozen, design, method)
        gains.extend(rows)
        # All blocks for one design have the same dimension. Precompute
        # conditional means for all datasets; the covariance is fixed by design.
        locations, factors, order = [], [], []
        for positions, indices, gain, factor, filled in blocks:
            actual = observations[:, positions].copy()
            actual[:, filled] = np.log(.001)
            prior_mean = means[positions]
            locations.append(prior_mean + (actual[:,indices] - prior_mean[indices]) @ gain.T)
            factors.append(factor)
            order.extend(positions)
        jobs[method] = (np.stack(locations, axis=1), np.array(factors), np.argsort(order), np.array(order))
    return distances, jobs, gains


def sample_distances(job, case, z):
    means, factors, inverse, order = job
    # Preserve the archived per-coordinate numerical coupling in the base design.
    if len(factors) == 8:
        standardized = z
    else:
        standardized = z.reshape(len(z),4*2*5)[:,order].reshape(len(z),4,10)
    logs = means[case] + np.einsum("nkj,kij->nki", standardized, factors)
    if len(factors) == 8:
        profiles = expit(logs)
    else:
        profiles = expit(logs.reshape(len(z),40)[:,inverse].reshape(len(z),8,5))
    return 100*np.sqrt(np.mean((profiles[:,:,1:] - profiles[:,:,0:1]) ** 2, axis=1))


def distribution_tables(cases, probabilities):
    out = []
    for (design, method), rows in cases.groupby(["design", "method"], sort=False):
        rec = {"design": design, "method": method, "n_cases": len(rows)}
        for m in METRICS:
            rec[m] = rows[m].mean()
            rec[m+"_mcse"] = rows[m].sem()
        out.append(rec)
    cal = []
    probabilities["bin"] = np.minimum(9, np.floor(10*probabilities["p_closest"]).astype(int))
    for (design, method, group), rows in probabilities.groupby(["design", "method", "bin"], sort=False):
        cal.append(dict(design=design, method=method, bin_low=group/10, bin_high=(group+1)/10,
                        n_predictions=len(rows), mean_probability=rows.p_closest.mean(),
                        observed_frequency=rows.is_true_closest.mean()))
    return pd.DataFrame(out), pd.DataFrame(cal)


def paired_table(cases):
    comparisons = [(BASE_DESIGN, method, "complete_correct") for method in
                   ("complete_independent","complete_high_correlation","complete_understated_noise",PROP,INDEPENDENT)]
    comparisons += [(BASE_DESIGN, REFERENCE_ONLY, LEAKED), (BASE_DESIGN, INDEPENDENT, LEAKED),
                    (BASE_DESIGN, INDEPENDENT, PROP), (BASE_DESIGN, ASYM_FILL, ASYM_PROP),
                    (STRESS_DESIGN, ASYM_FILL, ASYM_PROP)]
    result = []
    for design, left, right in comparisons:
        conditions = cases[cases.design == design].set_index("case")
        difference = (conditions[conditions.method == left][list(METRICS)]
                      - conditions[conditions.method == right][list(METRICS)])
        for metric in METRICS:
            d = difference[metric]
            result.append(dict(design=design, method=left, comparator=right, metric=metric,
                               n_cases=len(d), difference=d.mean(), paired_mcse=d.sem()))
    return pd.DataFrame(result)


def run(followup, output, n_cases=1000, n_draws=4000):
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Output must be a fresh directory")
    frozen = load_frozen(followup)
    archived = followup/"results"/"benchmark"
    metadata = json.loads((archived/"benchmark_metadata.json").read_text(encoding="utf-8"))
    seed = metadata["seed"]
    truth, obs = read_cases(archived/"benchmark_truth.csv", frozen.FEATURES)
    if n_cases < 2 or n_cases > len(truth) or n_draws < 2:
        raise ValueError("Select at least two archived cases and at least two posterior draws")
    designs = {BASE_DESIGN: list(frozen.METHODS) + [REFERENCE_ONLY, INDEPENDENT, ASYM_PROP, ASYM_FILL],
               STRESS_DESIGN: ["complete_correct", ASYM_PROP, ASYM_FILL]}
    rows, probability_rows, gains, conv = [], [], [], []
    for design, methods in designs.items():
        distances, jobs, design_gains = prepare(frozen, design, methods, truth[:n_cases], obs[:n_cases])
        gains.extend(design_gains)
        for case, true_d in enumerate(distances):
            z = np.random.default_rng([seed, case, 123]).normal(size=(n_draws,8,5))
            for method in methods:
                metrics, probabilities, median = summarize_sample(true_d, sample_distances(jobs[method], case, z))
                rows.append(dict(design=design, method=method, case=case, **metrics))
                for candidate, p in enumerate(probabilities):
                    probability_rows.append(dict(design=design, method=method, case=case, candidate=candidate+1,
                                                 p_closest=p, is_true_closest=int(candidate == true_d.argmin())))
                if case < 20 and ((design == BASE_DESIGN and method == INDEPENDENT)
                                   or (design == STRESS_DESIGN and method == ASYM_FILL)):
                    stream = 501 if design == BASE_DESIGN else 502
                    more = np.random.default_rng([seed, case, stream]).normal(size=(16000,8,5))
                    _, p16, m16 = summarize_sample(true_d, sample_distances(jobs[method], case, more))
                    conv.append(dict(design=design, method=method, case=case, higher_draws=16000,
                                     max_p_change=np.max(np.abs(p16-probabilities)),
                                     max_median_change_pp=np.max(np.abs(m16-median)),
                                     top_p_changed=int(p16.argmax() != probabilities.argmax())))
        print(f"Completed {design} ({len(methods)} methods).", flush=True)
    cases = pd.DataFrame(rows)
    summary, calibration = distribution_tables(cases, pd.DataFrame(probability_rows))
    replay = {}
    if n_draws == metadata["posterior_draws"]:
        comparison = cases[(cases.design == BASE_DESIGN) & cases.method.isin(frozen.METHODS)]
        old = pd.read_csv(archived/"benchmark_datasets.csv")
        paired = comparison.merge(old, on=["method", "case"], suffixes=("_new","_archived"), validate="one_to_one")
        if len(paired) != len(comparison):
            raise ValueError("Missing archived case")
        for col in METRICS:
            gap = np.max(np.abs(paired[col+"_new"] - paired[col+"_archived"]))
            replay[col] = float(gap)
            if gap > 1e-8:
                raise AssertionError(f"Archive mismatch in {col}: {gap}")
    info = {
        "design_methods": designs, "archived_replay_max_absolute_difference": replay,
        "cases": n_cases, "draws_per_case": n_draws, "seed": seed,
        "inner_binomial_mcse_upper_bound": .5/np.sqrt(n_draws),
        "archived_truth_sha256": hashlib.sha256((archived/"benchmark_truth.csv").read_bytes()).hexdigest(),
        "source_script_sha256": hashlib.sha256((followup/"scripts"/"benchmark.py").read_bytes()).hexdigest(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "missing_coordinates": ["5HT3_acute","5HT3_delayed"], "symmetric_profiles": ALL_CANDIDATES,
        "asymmetric_profiles": FIRST_TWO,
        "placeholder_log_u": float(np.log(.001)), "placeholder_sd_log_u": .02,
        "corrected_fill": "Artificial error SD 0.02. All covariances linking any artificial observation to another observation are zero. Measured-measured error covariances are preserved.",
        "reference_only": "Only reference-to-artificial error correlations are zeroed. Inter-candidate correlations remain 0.5.",
        "propagated": "Remove the missing observations from the joint likelihood and integrate over the missing latent coordinates.",
        "stress_receptor_offsets_by_profile": RECEPTOR_OFFSETS.tolist(),
        "stress_receptor_order": ["D2","5HT3","H1","M1"],
        "stress_prior_correlation_same_profile_same_receptor_across_windows": TIME_CORRELATION,
        "stress_details": "Synthetic latent effects within an acute/delayed receptor pair have correlation 0.65. Five profile-specific offset vectors are added to the original means in both windows. Original innovations and measurement errors are reused. The fitted prior matches this generator; cross-window measurement errors are independent.",
        "mcse": "Empirical SD of the case-level metric divided by sqrt(number of datasets). Paired standard errors use within-dataset differences. Coverage and width average the four candidates within each case.",
        "nearest_choice": "Highest posterior probability of closest; truth and picks use one-based candidate labels in revision output.",
        "scope": "Descriptive, prior-predictive benchmark with imposed missingness. The source datasets match neither a fitted human exposure model nor outcome data.",
    }
    tables = {
        "benchmark_summary.csv": summary, "benchmark_cases.csv": cases,
        "benchmark_paired.csv": paired_table(cases), "benchmark_calibration.csv": calibration,
        "benchmark_gain.csv": pd.DataFrame(gains), "benchmark_numerical_check.csv": pd.DataFrame(conv),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        stage = Path(temporary)/"run"
        stage.mkdir()
        for name, table in tables.items():
            table.to_csv(stage/name, index=False, lineterminator="\n")
        (stage/"benchmark_metadata.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
        if output.exists():
            output.rmdir()  # Only an empty destination is eligible.
        os.rename(stage, output)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path, default=Path(__file__).resolve().parent.parent/"followup",
                        help="Frozen followup directory containing scripts/benchmark.py and results/benchmark.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", type=int, default=1000)
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    print(run(args.followup, args.output, args.cases, args.draws).to_string(index=False))


if __name__ == "__main__":
    main()