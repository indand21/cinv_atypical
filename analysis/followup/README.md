# OCCUPY CINV source verification and known truth benchmark

Historical follow-up prepared 31 October 2026. The repository README points to the revised benchmark and source sensitivities.

## What was completed

A targeted, AI-assisted audit records 67 parameter-source observations, including all eight receptor inputs for each of olanzapine, asenapine, amisulpride and haloperidol. The panel was selected for existing CINV evidence and the calibration questions, rather than model rank. The audit is not an independent dual extraction or an exhaustive systematic review. Every numeric source observation carries units, species/assay scope, evidence status, source link and a qualification note.

The known-truth benchmark generated 1,000 independent datasets, each containing a reference and four synthetic candidate profiles with eight coordinates. Each posterior used 4,000 draws. The source reassessment crossed two PK sets, two olanzapine D2 anchors and two amisulpride regions to produce eight explicit scenarios. Missing receptor potencies were retained as unknown values or source-supported bounds. No clinical response model was fitted.

## Benchmark results

The true synthetic measurement-error correlation was 0.5. Alternative assumed correlations of 0 and 0.9 and half-sized measurement errors are deliberate misspecifications. These assumptions do not estimate the dependence between actual drugs.

| Error/data treatment | Distance-interval coverage | Closest-profile top-choice accuracy | Brier score |
|---|---:|---:|---:|
| Complete, correctly specified | 95.23% | 72.8% | 0.3684 |
| Complete, independence assumed | 96.83% | 71.8% | 0.3821 |
| Complete, correlation overstated | 67.50% | 71.5% | 0.4359 |
| Complete, noise understated | 69.70% | 70.8% | 0.4364 |
| Missing coordinates propagated | 95.30% | 72.3% | 0.3715 |
| Missing coordinates fixed to placeholders | 88.70% | 72.0% | 0.3767 |

Nominal distance intervals have 95% posterior probability. Coverage is evaluated over the declared prior-predictive experiment, averaging four candidate intervals per independent dataset. Brier score evaluates all four closest-profile probabilities; lower is better. CSVs report Monte Carlo standard errors and paired between-method differences.

The fixed-placeholder scenario undercovered distances, but did not materially worsen rank-probability calibration here. Its top-choice accuracy differs little from the correct model. This experiment does not establish that one ranking summary universally dominates. The synthetic coordinate labels are organizational labels, not measured receptor pharmacology.

A numerical check compared the primary 4,000 draws with an independent 16,000-draw calculation for 20 datasets under two methods. No top probability choice changed in those checked datasets. Maximum probability changes were 0.0241 and 0.0148; maximum median-distance changes were 0.191 and 0.172 pp. Numerical uncertainty remains relevant for close choices.

## Material source findings

* The pooled primary PET model reports asenapine D2 EC50=0.528 ng/mL, whereas the legacy assumption is 2.0. The fitted Emax is 1.018; the follow-up uses the authors' explicit fixed-100%-Emax scenario rather than applying an occupancy above 100%.
* Primary amisulpride PET models report putamen EC50=143.6 ng/mL with Emax=0.957 and caudate EC50=59.9 with Emax=0.901. These are concentrations at half the fitted maximum, not absolute 50% occupancy. Equivalent absolute-50% concentrations are 157.11 and 74.69 ng/mL. Ratios to the frozen legacy affinity conversion remain approximately 1,075 and 511; they do not identify Kp,uu.
* Schoemaker 1997 Table 2 gives native-tissue binding IC50 values and limits, not human Ki measurements. The muscarinic limit is >100 micromolar for non-subtyped M in rat cortex, not a human M1 Ki>=10,000 nM. The earlier amisulpride bridge labels are retained only as historical evidence. They are not promoted into the follow-up model.
* The accessible Bymaster assay table reports olanzapine M1 Ki=1.9 nM rather than the legacy 26. Other numeric source differences and mixed species/assay bases are explicit in the ledger. A numeric alternative is not automatically a better human potency.
* Published haloperidol PK scenarios give substantially different 5-mg oral exposures from the separate reported healthy-volunteer anchor. Population, formulation, structural and source-unit differences require adjudication. The aggregate comparison is a transfer stress check, not proof that any specific source is wrong.

See [parameter_source_audit.csv](results/parameter_source_audit.csv), [source_ledger.csv](evidence/source_ledger.csv), and [source_residual_diagnostics.csv](results/source_residual_diagnostics.csv). Source-dependent alternatives are not silently substituted into the submission.

## Conditional reassessment

The illustrative schedules are olanzapine 5 mg, asenapine 5 mg sublingual, and amisulpride 50 mg orally at 0, 24, 48 and 72 h. Amisulpride is a legacy oral illustration, not reproduction of the IV CINV trial regimen. Haloperidol uses 1 mg at 0 h and 0.5 mg at 24, 36, 48, 60, 72 and 84 h. These are research scenarios, not prescribing recommendations.

The published PK set uses de Greef 2011 population parameters for olanzapine, asenapine and haloperidol; asenapine has two compartments. Amisulpride retains its unqualified legacy PK. Zero lag is assumed where not reported. The legacy-PK set also uses the published haloperidol model because haloperidol is absent from the main legacy inventory.

Non-D2 scaling is EC50_r = EC50_D2 * Ki_r/Ki_D2 within each molecule. This is an explicit unvalidated assumption about common cross-receptor exposure scaling. Mixed assay and species bases remain. The source audit therefore does not qualify a full four-drug clinical comparison.

| Panel | Candidate | Conditional distance range across eight scenarios (pp) |
|---|---|---:|
| core_6 | amisulpride | 7.45 to 60.17 |
| core_6 | asenapine | 45.50 to 48.93 |
| core_6 | haloperidol | 49.87 to 59.05 |
| core_8 | amisulpride | 6.55 to 66.81 |
| core_8 | asenapine | 39.41 to 60.91 |
| core_8 | haloperidol | 43.19 to 66.23 |

The core_6 panel is D2/H1/M1 over acute and delayed windows; core_8 adds 5-HT3. Each unknown receptor has one fixed positive EC50 across both windows. Numerical minima and maxima preserve this coupling. The full eight-coordinate ranges overlap. The ranges are conditional mathematical envelopes, not confidence intervals, probability distributions or equally plausible biological scenarios. They do not imply efficacy or candidate selection.

The missing-parameter priority table reports each unresolved receptor's possible squared-distance contribution span under a specified scenario. The largest spans involve 5-HT3, followed by amisulpride muscarinic/H1 uncertainty. This is not an expected-value-of-information calculation or a ranking of clinical target importance. Route-appropriate PK and PET-definition reconciliation remain separate high priorities.

## Reproduction

Use a scientific Python environment matching requirements.txt. All scientific CLIs require fresh explicit output directories and refuse to overwrite populated directories. Imports do not write results.

```powershell
python scripts/reproduce.py --output reproduced_results --cases 1000 --draws 4000
```

The wrapper runs all three scientific components and derived summaries. It retains audit/ and reassessment/ subdirectories and copies their files to the root of reproduced_results to match the supplied results layout. Benchmark outputs remain under benchmark/. A final run_completed.json distinguishes a complete run from an interrupted run.

The components can also run separately:

```powershell
python scripts/benchmark.py --output reproduced_benchmark --cases 1000 --draws 4000
python scripts/source_audit.py --output reproduced_audit
python scripts/reassessment.py --output reproduced_reassessment
python -m unittest discover -s tests -p test_*.py -v
```

Scientific results do not require internet access, Word or the report renderer. The primary source observations have already been extracted, and source URLs are supplied for independent review. The test suite reads the supplied numeric fixtures and uses temporary directories. Its submission-preservation check is applicable in the original workspace and skips when that external submission is absent in a portable extraction.

Figures are rendered from the saved CSVs with scripts/make_figures.py. The source-audit and reassessment output files are reproduced exactly in the recorded scientific environment; benchmark elapsed time metadata varies by execution.

## Validation and preservation

Fifteen focused checks cover conjugate posterior identities, a scalar prior-predictive check, an independent two-compartment ODE solution, concentration/AUC units, window coupling, source granularity, fresh-directory guards, distance decomposition and submission preservation. The report and all four scientific figures were visually reviewed. The test source and numerical outputs are available in this directory.

The source audit is AI-assisted and not independently double-extracted. Most broad pharmacological relationships remain incompletely qualified. No new patient data, receptor-to-outcome fit, clinical efficacy prediction or treatment selection was generated. 

## Source records

The source ledger records links and source locations. The repository root contains the distributed file manifest.
