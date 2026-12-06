# Held-out calibration and paired rank sensitivity

All simulations read the archived v3.1 `legacy_case` and use its seed 20261030. Use the NumPy, pandas and SciPy versions specified with the frozen analysis. From the parent analysis directory, provide an empty destination by specifying a path that does not yet exist.

```text
python -B calibration_revision/calibration_diagnostics.py --legacy legacy_case --output reproduced_calibration
python -B calibration_revision/test_calibration_diagnostics.py --legacy legacy_case --results reproduced_calibration -v
```

The archive may keep `legacy_case` inside an additional directory. In that layout provide its actual path to both commands. Single-threaded BLAS execution is sufficient.

`calibration_summary.csv` separates average log bias from centered dispersion and root mean squared log error against zero. `amisulpride_occupancy.csv` gives nominal and illustrative downward potency-parameter shifts with fixed PK. Occupancies range from 0 to 100%. H1, M1 and 5HT3 have identical numerical occupancies in this check because their archived inputs and activity coincide.

`paired_rank_sensitivity.csv` gives distances in percentage points and probabilities on a 0–1 scale, including signs and paired Monte Carlo standard errors for changes relative to the frozen condition. `rank_replicates.csv` contains the batch summaries. The 18 candidates compete against the same olanzapine 5-mg reference. Either counterfactual changes one model choice at a time. One retains the eight coordinates and sets only amisulpride's six sentinel-based means to zero. The other multiplies the median of every Grade C EC50 used in the panel by the geometric mean held-out ratio excluding amisulpride/D2, retaining PET relationships and the full Grade C dispersion. Both use the same normal draws, doses and PK as the reference calculation. Neither counterfactual assigns a verified site-specific correction or clinical efficacy to a drug.

`metadata.json` defines the signs, seed, scope and numerical deviations against the original 20,000-draw full-width reference results. Each column with a paired MCSE uses independent replicates of the difference. Individual MCSE columns refer to the corresponding scenario. The calculations use 20 batches of 1,000 draws at each correlation and never write to the original legacy case. The program refuses to overwrite a result directory.
