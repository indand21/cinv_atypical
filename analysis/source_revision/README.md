# Four-drug source sensitivity analysis

From the extracted analysis directory, use a new destination for each run.

```
python -B source_revision/source_sensitivity.py --followup followup --output new_source_results
```

The required frozen input is the v3.1 followup directory, including its scripts, inputs and saved results. Runtime dependencies are NumPy 2 (for trapezoid), pandas and SciPy. The program reads the frozen input and writes the output directory after the scientific checks pass. The destination must be new. Tested with Python 3.12.

The eight base scenarios cross legacy/published PK, olanzapine D2 EC50 5.29/10.3 ng/mL, and the amisulpride putamen/caudate fit. Haloperidol uses the pooled model throughout and amisulpride retains its historical oral PK. Eight overlays alter one or more declared assumptions. The first four successively introduce the haloperidol 5-HT3 assay limit, illustrative amisulpride weak-binding floors, and the Org 5222 5-HT3 measurement. The next four vary PET maxima, olanzapine M1 affinity, both together, or reference dose against the fully assay-informed four-drug sensitivity. Only the olanzapine reference dose is doubled in the 10-mg overlay. These comparisons do not model co-treatment receptor occupancy, the area postrema, or patient outcomes.

The frozen engine evaluates the paired acute and delayed windows using one shared unknown EC50 per receptor. A censored-assay boundary denotes a limiting endpoint. Each concentration also represents a transferred plasma potency, conditional on the between-receptor scaling assumptions. A possible range specifies extremal model values and carries no probability measure.

## Output files

- `source_bounds.csv` gives scenario-specific RMS distance ranges (percentage points).
- `source_envelopes.csv` reports outer minima and maxima over the eight base scenarios for each overlay, drug and panel.
- `source_overlaps.csv` records three-way and pairwise intersections for each scenario and its outer envelope. Intersecting envelopes can include endpoints from different scenarios.
- `source_contributions.csv` reports each receptor's minimum and maximum sum of the two squared window differences on the fractional scale. The column `span_core8_pp2` multiplies a core-eight receptor's contribution span by 10,000/8. Endpoints identify the shared potency attaining or approaching each extreme.
- `source_profiles.csv` gives each window's lower/upper fractional occupancy, signed candidate-minus-reference difference in percentage points, and the greatest instantaneous pre-cap occupancy for point-valued potencies. Marginal limits from different windows cannot be combined arbitrarily.
- `source_metadata.json` records conditions and the comparison with 48 frozen core-panel estimates.
- `source_ledger.csv` beside the script documents sources used for the overlays and expanded receptor panel. The archived 67-row source audit remains available for the historical assessment.

The expanded D2/D3/5-HT2A/5-HT2C panel uses the archived assay values. The native-tissue IC50 data for amisulpride 5-HT2A/5-HT2C were left unresolved. H1/M1 and D2/5-HT3 are reported in separate descriptive panels; they have no validated benefit or harm threshold.


Matched endpoint changes appear in source_contrasts.csv. Run python -B source_revision/test_source_sensitivity.py --followup followup --reproduce to check source transfers, grid refinement and regeneration of all output files.
