# OCCUPY CINV reproducibility files

Companion code and data for **Reliability of antipsychotic receptor profile comparisons for chemotherapy-induced nausea and vomiting: a simulation-based pharmacometric study**, by Anand Srinivasan, Abhishek Anil, Archana AS, and Debasish Hota.

The study examines how potency calibration, correlated measurement errors, and missing receptor measurements affect modeled antipsychotic profile comparisons with olanzapine. The computational inputs are published aggregate observations, literature-derived pharmacology, and synthetic datasets. The comparisons describe modeled receptor engagement. Clinical benefit and safety require independent evidence under the intended antiemetic regimen.

## Reproduce the analyses

Use Python 3.12.4 and the pinned packages in [requirements.txt](analysis/followup/requirements.txt). Run these commands from the repository root in an isolated Python environment.

```sh
python -m pip install -r analysis/followup/requirements.txt
python reproduce_revision.py --output reproduced_results
python analysis/make_revision_figures.py --analysis analysis --output reproduced_figures
```

Choose a new output path for the analysis. The driver reruns the three revised components and their focused tests using the archived inputs and seeds. The plotting script regenerates four revised publication figures from the saved results. Reproduction uses local files after environment setup.

## Files

| Directory | Contents |
| --- | --- |
| [calibration_revision](analysis/calibration_revision/) | Held-out potency diagnostics and paired rank sensitivity |
| [benchmark_revision](analysis/benchmark_revision/) | Known-truth distance-interval coverage, nearest-profile scores, and missing-data sensitivity |
| [source_revision](analysis/source_revision/) | Four-drug assay, PET, PK, and reference-dose scenarios |
| [legacy_case](analysis/legacy_case/) | Reference 21-regimen code, inputs, saved results, and historical summaries |
| [followup](analysis/followup/) | Original benchmark fixtures, prior source audit, and baseline scenario results |
| [clinical_evidence](clinical_evidence/) | Published aggregate oral amisulpride trial counts, endpoints, and citation |

[The manifest](data_manifest.csv) records file sizes and SHA-256 hashes of the distributed analysis and evidence files and the reproduction driver. The [source record](source_release.json) identifies the journal analysis snapshot and curated documentation. Subdirectory READMEs describe the assumptions for each component. Primary-source records link to the publications and document the assay and exposure definitions.
