Source and dependence assumptions in antipsychotic exposure receptor comparisons for chemotherapy induced nausea and vomiting
Journal of Pharmacokinetics and Pharmacodynamics
Anand Srinivasan; Abhishek Anil; Archana AS; Tarun Kumar M V
Department of Pharmacology, All India Institute of Medical Sciences, Bhubaneswar, India

CURRENT ANALYSIS
analysis_plan.json records the post hoc revision plan and expansion from ten to 20 replicates after the initial precision target was missed. scripts/ imports perform no writes. Use a scientific Python environment with NumPy, pandas and SciPy; requirements.txt pins the versions, and results/run_metadata.json records the interpreter, NumPy and pandas versions together with the seeds.

From analysis/legacy_case/ run into a fresh output folder:
python scripts/revision_analysis.py --output reproduced_results --replicates 20 --draws 1000
python scripts/postprocess.py --output reproduced_results
python scripts/historical_geometry.py --input historical_outputs/main_windows.csv --output reproduced_results
python -m unittest discover -s tests -p test_*.py -v

The first two commands reproduce the potency, distance, and clinical summaries. The third reconstructs the historical design table. Tests use temporary outputs.

SOURCE STATUS
Most PK and affinity inputs remain incompletely source-qualified. The two Grade C widths and three positive cross-drug potency correlations are sensitivity scenarios. Round-input stress factors are illustrative, not measured bounds. The study does not identify comparative efficacy or select an antiemetic candidate.
alpha1 denotes adrenergic alpha1 with mixed or unresolved subtypes. inputs/alpha1_source_checks.csv records targeted family matches. inputs/primary_source_audit.csv records the earlier two scalar PET checks and transfer limits. Neither qualifies a full receptor trajectory. The 427-row input inventory preserves numeric model assumptions and relabels the legacy A1 identity explicitly. The 200-row current affinity_provenance.csv distinguishes all round tiers and does not certify numeric inputs as measured values.

HISTORICAL MATERIAL
historical_outputs/ contains selected unchanged numerical files for the original all-slot CRN, rank probabilities, prior clinical simulation, numerical convergence and design geometry. Their A1 label means the historical alpha1 coordinate. Current results/ uses alpha1. Historical ordering may include the xanomeline stress test, while current nearest probabilities exclude it. Older manuscripts and unsafe legacy test scripts are not current build inputs.

INTEGRITY
The repository data_manifest.csv indexes the distributed files. See the repository README for the revised calibration, benchmark, and source analyses.
