"""Source-transfer checks and optional end-to-end regeneration of revision tables."""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
import pandas as pd

import source_sensitivity as revised


def run(followup, results, reproduce):
    base = revised.load_frozen(followup)
    audit = pd.read_csv(followup / "results/parameter_source_audit.csv")
    audit = audit[audit.parameter.isin(revised.RECEPTORS)].set_index(["drug","parameter"], verify_integrity=True)
    overlays = {o.name:o for o in revised.OVERLAYS}
    rat = revised.scenario_potencies(base, audit, 5.29, "putamen", overlays["rat_5ht3"])
    assert np.isclose(rat["asenapine"]["5HT3"]["ec50"], 0.528 * 3000 / 10**0.1)
    assert rat["haloperidol"]["5HT3"]["lower_ec50"] == 532.0
    for receptor, floor in (("5HT3",100.0),("H1",100.0),("M1",1000.0)):
        assert np.isclose(rat["amisulpride"][receptor]["lower_ec50"], 143.6 * floor / 2.8)
    assert all(rat["amisulpride"][r]["lower_ec50"] == 0 for r in ("5HT2A","5HT2C"))
    fit = revised.scenario_potencies(base, audit, 5.29, "putamen", overlays["fitted_pet"])
    ol = fit["olanzapine"]["D2"]
    at_ten = ol["emax"] * 10 / (ol["ec50"] + 10)
    assert np.isclose(at_ten, 0.57226946, atol=1e-7)
    assert all(fit["olanzapine"][r] == rat["olanzapine"][r] for r in ("M1","H1","5HT3"))
    intact = revised.scenario_potencies(base, audit, 5.29, "putamen", overlays["intact_m1"])
    assert np.isclose(intact["olanzapine"]["M1"]["ec50"], 5.29*73/11)
    extreme, raw = revised.exposure_profile(base, np.repeat(100.0, len(base.T)), fit["asenapine"]["D2"])
    assert raw > 1 and np.allclose(extreme, [1,1])
    scores = pd.read_csv(results / "source_contributions.csv")
    chosen = scores[(scores.base_scenario==revised.SELECTED) & (scores.overlay=="rat_5ht3") & scores.ec50_ng_ml.isna()]
    profiles = pd.read_csv(results / "source_profiles.csv")
    ref = profiles[(profiles.base_scenario==revised.SELECTED) & (profiles.overlay=="rat_5ht3") & (profiles.drug=="olanzapine")]
    pars = base.pk_set("published_PK")
    differences = []
    for row in chosen.itertuples():
        cp = base.concentration(pars[row.drug], schedule=base.HAL_SCHEDULE if row.drug=="haloperidol" else None)
        target = ref[ref.receptor==row.receptor].set_index("window").loc[["acute","delayed"],"occupancy_lower_fraction"].to_numpy()
        lo, hi = base.contribution_envelope(cp, target, row.lower_limit_ec50_ng_ml, 2001)
        differences.extend([abs(lo[0]-row.min_sum_squared_fraction), abs(hi[0]-row.max_sum_squared_fraction)])
    assert len(differences)==14 and max(differences)<1e-8
    report = dict(source_transfer_units=True, pointwise_physical_cap=True,
                  expanded_panel_missing_values_checked=True, fitted_olanzapine_occupancy_at_10ng_ml=at_ten,
                  unknown_drug_receptor_pairs_refined=len(chosen), max_abs_contribution_difference=max(differences))
    if reproduce:
        with tempfile.TemporaryDirectory() as scratch:
            target = Path(scratch)/"fresh"
            subprocess.run([sys.executable,"-B", str(Path(__file__).with_name("source_sensitivity.py")),
                            "--followup",str(followup),"--output",str(target)], check=True, capture_output=True)
            assert sorted(p.name for p in results.iterdir()) == sorted(p.name for p in target.iterdir())
            for saved in results.iterdir():
                if saved.suffix == ".csv":
                    pd.testing.assert_frame_equal(pd.read_csv(saved),pd.read_csv(target/saved.name),check_exact=False,
                                                  rtol=1e-10,atol=1e-10)
                else:
                    assert json.loads(saved.read_text(encoding="utf8")) == json.loads((target/saved.name).read_text(encoding="utf8"))
            report["reproduced_files"] = len(list(target.iterdir()))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup")
    parser.add_argument("--results", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(revised.locate_followup(args.followup), args.results, args.reproduce), indent=2))

