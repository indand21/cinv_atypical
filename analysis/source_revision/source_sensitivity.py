"""Source-conditional receptor-profile comparisons for the November 2026 revision."""
import argparse
import importlib.util
import itertools
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# Reading frozen modules must not create bytecode in the archived analysis.
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
PANELS = {
    "core_6": ("D2", "H1", "M1"),
    "core_8": ("D2", "5HT3", "H1", "M1"),
    "D2_5HT3": ("D2", "5HT3"),
    "H1_M1": ("H1", "M1"),
    "D2_D3_5HT2A_5HT2C": ("D2", "D3", "5HT2A", "5HT2C"),
}
RECEPTORS = tuple(dict.fromkeys(r for panel in PANELS.values() for r in panel))


@dataclass(frozen=True)
class Overlay:
    name: str
    tier: int
    fitted_pet: bool = False
    oln_m1_ki_nm: float = 1.9
    reference_dose_mg: float = 5.0


OVERLAYS = (
    Overlay("archived_open", 0),
    Overlay("haloperidol_limit", 1),
    Overlay("reviewer_limits", 2),
    Overlay("rat_5ht3", 3),
    Overlay("fitted_pet", 3, fitted_pet=True),
    Overlay("intact_m1", 3, oln_m1_ki_nm=73.0),
    Overlay("fitted_pet_intact_m1", 3, fitted_pet=True, oln_m1_ki_nm=73.0),
    Overlay("reference_10mg", 3, reference_dose_mg=10.0),
)
SELECTED = "published_PK_OLN5.29_AMIputamen"
ROW_KEY = ["overlay", "base_scenario", "drug"]
EXTENDED_RECEPTORS = ("D3", "5HT2A", "5HT2C")


def locate_followup(path):
    candidates = ([Path(path)] if path else [
        HERE.parent / "followup",
        HERE.parent.parent / "followup",
        HERE.parent.parent / "JPKPD_2026-10-31_v3_1" / "followup",
    ])
    for folder in candidates:
        if (folder / "scripts/reassessment.py").is_file():
            return folder.resolve()
    raise FileNotFoundError("Supply the archived followup directory with --followup.")


def load_frozen(followup):
    spec = importlib.util.spec_from_file_location("frozen_reassessment", followup / "scripts/reassessment.py")
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    return base


def scenario_potencies(base, audit, olanz_anchor, region, overlay):
    potencies = base.source_potencies(olanz_anchor, region)
    for drug, receptors in potencies.items():
        d2_ec50 = receptors["D2"]["ec50"]
        scale = d2_ec50 / audit.loc[(drug, "D2"), "source_value"]
        for receptor in EXTENDED_RECEPTORS:
            entry = audit.loc[(drug, receptor)]
            if entry["source_parameter_type"] in ("Ki", "Ki derived from rounded pKi"):
                receptors[receptor] = dict(ec50=scale * entry["source_value"], emax=1.0,
                                            status="archived_assay_Ki_scaled_to_D2")
            else:
                receptors[receptor] = dict(lower_ec50=0.0, status="unresolved_nonhuman_IC50")
    if overlay.tier >= 1:
        potencies["haloperidol"]["5HT3"] = dict(lower_ec50=0.532 * 1000,
                                                status="conditional_rat_cortex_Ki_lower_limit")
    if overlay.tier >= 2:
        ami = potencies["amisulpride"]
        for r in ("5HT3", "H1", "M1"):
            # Source values are already expressed in nM, including native-tissue IC50.
            floor = audit.loc[("amisulpride", r), "source_value"] / 100
            ami[r] = dict(lower_ec50=ami["D2"]["ec50"] * floor / 2.8,
                          status="illustrative_native_IC50_limit_divided_by_100")
    if overlay.tier >= 3:
        potencies["asenapine"]["5HT3"] = dict(ec50=0.528 * 3000 / 10**0.1, emax=1.0,
                                              status="conditional_Org5222_rat_cortex_Ki")
    if overlay.oln_m1_ki_nm != 1.9:
        potencies["olanzapine"]["M1"] = dict(ec50=olanz_anchor * overlay.oln_m1_ki_nm / 11, emax=1.0,
                                             status="conditional_intact_human_M1_CHO_Ki")
    if overlay.fitted_pet:
        # Retain Kapur's original unit-Hill pair when it is the selected olanzapine source.
        maxima = {"asenapine": 1.018, "haloperidol": 0.920,
                  "olanzapine": 0.875 if olanz_anchor == 5.29 else 1.0}
        for drug, emax in maxima.items():
            potencies[drug]["D2"]["emax"] = emax
            potencies[drug]["D2"]["status"] = "source_specific_D2_pair"
    return potencies


def exposure_profile(base, cp, potency):
    raw = potency["emax"] * cp / (potency["ec50"] + cp)
    # The fitted asenapine maximum is 1.018. Bound its predicted occupancy at unity
    # pointwise and export the pre-cap maximum so the effect is directly auditable.
    return base.windows(np.minimum(1.0, raw)), float(np.max(raw))


def profile_and_contributions(base, pk_set, reference_dose, potencies, concentrations, cache):
    coords, contributions = [], []
    ref = {}
    for drug in base.DRUGS:
        cp = concentrations[drug] * (reference_dose / 5 if drug == "olanzapine" else 1)
        for receptor in RECEPTORS:
            p = potencies[drug][receptor]
            common = dict(drug=drug, receptor=receptor, source_rule=p["status"],
                          ec50_ng_ml=p.get("ec50"), lower_limit_ec50_ng_ml=p.get("lower_ec50"),
                          emax=p.get("emax"))
            if "ec50" in p:
                lower, maximum = exposure_profile(base, cp, p)
                upper = lower
            else:
                minimum_ec50 = p["lower_ec50"]
                lower = np.zeros(2)
                upper = (base.profile(cp, minimum_ec50) if minimum_ec50 > 0
                         else base.windows((cp > 0).astype(float)))
                maximum = np.nan
            for j, window in enumerate(base.WW):
                coords.append(dict(**common, window=window, occupancy_lower_fraction=lower[j],
                                   occupancy_upper_fraction=upper[j], max_unclipped_time_fraction=maximum,
                                   delta_lower_pp=100*(lower[j]-ref[receptor][j]) if drug != "olanzapine" else 0.0,
                                   delta_upper_pp=100*(upper[j]-ref[receptor][j]) if drug != "olanzapine" else 0.0))
            if drug == "olanzapine":
                ref[receptor] = lower
                continue
            if "ec50" in p:
                score = float(np.sum((lower - ref[receptor])**2))
                low = high = (score, str(p["ec50"]))
            else:
                key = (pk_set, drug, tuple(ref[receptor]), minimum_ec50)
                if key not in cache:
                    cache[key] = base.contribution_envelope(cp, ref[receptor], minimum_ec50)
                low, high = cache[key]
            contributions.append(dict(**common, min_sum_squared_fraction=low[0],
                                      max_sum_squared_fraction=high[0],
                                      span_core8_pp2=(high[0]-low[0])*10000/8 if receptor in PANELS["core_8"] else np.nan,
                                      ec50_at_infimum_ng_ml=low[1], ec50_at_supremum_ng_ml=high[1]))
    return coords, contributions


def summarize_panels(contributions):
    rows = []
    for (overlay, base_scenario, drug), group in contributions.groupby(ROW_KEY, sort=False):
        for name, receptors in PANELS.items():
            sub = group[group.receptor.isin(receptors)]
            k = 2 * len(receptors)
            rows.append(dict(overlay=overlay, base_scenario=base_scenario, drug=drug, panel=name,
                             dimensions=k, uncertain_potencies=int(sub.ec50_ng_ml.isna().sum()),
                             distance_lower_pp=100*np.sqrt(sub.min_sum_squared_fraction.sum()/k),
                             distance_upper_pp=100*np.sqrt(sub.max_sum_squared_fraction.sum()/k)))
    return pd.DataFrame(rows)


def compare_overlays(bounds):
    """Compare endpoints within matched PK/PET scenarios."""
    comparisons = {
        "haloperidol_limit": "archived_open",
        "reviewer_limits": "haloperidol_limit",
        "rat_5ht3": "reviewer_limits",
        "fitted_pet": "rat_5ht3",
        "intact_m1": "rat_5ht3",
        "fitted_pet_intact_m1": "rat_5ht3",
        "reference_10mg": "rat_5ht3",
    }
    keys = ["base_scenario", "drug", "panel"]
    frames = []
    for overlay, comparator in comparisons.items():
        merged = bounds[bounds.overlay == overlay].merge(
            bounds[bounds.overlay == comparator], on=keys, suffixes=("", "_reference"),
            validate="one_to_one")
        for end in ("lower", "upper"):
            col = f"distance_{end}_pp"
            merged[f"change_{end}_pp"] = merged[col] - merged[col+"_reference"]
        frames.append(merged[["overlay", "overlay_reference", *keys, "change_lower_pp", "change_upper_pp"]])
    return pd.concat(frames, ignore_index=True)



def overlap_records(bounds, envelopes):
    # Cross-scenario envelopes can intersect even if no individual scenario does.
    table = pd.concat([bounds, envelopes.assign(base_scenario="outer_envelope")], ignore_index=True)
    rows = []
    for (overlay, scenario, panel), group in table.groupby(["overlay", "base_scenario", "panel"], sort=False):
        by_drug = group.set_index("drug")
        for names in (("asenapine","amisulpride","haloperidol"), *itertools.combinations(by_drug.index, 2)):
            part = by_drug.loc[list(names)]
            lower = part.distance_lower_pp.max()
            upper = part.distance_upper_pp.min()
            rows.append(dict(overlay=overlay, base_scenario=scenario, panel=panel, drugs="|".join(names),
                             intersect=bool(lower <= upper), max_lower_pp=lower, min_upper_pp=upper,
                             gap_if_disjoint_pp=max(0.0, lower-upper)))
    return pd.DataFrame(rows)


def calculate(followup):
    base = load_frozen(followup)
    audit = pd.read_csv(followup / "results/parameter_source_audit.csv")
    audit = audit[audit.parameter.isin(RECEPTORS)].set_index(["drug", "parameter"], verify_integrity=True)
    coordinates, contributions, cache = [], [], {}
    for pk_set in ("legacy_PK", "published_PK"):
        pars = base.pk_set(pk_set)
        assert pars["olanzapine"]["dose"] == 5.0
        cp = {drug: base.concentration(pars[drug], schedule=base.HAL_SCHEDULE if drug == "haloperidol" else None)
              for drug in base.DRUGS}
        for anchor, region, overlay in itertools.product((10.3, 5.29), ("putamen","caudate"), OVERLAYS):
            scenario = f"{pk_set}_OLN{anchor}_AMI{region}"
            potencies = scenario_potencies(base, audit, anchor, region, overlay)
            coord, contrib = profile_and_contributions(base, pk_set, overlay.reference_dose_mg, potencies, cp, cache)
            keys = dict(overlay=overlay.name, base_scenario=scenario)
            coordinates.extend({**keys, **row} for row in coord)
            contributions.extend({**keys, **row} for row in contrib)
    coords = pd.DataFrame(coordinates)
    scores = pd.DataFrame(contributions)
    bounds = summarize_panels(scores)
    envelopes = bounds.groupby(["overlay","panel","drug"], sort=False, as_index=False).agg(
        distance_lower_pp=("distance_lower_pp","min"), distance_upper_pp=("distance_upper_pp","max"),
        base_scenarios=("base_scenario","nunique"))
    return dict(source_bounds=bounds, source_envelopes=envelopes, source_contributions=scores,
                source_profiles=coords, source_overlaps=overlap_records(bounds, envelopes),
                source_contrasts=compare_overlays(bounds))


def verify(tables, followup):
    bounds = tables["source_bounds"]
    legacy = pd.read_csv(followup / "results/conditional_distance_bounds.csv").rename(columns={"scenario":"base_scenario"})
    current = bounds[(bounds.overlay == "archived_open") & bounds.panel.isin(["core_6","core_8"])]
    pairs = current.merge(legacy, on=["base_scenario","drug","panel"], validate="one_to_one", suffixes=("_new","_prior"))
    delta = max((pairs[f"distance_{side}_pp_new"] - pairs[f"distance_{side}_pp_prior"]).abs().max() for side in ("lower","upper"))
    assert len(pairs) == len(current) == len(legacy) == 48 and delta < 1e-8
    assert (bounds.distance_lower_pp <= bounds.distance_upper_pp + 1e-10).all()
    assert bounds.distance_lower_pp.min() >= 0 and bounds.distance_upper_pp.max() <= 100
    # Every tighter assay set lies inside each corresponding scenario's open envelope.
    wide = bounds.pivot(index=["base_scenario","drug","panel"], columns="overlay", values=["distance_lower_pp","distance_upper_pp"])
    for parent, child in zip(("archived_open","haloperidol_limit","reviewer_limits"),("haloperidol_limit","reviewer_limits","rat_5ht3")):
        assert (wide.distance_lower_pp[child] >= wide.distance_lower_pp[parent] - 1e-8).all()
        assert (wide.distance_upper_pp[child] <= wide.distance_upper_pp[parent] + 1e-8).all()
    profiles = tables["source_profiles"]
    fitted = profiles[(profiles.overlay == "fitted_pet") & (profiles.drug == "asenapine") & (profiles.receptor == "D2")]
    assert fitted.max_unclipped_time_fraction.max() < 1 and fitted.emax.eq(1.018).all()
    cross = tables["source_overlaps"]
    tri = cross[(cross.panel=="core_8") & (cross.drugs=="asenapine|amisulpride|haloperidol")].set_index(["overlay","base_scenario"])
    assert tri.loc[("reviewer_limits", "outer_envelope"), "intersect"]
    assert not tri.loc[("rat_5ht3", "outer_envelope"), "intersect"]
    fitted_oln = profiles[(profiles.overlay=="fitted_pet") & (profiles.drug=="olanzapine") & (profiles.receptor=="D2")]
    assert fitted_oln[fitted_oln.base_scenario.str.contains("OLN5.29",regex=False)].emax.eq(0.875).all()
    assert fitted_oln[fitted_oln.base_scenario.str.contains("OLN10.3",regex=False)].emax.eq(1.0).all()
    return {"archived_core_rows_matched":len(pairs), "max_abs_archived_difference_pp":float(delta),
            "nonnegative_ordered_bounds":True, "nested_assay_envelopes":True,
            "max_fitted_asenapine_occupancy_before_capping":float(fitted.max_unclipped_time_fraction.max()),
            "asenapine_cap_active_in_any_evaluated_case":False, "source_specific_olanzapine_emax_checked":True,
            "reviewer_limits_retain_overall_core8_intersection":True, "rat_5ht3_removes_overall_core8_intersection":True}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", help="Archived followup folder containing scripts, inputs and results")
    parser.add_argument("--output", required=True, type=Path, help="Fresh results directory")
    args=parser.parse_args()
    followup=locate_followup(args.followup)
    out=args.output.resolve()
    if out.exists():
        parser.error("The output directory already exists. Choose a fresh destination.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tables=calculate(followup)
    checks=verify(tables, followup)
    metadata={"base_scenarios":8, "overlays":[asdict(o) for o in OVERLAYS], "panels":PANELS,
              "selected_base_scenario":SELECTED, "grid_dt_h":0.1,
              "extreme_search":"v3.1 contribution_envelope with 1001 log EC50 points, local refinement, endpoint limits and shared acute/delayed potency.",
              "open_limits":"Reported endpoints are infima/suprema. A strict assay lower limit can be approached arbitrarily closely.",
              "scaling":"Non-D2 EC50 = D2 half-maximum EC50 * receptor Ki / D2 Ki. Non-D2 Emax=1. Fitted D2 Emax changes have no automatic effect on the unvalidated between-receptor transfer.",
              "reference_10mg":"Same four daily olanzapine doses with linear PK scaling from 5 to 10 mg. No background drug occupancy or clinical outcomes simulated.",
              "fitted":"Published source-specific D2 pairs, with a physical cap on asenapine predictions at 1; the cap never activates at the explored doses. Both regional amisulpride pairs retained in every scenario.",
              "coordinate_domains":"D2 + 5HT3 and H1 + M1 are descriptive partitions. D2/D3/5HT2A/5HT2C is an exploratory mechanistic panel, with unresolved amisulpride serotonin values. These panels carry no prescribed efficacy or toxicity weights.",
              "source_ledger":"source_ledger.csv supplements the v3.1 parameter_source_audit.csv used for baseline values and extended receptor choices.",
              "checks":checks}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        stage=Path(tmp)/out.name
        stage.mkdir()
        for name, frame in tables.items():
            frame.to_csv(stage/(name+".csv"), index=False)
        (stage/"source_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
        stage.rename(out)
    print(json.dumps(checks,indent=2))


if __name__ == "__main__":
    main()

