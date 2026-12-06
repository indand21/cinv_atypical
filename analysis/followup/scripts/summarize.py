"""Derived summaries from saved numeric results."""
from pathlib import Path
import pandas as pd

def summarize(results):
    results=Path(results)
    frame=pd.read_csv(results/'conditional_distance_bounds.csv')
    frame.groupby(['panel','drug'],as_index=False).agg(distance_lower_pp=('distance_lower_pp','min'),distance_upper_pp=('distance_upper_pp','max')).to_csv(results/'source_scenario_union.csv',index=False)
    bins=pd.read_csv(results/'benchmark/benchmark_calibration.csv');rows=[]
    for method,g in bins.groupby('method'):rows.append(dict(method=method,descriptive_expected_calibration_error=float((g.n_predictions*(g.mean_probability-g.observed_frequency).abs()).sum()/g.n_predictions.sum())))
    pd.DataFrame(rows).to_csv(results/'benchmark/benchmark_calibration_summary.csv',index=False)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--results',required=True);args=parser.parse_args();summarize(args.results)
