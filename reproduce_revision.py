"""Reproduce the revised analyses from the OCCUPY CINV repository."""
import argparse
from pathlib import Path
import subprocess
import sys
import os
import tempfile
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="New directory to create after analyses and tests pass")
    dest=parser.parse_args().output.resolve()
    if dest.exists():parser.error("Choose a destination that does not yet exist")
    analysis=Path(__file__).resolve().parent/"analysis"
    if not analysis.is_dir():parser.error("Run the driver from the repository root")
    tasks=[("calibration_revision","calibration_diagnostics.py","test_calibration_diagnostics.py","--legacy","legacy_case"),("benchmark_revision","reproduce.py","test_benchmark.py","--followup","followup"),("source_revision","source_sensitivity.py","test_source_sensitivity.py","--followup","followup")]
    dest.parent.mkdir(parents=True,exist_ok=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",PYTHONUTF8="1")
    with tempfile.TemporaryDirectory(dir=dest.parent,prefix=".jpkpd-replay-") as work:
        temp=Path(work)/"results";temp.mkdir()
        for name,script,test,flag,data in tasks:
            output=temp/name
            for f,k in [(script,"--output"),(test,"--results")]:
                subprocess.run([sys.executable,"-B",str(analysis/name/f),flag,str(analysis/data),k,str(output)],check=True,env=env)
        temp.rename(dest)
if __name__=="__main__":main()

