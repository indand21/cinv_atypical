"""Reproduce all follow-up calculations in a fresh directory, with a completion record."""
from pathlib import Path
import argparse,json,shutil,sys,time
import benchmark,source_audit,reassessment
from summarize import summarize

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--cases',type=int,default=1000);parser.add_argument('--draws',type=int,default=4000);args=parser.parse_args()
    output=Path(args.output)
    if output.exists() and any(output.iterdir()):raise FileExistsError('Output directory must be empty')
    output.mkdir(parents=True,exist_ok=True);started=time.time()
    benchmark.run(output/'benchmark',args.cases,args.draws)
    source_audit.run(output/'audit');reassessment.run(output/'reassessment')
    for folder in [output/'audit',output/'reassessment']:
        for file in folder.iterdir():
            if file.is_file():shutil.copy2(file,output/file.name)
    summarize(output)
    metadata={'complete':True,'cases':args.cases,'posterior_draws':args.draws,'elapsed_seconds':time.time()-started,'python':sys.version,'scope':'synthetic benchmark and conditional source scenarios; no clinical fit'}
    (output/'run_completed.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    print(json.dumps(metadata,indent=2))
if __name__=='__main__':main()
