"""Print the frozen experiment matrix or explicitly launch it with per-case guards."""

import argparse
import json
from itertools import product
from pathlib import Path
import subprocess
import sys

from .benchmark import VARIANTS
from .fixture import ROOT, stored_design


def matrix(design):
    for scale,budget,seed,variant in product(
            (key for key in design["scales"] if key!="small"),design["resources"],design["seeds"],VARIANTS):
        yield scale,budget,seed,variant


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute-large",action="store_true",help="Start the prepared A/B/C matrix")
    p.add_argument("--config",type=Path,default=ROOT/"search_config.json")
    p.add_argument("--out",type=Path)
    p.add_argument("--scale",choices=("A","B","C"))
    p.add_argument("--condition",choices=("roomy","cpu_tight","ram_tight","mixed"))
    args=p.parse_args(argv)
    design=stored_design()
    cases=[case for case in matrix(design) if (args.scale is None or case[0]==args.scale)
           and (args.condition is None or case[1]==args.condition)]
    if not args.execute_large:
        print(json.dumps({"cases":cases,"executed":False},indent=2))
        return
    if args.out is None:
        p.error("--out is required to execute a sweep")
    args.out.mkdir(parents=True,exist_ok=True)
    for size,budget,seed,name in cases:
        path=args.out/f"{size}-{budget}-{seed}-{name}.json.gz"
        if path.exists():
            continue
        command=[sys.executable,"-B","-X","utf8","-m","experiments.hera.h2_8.benchmark",
                 "--scale",size,"--condition",budget,"--seed",str(seed),"--variant",name,
                 "--config",str(args.config),"--out",str(path),"--execute-large"]
        if name=="A_h27_original":
            command.extend(("--hard-timeout",str(design["legacy_guard_seconds"])))
        subprocess.run(command,check=True)


if __name__=="__main__":
    main()
