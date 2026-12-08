"""Verify raw profiles, attempt accounting, and immutable H2.6 result digests."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

from experiments.hera.h2_5.profiles import validate

from .collect import DESIGN


HERE=Path(__file__).resolve().parent
SUM_NAME="SHA256SUMS.txt"


def _sha(path):
    digest=sha256()
    with path.open("rb") as f:
        while chunk:=f.read(2**20):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(results):
    return "".join(f"{_sha(path)}  {path.relative_to(results).as_posix()}\n"
                   for path in sorted(results.rglob("*")) if path.is_file() and path.name!=SUM_NAME)


def verify(results,write=False):
    from jsonschema import Draft202012Validator
    schema=json.loads((HERE.parent/"h2_5"/"profile.schema.json").read_text(encoding="utf-8"))
    checker=Draft202012Validator(schema)
    d=json.loads(DESIGN.read_text(encoding="utf-8"))
    expected={"A":len(d["models"])*(len(d["A"]["primary_quota_bp"])+len(d["A"]["secondary_quota_bp"]))*d["A"]["repeats"],
              "B":len(d["B"]["levels_mib"])*d["B"]["repeats"],
              "C":len(d["models"])*len(d["C"]["conditions"])*d["C"]["repeats"]}
    source=_sha(HERE/"worker.py")
    for phase,total in expected.items():
        base=results/phase
        attempts=list(map(json.loads,(base/"run_logs.jsonl").read_text(encoding="utf-8").splitlines()))
        if len(attempts)!=total or len({x["trial"]["id"] for x in attempts})!=total:
            raise ValueError(f"Missing or duplicate {phase} trial attempts")
        with gzip.open(base/"calibration.jsonl.gz","rt",encoding="utf-8") as f:
            raw=list(map(json.loads,f))
        if len({r["trial"]["id"] for r in raw})!=len(raw):
            raise ValueError(f"Duplicate measured {phase} run")
        ids={r["trial"]["id"] for r in attempts}
        for row in raw:
            profile=row["profile"]
            checker.validate(profile)
            validate(profile)
            if profile["evidence"]["collector_sha256"]!=source or row["trial"]["id"] not in ids:
                raise ValueError(f"Trace {phase} is not bound to the archived collector")
            if len(row["raw_steps"])!=d["measured_steps"]:
                raise ValueError(f"Missing raw steps in {phase}")
            ballast=row["ballast"]
            touched=ballast["page_count_written"]*ballast["page_size_bytes"]
            if touched!=ballast["requested_bytes"] or touched>d["max_ballast_mib"]*2**20:
                raise ValueError("Invalid recorded active working set")
        print(f"{phase}: {len(raw)} raw GPU profiles and {len(attempts)} attempts; schema and source verified")
    hashed=manifest(results)
    path=results/SUM_NAME
    if write:
        path.write_text(hashed,encoding="utf-8",newline="\n")
    elif path.read_text(encoding="utf-8")!=hashed:
        raise ValueError("H2.6 checksum mismatch")
    print(f"Result manifest: {len(hashed.splitlines())} files")


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=HERE/"results")
    parser.add_argument("--write-manifest",action="store_true")
    a=parser.parse_args(argv)
    verify(a.results,a.write_manifest)


if __name__=="__main__":
    main()
