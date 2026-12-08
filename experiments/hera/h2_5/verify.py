"""Schema-check raw profiles and verify or create a checksum manifest for result files."""

import argparse
import gzip
import json
from pathlib import Path

from .profiles import validate
from .workloads import sha_file


DIRECTORY = Path(__file__).resolve().parent
MANIFEST = "SHA256SUMS.txt"


def checksum_manifest(results):
    return "".join(f"{sha_file(path)}  {path.relative_to(results).as_posix()}\n"
                   for path in sorted(results.rglob("*"))
                   if path.is_file() and path.name!=MANIFEST)


def verify(results, *, write=False):
    from jsonschema import Draft202012Validator

    schema = json.loads((DIRECTORY/"profile.schema.json").read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    checks = Draft202012Validator(schema)
    profiles = 0
    run_ids = set()
    for path in sorted(results.rglob("profiles.jsonl.gz")):
        with gzip.open(path,"rt",encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        for row in rows:
            checks.validate(row)
            validate(row)
            key = row["run_id"],row["binding"]["placement_id"]
            if key in run_ids:
                raise ValueError(f"Duplicate run ID/placement in {path}")
            run_ids.add(key)
        status = json.loads((path.parent/"status.json").read_text(encoding="utf-8"))
        if status["completed"]!=len(rows) or status["completed"]+status["failed"]!=status["attempts"]:
            raise ValueError(f"Acquisition status mismatch in {path.parent.name}")
        profiles += len(rows)
        print(f"{path.parent.name}: {len(rows)} valid measured profiles of {status['attempts']} attempts")
    if not profiles:
        raise ValueError("No measured profiles")
    text = checksum_manifest(results)
    path = results/MANIFEST
    if write:
        path.write_text(text,encoding="utf-8",newline="\n")
    elif text!=path.read_text(encoding="utf-8"):
        raise ValueError("Result file SHA-256 manifest mismatch")
    print(f"Validated {profiles} measured profiles; {len(text.splitlines())} file hashes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=DIRECTORY/"results")
    parser.add_argument("--write-manifest",action="store_true")
    args = parser.parse_args()
    verify(args.results,write=args.write_manifest)


if __name__ == "__main__":
    main()
