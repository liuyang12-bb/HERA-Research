"""Write or verify the immutable archives for this experimental phase."""

import argparse
from hashlib import sha256
from pathlib import Path

from .fixture import ROOT


def content(folder):
    for name in sorted(folder.rglob("*")):
        if name.is_file() and name.name!="SHA256SUMS.txt":
            with name.open("rb") as f:
                digest=sha256()
                while data:=f.read(2**20):
                    digest.update(data)
            yield f"{digest.hexdigest()}  {name.relative_to(folder).as_posix()}\n"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--results",type=Path,default=ROOT/"results")
    args=parser.parse_args()
    manifest=args.results/"SHA256SUMS.txt"
    observed="".join(content(args.results))
    if not observed:
        raise ValueError("No H2.8 archives to checksum")
    if args.verify:
        if manifest.read_text(encoding="utf-8")!=observed:
            raise ValueError("H2.8 SHA256 verification failed")
    else:
        manifest.write_text(observed,encoding="utf-8",newline="\n")
    print(f"Verified {len(observed.splitlines())} result files")


if __name__=="__main__":
    main()
