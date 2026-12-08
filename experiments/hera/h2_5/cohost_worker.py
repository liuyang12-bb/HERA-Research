"""Isolate one cohost attempt inside its own inherited Windows Job Object."""

import argparse
from pathlib import Path
import json

from .collect import run_group,write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--request",type=Path,required=True)
    cli.add_argument("--response",type=Path,required=True)
    argv = cli.parse_args()
    envelope = json.loads(argv.request.read_text(encoding="utf-8"))
    options = argparse.Namespace(**envelope["options"])
    for name in ("matrix","data","cgroup_root"):
        value = getattr(options,name)
        setattr(options,name,Path(value) if value is not None else None)
    rows,logs = run_group(options,envelope["matrix"],envelope["names"],envelope["repeat"],
                          argv.request.parent,envelope["pair"],inside_parent=True)
    write_json(argv.response,{"profiles":rows,"logs":logs})


if __name__ == "__main__":
    main()
