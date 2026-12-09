"""Command-line entry point for one job: `python -m lensenv.runner <job> --payload '{...}' --out result.json`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lensenv.jobs import JOBS, run_job


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m lensenv.runner", description=__doc__)
    parser.add_argument("job", choices=sorted(JOBS))
    parser.add_argument("--payload", default="{}", help="JSON object, or @path/to/payload.json")
    parser.add_argument("--out", help="write the result JSON here as well as to stdout")
    args = parser.parse_args(argv)
    text = Path(args.payload[1:]).read_text() if args.payload.startswith("@") else args.payload
    result = run_job(args.job, json.loads(text))
    blob = json.dumps(result, indent=1, default=float)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(blob)
    sys.stdout.write(blob + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
