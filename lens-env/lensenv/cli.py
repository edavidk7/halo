"""`lensenv` command line, local and JAX-free: publish the spec schema, validate specs and claims, price a fit.

Heavy jobs run through `python -m lensenv.runner <job>` on the runner machine.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from lensenv.budget import fit_cost
from lensenv.claims import ClaimsError, validate_claims
from lensenv.dsl import SpecError, count_free_params, describe_dsl, spec_schema, validate_spec
from lensenv.levels import get_config


def _load(arg: str):
    return json.loads(Path(arg).read_text() if Path(arg).exists() else arg)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lensenv", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("schema", help="print or write the spec JSON Schema")
    p.add_argument("--level", type=int)
    p.add_argument("--out-dir", help="write spec.schema.json and spec.level<N>.schema.json here")
    p = sub.add_parser("validate", help="validate a spec (file or JSON string)")
    p.add_argument("spec")
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--method", default="MAP")
    p = sub.add_parser("cost", help="budget units a fit of this spec costs")
    p.add_argument("spec")
    p.add_argument("--level", type=int, required=True)
    p.add_argument("--method", default="MAP")
    p = sub.add_parser("claims", help="validate claims")
    p.add_argument("claims")
    p.add_argument("--level", type=int, required=True)
    p = sub.add_parser("describe", help="components and parameters a level allows")
    p.add_argument("--level", type=int, required=True)
    args = parser.parse_args(argv)

    if args.cmd == "schema":
        if args.out_dir:
            out = Path(args.out_dir)
            out.mkdir(parents=True, exist_ok=True)
            (out / "spec.schema.json").write_text(json.dumps(spec_schema(None), indent=1) + "\n")
            for level in sorted(get_config().levels):
                (out / f"spec.level{level}.schema.json").write_text(json.dumps(spec_schema(level), indent=1) + "\n")
            return 0
        print(json.dumps(spec_schema(args.level), indent=1))
        return 0
    if args.cmd == "describe":
        print(describe_dsl(args.level))
        return 0
    if args.cmd in ("validate", "cost"):
        try:
            spec = validate_spec(_load(args.spec), args.level, args.method)
        except SpecError as err:
            print(str(err), file=sys.stderr)
            return 1
        if args.cmd == "validate":
            print(json.dumps(spec, indent=1))
        else:
            n = count_free_params(spec)
            print(json.dumps({"n_free_params": n, "cost": fit_cost(n, args.method, spec["inference"]),
                              "level_budget": get_config().level(args.level).budget}))
        return 0
    if args.cmd == "claims":
        try:
            print(json.dumps(validate_claims(_load(args.claims), args.level)))
        except ClaimsError as err:
            print(str(err), file=sys.stderr)
            return 1
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
