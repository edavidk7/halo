"""Play lensenv episodes by hand or from a coding agent, against sessions held in a Colab kernel.

    python colab/play.py start --level 1 --episode 0 --policy sonnet   # prints the briefing; saves PNGs
    python colab/play.py start --level 1 --episode 0 --text            # numbers only, no images
    python colab/play.py start --real real-0d241f0a39 --policy opus    # a real system, by its anonymous id
    python colab/play.py act <session_id> '{"tool": "fit", ...}'      # one tool call (or @action.json)
    python colab/play.py records --out records.json [--forfeit-open]  # finished episodes, for scoring

Each call runs one `colab exec` in the session named by $COLAB_SESSION (default "lens"); calls from parallel
players are serialized by a lock file. Images come back as PNG files under $PLAY_DIR (default ./play) and the
printed JSON names their paths. Scores and truth stay in the kernel: a submit prints only that the episode ended.
"""

from __future__ import annotations

import argparse
import base64
import fcntl
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

MARK = "@@LENSENV@@"
IMAGE_KEYS = ("data_png", "png", "model_png", "residual_png")
KERNEL_SETUP = """
import os, json
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", "/content/jax_cache")
os.environ.setdefault("LENSENV_REAL_DIR", "/content/real_systems")
from lensenv.jobs import run_job
"""


def _exec(job: str, payload: dict[str, Any]) -> dict[str, Any]:
    code = KERNEL_SETUP + f"print({MARK!r} + json.dumps(run_job({job!r}, json.loads({json.dumps(payload)!r}))))\n"
    session = os.environ.get("COLAB_SESSION", "lens")
    lock_path = Path(tempfile.gettempdir()) / f"lensenv-play-{session}.lock"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code)
    with open(lock_path, "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = subprocess.run(["colab", "exec", "-s", session, "--timeout", "600", "-f", f.name],
                             capture_output=True, text=True)
    os.unlink(f.name)
    for line in out.stdout.splitlines():
        if line.startswith(MARK):
            return json.loads(line[len(MARK):])["result"]
    sys.exit(f"runner call failed:\n{out.stdout[-3000:]}\n{out.stderr[-2000:]}")


def _save_images(obj: Any, out_dir: Path, prefix: str) -> Any:
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            if k in IMAGE_KEYS and isinstance(v, str):
                name = "psf" if k == "png" else k.removesuffix("_png")
                path = out_dir / f"{prefix}_{name}.png"
                path.write_bytes(base64.b64decode(v))
                new[f"{name}_image_path"] = str(path.resolve())
            else:
                new[k] = _save_images(v, out_dir, prefix)
        return new
    if isinstance(obj, list):
        return [_save_images(v, out_dir, prefix) for v in obj]
    return obj


def _episode_dir(session_id: str) -> Path:
    d = Path(os.environ.get("PLAY_DIR", "play")) / session_id[:8]
    d.mkdir(parents=True, exist_ok=True)
    return d


def start(args: argparse.Namespace) -> None:
    if args.real:
        payload = {"real_system": args.real, "policy": args.policy}
    elif args.level is None or args.episode is None:
        sys.exit("start needs --real <id>, or --level and --episode")
    else:
        payload = {"level": args.level, "episode": args.episode, "split": args.split, "policy": args.policy}
    if args.modality is not None:
        payload["visual"] = args.modality == "visual"
    r = _exec("session_start", payload)
    sid = r["session_id"]
    print(f"session_id: {sid}\n\n{r['briefing']}\n\nOBSERVATION:")
    print(json.dumps(_save_images(r["observation"], _episode_dir(sid), "obs"), indent=1))


def act(args: argparse.Namespace) -> None:
    text = Path(args.action[1:]).read_text() if args.action.startswith("@") else args.action
    try:
        action = json.loads(text)
    except json.JSONDecodeError as err:
        sys.exit(f"action is not valid JSON: {err}")
    r = _exec("session_step", {"session_id": args.session_id, "action": action})
    if r["done"]:
        print(json.dumps({"episode_over": True, "note": "the episode has ended; its score is kept by the runner"}))
        return
    d = _episode_dir(args.session_id)
    n = len(list(d.glob("*_residual.png"))) + 1
    print(json.dumps(_save_images(r["result"], d, f"call{n:02d}"), indent=1))


def records(args: argparse.Namespace) -> None:
    r = _exec("session_records", {"forfeit_open": args.forfeit_open})
    Path(args.out).write_text(json.dumps(r["episodes"], indent=1))
    print(f"{len(r['episodes'])} finished episodes -> {args.out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start")
    s.add_argument("--level", type=int)
    s.add_argument("--episode", type=int)
    s.add_argument("--real", help="a real system's anonymous id (scored against its expert model)")
    s.add_argument("--split", default="eval")
    s.add_argument("--policy", default="agent")
    modality = s.add_mutually_exclusive_group()
    modality.add_argument("--visual", dest="modality", action="store_const", const="visual",
                          help="force images on (default: the runner config's observation.visual)")
    modality.add_argument("--text", dest="modality", action="store_const", const="text", help="numbers only")
    s.set_defaults(fn=start)
    a = sub.add_parser("act")
    a.add_argument("session_id")
    a.add_argument("action")
    a.set_defaults(fn=act)
    r = sub.add_parser("records")
    r.add_argument("--out", required=True)
    r.add_argument("--forfeit-open", action="store_true")
    r.set_defaults(fn=records)
    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
