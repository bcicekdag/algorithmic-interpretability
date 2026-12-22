"""Download a sweep from the Modal volume; optionally unstack it into per-model files.

    python scripts/download.py --sweep sweep            # -> results/sweep/
    python scripts/download.py --sweep pilot --unstack  # also results/pilot/models/...

Wraps `modal volume get a5-frontier runs/<sweep> results/<sweep>`. With --unstack, every
stacked weights file becomes one plain single-model file per member,
models/<group>_d<d>_L<L>_s<seed>/step_<NNNNNN>.safetensors, loadable with
`a5frontier.checkpoint.load_unstacked`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VOLUME = "a5-frontier"


def modal_cli() -> str:
    """The `modal` CLI: on PATH, or next to this interpreter (an unactivated venv)."""
    found = shutil.which("modal") or shutil.which("modal", path=str(Path(sys.executable).parent))
    if found is None:
        sys.exit("modal CLI not found: pip install modal, or activate the venv that has it")
    return found


def download(sweep: str, dest: Path, volume: str = VOLUME) -> None:
    # `modal volume get` puts the folder *inside* an existing destination, so download
    # into a fresh temporary directory and move it into place.
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        target = Path(tmp) / sweep
        subprocess.run([modal_cli(), "volume", "get", volume, f"runs/{sweep}", str(target)], check=True)
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(target), str(dest))


def unstack_sweep(sweep_dir: Path) -> int:
    from a5frontier.checkpoint import unstack_weights_file
    from a5frontier.config import JobConfig
    from a5frontier.model import build_model

    n = 0
    for job_json in sorted(sweep_dir.glob("*/depth*/job.json")):
        job_dir = job_json.parent
        job = JobConfig.from_dict(json.loads(job_json.read_text())["config"])
        ref_kwargs = build_model(job, init=False).ref_kwargs()
        tag = job_dir.parent.name  # A5, S3 or S3_strict_fp32
        for w in sorted((job_dir / "weights").glob("step_*.safetensors")):
            n += len(unstack_weights_file(w, sweep_dir / "models", tag, ref_kwargs))
        print(f"unstacked {job_dir.relative_to(sweep_dir)}")
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sweep", required=True, help="sweep_name, e.g. pilot or sweep")
    ap.add_argument("--results", default=str(ROOT / "results"))
    ap.add_argument("--volume", default=VOLUME)
    ap.add_argument("--unstack", action="store_true")
    ap.add_argument("--skip-download", action="store_true",
                    help="only unstack an already-downloaded sweep")
    args = ap.parse_args(argv)

    dest = Path(args.results) / args.sweep
    if not args.skip_download:
        download(args.sweep, dest, args.volume)
        print(f"downloaded runs/{args.sweep} -> {dest}")
    if args.unstack:
        print(f"wrote {unstack_sweep(dest)} single-model files under {dest / 'models'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
