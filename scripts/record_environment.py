"""Write python/torch/CUDA versions and `pip freeze` to results/environment.txt."""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def command_output(args: list[str]) -> str:
    try:
        run = subprocess.run(args, capture_output=True, text=True, cwd=ROOT, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        return f"unavailable ({type(error).__name__})"
    return run.stdout.strip()


def torch_lines() -> list[str]:
    try:
        import torch
    except ImportError:
        return ["torch: not installed"]
    lines = [
        f"torch: {torch.__version__}",
        f"CUDA (torch build): {torch.version.cuda}",
        f"CUDA available: {torch.cuda.is_available()}",
    ]
    if torch.cuda.is_available():
        lines.append(f"cuDNN: {torch.backends.cudnn.version()}")
        lines.append(f"GPU: {torch.cuda.get_device_name(0)}")
    lines.append(f"MPS available: {torch.backends.mps.is_available()}")
    return lines


def report() -> str:
    versions = []
    for name in ("numpy", "torch-geometric", "ortools"):
        try:
            versions.append(f"{name}: {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            versions.append(f"{name}: not installed")
    lines = [
        f"recorded: {dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')}",
        f"git commit: {command_output(['git', 'rev-parse', 'HEAD'])}",
        f"platform: {platform.platform()}",
        f"python: {platform.python_version()}",
        *torch_lines(),
        *versions,
        "",
        "# pip freeze",
        command_output([sys.executable, "-m", "pip", "freeze"]),
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "environment.txt")
    args = parser.parse_args()
    text = report()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text.split("# pip freeze")[0].strip())
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
