"""Fetch Taillard's ta01-ta80 and their bounds into data/taillard/ (git-ignored, never committed).

Source: github.com/thomasWeise/jsspInstancesAndResults (GPL-3.0), pinned to a commit and checked
with SHA-256. Bounds (LB, best known solution) are a snapshot dated 2020-11, the repo's last update.
Instances: E. Taillard, "Benchmarks for basic scheduling problems", EJOR 64 (1993).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jssp.instances import parse_taillard  # noqa: E402

COMMIT = "29a50db4b0e9b83469f1d262fe6a1d27f2991135"
BASE = f"https://raw.githubusercontent.com/thomasWeise/jsspInstancesAndResults/{COMMIT}/data-raw/"
BOUNDS_DATE = "2020-11"

# file name -> SHA-256, in Taillard's numbering order (10 instances per file)
INSTANCE_FILES = {
    "tai015_15.txt": "241af7228d73977a9a1d6dc49f8b2d354348634d73e30850e4d4a2b782a71a0d",
    "tai020_15.txt": "584933fe2338becda3a7c0012b258ba07dfc87b556b09fc1d2284291f8ad9366",
    "tai020_20.txt": "d7cb38afd41ac82609e254065f021bd58f0a1458ef11531d08a7e602fe4e25ea",
    "tai030_15.txt": "dd4c5f06be5fe0c215d695e97b52c26a0a6f08f5a9a19d9486ed9ea8682c3f9f",
    "tai030_20.txt": "fa6631f4411187bb1b43e4c444293227852860fa56f3ea6e14f48a294adbd3b9",
    "tai050_15.txt": "53d63445f0977640f5f3f5db9a093c05fdbb433bbd02d347637910794920211b",
    "tai050_20.txt": "9ca58b7562590802d58bec8494310a047afb370160ce692d4fd3a1d519ad512c",
    "tai100_20.txt": "ba7bb87127fef9d1620b7325b12d387c22b822f3f2665723d6321d4068f3bd8f",
}
BOUNDS_SHA = "6053d9ea43e28a97731332e49a3c45262c03b3a8c6f2797842829e78ee5d1c32"


def fetch(path: str, sha256: str, cache: Path) -> str:
    """Download (or reuse the cached copy of) a pinned file and verify it."""
    target = cache / Path(path).name
    if target.exists():
        data = target.read_bytes()
    else:
        with urllib.request.urlopen(BASE + path, timeout=60) as response:
            data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise RuntimeError(f"{path}: SHA-256 {digest} does not match the pinned {sha256}")
    target.write_bytes(data)
    return data.decode()


def split_instances(text: str) -> list[str]:
    """One chunk of Taillard-format text per instance (each starts with its 'Nb of jobs' line)."""
    chunks: list[list[str]] = []
    for line in text.splitlines():
        if line.startswith("Nb of jobs"):
            chunks.append([])
        if chunks and line.strip():
            chunks[-1].append(line)
    return ["\n".join(chunk) + "\n" for chunk in chunks]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "taillard")
    args = parser.parse_args()
    cache = args.out / "source"
    cache.mkdir(parents=True, exist_ok=True)

    bounds = fetch("instances/instances_with_bks.txt", BOUNDS_SHA, cache)
    table = {row["inst.id"]: row for row in csv.DictReader(io.StringIO(bounds))}

    rows, index = [], 0
    for name, sha in INSTANCE_FILES.items():
        chunks = split_instances(fetch(f"instance-data/taillard/{name}", sha, cache))
        if len(chunks) != 10:
            raise RuntimeError(f"{name}: expected 10 instances, found {len(chunks)}")
        for chunk in chunks:
            index += 1
            ident = f"ta{index:02d}"
            inst = parse_taillard(chunk, ident)
            row = table[ident]
            if (int(row["inst.jobs"]), int(row["inst.machines"])) != (inst.n_jobs, inst.n_machines):
                raise RuntimeError(f"{ident}: size does not match the bounds table")
            lb, bks = int(row["inst.opt.bound.lower"]), int(row["inst.bks"])
            if not inst.lower_bound() <= bks or not lb <= bks:
                raise RuntimeError(f"{ident}: inconsistent bounds lb={lb} bks={bks}")
            (args.out / f"{ident}.txt").write_text(chunk)
            rows.append({"instance": ident, "jobs": inst.n_jobs, "machines": inst.n_machines,
                         "lb": lb, "bks": bks, "bounds_date": BOUNDS_DATE})

    with (args.out / "bounds.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} instances and bounds.csv ({BOUNDS_DATE}) to {args.out}")


if __name__ == "__main__":
    main()
