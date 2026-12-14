"""JSSP instances: Taillard-style generator, seeded splits, hashing and file parsers."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SPLIT_IDS = {"train": 0, "val": 1, "test": 2, "gen": 3}


@dataclass(frozen=True, eq=False)
class Instance:
    """n jobs on m machines. machines[j, k] / times[j, k] describe the k-th operation of job j."""

    machines: np.ndarray
    times: np.ndarray
    name: str = ""

    def __post_init__(self):
        machines = np.array(self.machines, dtype=np.int64)
        times = np.array(self.times, dtype=np.int64)
        if machines.ndim != 2 or machines.shape != times.shape:
            raise ValueError("machines and times must both have shape (n_jobs, n_machines)")
        m = machines.shape[1]
        if not np.array_equal(np.sort(machines, axis=1), np.tile(np.arange(m), (len(machines), 1))):
            raise ValueError("every job must visit every machine exactly once")
        if times.min() < 1:
            raise ValueError("processing times must be positive integers")
        machines.setflags(write=False)
        times.setflags(write=False)
        object.__setattr__(self, "machines", machines)
        object.__setattr__(self, "times", times)

    @property
    def n_jobs(self) -> int:
        return self.machines.shape[0]

    @property
    def n_machines(self) -> int:
        return self.machines.shape[1]

    def lower_bound(self) -> int:
        """max(longest job, most loaded machine)."""
        load = np.zeros(self.n_machines, dtype=np.int64)
        np.add.at(load, self.machines.ravel(), self.times.ravel())
        return int(max(self.times.sum(axis=1).max(), load.max()))

    def hash(self) -> str:
        h = hashlib.sha1(np.array(self.machines.shape, dtype=np.int64).tobytes())
        h.update(self.machines.tobytes())
        h.update(self.times.tobytes())
        return h.hexdigest()


def random_instance(n: int, m: int, rng: np.random.Generator, name: str = "") -> Instance:
    """Taillard-style: p ~ U{1..99}, random machine order per job."""
    times = rng.integers(1, 100, size=(n, m))
    machines = np.stack([rng.permutation(m) for _ in range(n)])
    return Instance(machines, times, name)


def split_rng(split: str, n: int, m: int, root_seed: int) -> np.random.Generator:
    """Independent stream per (split, size)."""
    seq = np.random.SeedSequence(root_seed, spawn_key=(SPLIT_IDS[split], n, m))
    return np.random.default_rng(seq)


def make_split(split: str, n: int, m: int, count: int, root_seed: int) -> list[Instance]:
    rng = split_rng(split, n, m, root_seed)
    return [random_instance(n, m, rng, f"{split}_{n}x{m}_{i:03d}") for i in range(count)]


def assert_disjoint(splits: dict[str, list[Instance]]) -> None:
    seen: dict[str, str] = {}
    for split, instances in splits.items():
        for inst in instances:
            other = seen.setdefault(inst.hash(), split)
            if other != split:
                raise AssertionError(f"instance {inst.name} is in both '{other}' and '{split}'")


def held_out_instances(base: dict, n: int, m: int, val_count: int) -> list[Instance]:
    """Every evaluation instance of size n x m (checked pairwise disjoint); training rejects them.
    `base` is configs/base.yaml."""
    key, root = f"{n}x{m}", base["root_seed"]
    splits = {
        "val": make_split("val", n, m, max(val_count, base["splits"]["val"]["count"]), root),
        "test": make_split("test", n, m, base["splits"]["test"]["count"], root),
    }
    if key in base["splits"]["gen"]:
        splits["gen"] = make_split("gen", n, m, base["splits"]["gen"][key], root)
    assert_disjoint(splits)
    return [inst for insts in splits.values() for inst in insts]


class TrainSampler:
    """Endless training instances that never coincide with a held-out instance."""

    def __init__(self, n: int, m: int, root_seed: int, run_seed: int, held_out: list[Instance]):
        seq = np.random.SeedSequence(root_seed, spawn_key=(SPLIT_IDS["train"], n, m, run_seed))
        self.rng = np.random.default_rng(seq)
        self.n, self.m = n, m
        self.held_out = {inst.hash() for inst in held_out}
        self.rejected = 0

    def sample(self) -> Instance:
        while True:
            inst = random_instance(self.n, self.m, self.rng, "train")
            if inst.hash() not in self.held_out:
                return inst
            self.rejected += 1


def _numbers(lines: list[str]) -> np.ndarray:
    return np.array([int(tok) for line in lines for tok in line.split()], dtype=np.int64)


def parse_orlib(text: str, name: str = "") -> Instance:
    """OR-Library / JSPLIB format: 'n m', then n rows of (machine, time) pairs, machines 0-based."""
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    n, m = _numbers(lines[:1])[:2]
    values = _numbers(lines[1:])
    if values.size != 2 * n * m:
        raise ValueError(f"expected {2 * n * m} numbers, got {values.size}")
    pairs = values.reshape(n, m, 2)
    return Instance(pairs[..., 0], pairs[..., 1], name)


def parse_taillard(text: str, name: str = "") -> Instance:
    """Taillard's original format: header, 'Times' block, 'Machines' block (1-based)."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    lower = [ln.lower() for ln in lines]
    t_at, m_at = lower.index("times"), lower.index("machines")
    header = next(ln for ln in lines[:t_at] if ln.split()[0].isdigit())
    n, m = (int(v) for v in header.split()[:2])
    times = _numbers(lines[t_at + 1 : m_at]).reshape(n, m)
    machines = _numbers(lines[m_at + 1 : m_at + 1 + n]).reshape(n, m) - 1
    return Instance(machines, times, name)


def load_taillard(directory: str | Path, name: str) -> Instance:
    """One of ta01..ta80, as written by scripts/download_taillard.py."""
    path = Path(directory) / f"{name}.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run scripts/download_taillard.py")
    return parse_taillard(path.read_text(), name)
