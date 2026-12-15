"""Exogenous disruption scenarios, sampled before an episode and independent of the policy."""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import yaml

from .instances import Instance

WINDOW_HORIZON = 4  # breakdowns are sampled in [0, WINDOW_HORIZON * S]


@dataclass(frozen=True)
class Severity:
    name: str
    mtbf_factor: float  # 0 disables breakdowns
    repair_factor: float
    sigma: float
    arrival_frac: float


def load_severities(path: str | Path) -> tuple[dict[str, Severity], float]:
    cfg = yaml.safe_load(Path(path).read_text())
    severities = {name: Severity(name, **vals) for name, vals in cfg["severities"].items()}
    return severities, float(cfg["due_factor"])


@dataclass(frozen=True, eq=False)
class Scenario:
    """All jobs (initial first, then arrivals) with their hidden future."""

    machines: np.ndarray  # (J, m)
    times: np.ndarray  # (J, m) nominal
    real_times: np.ndarray  # (J, m) realised
    release: np.ndarray  # (J,)
    due: np.ndarray  # (J,)
    windows: tuple[tuple[tuple[int, int], ...], ...]  # per machine, sorted, disjoint [start, end)
    n_initial: int
    scale: int  # S: lower bound of the initial instance
    p_max: int
    name: str = ""

    @property
    def n_jobs(self) -> int:
        return self.machines.shape[0]

    @property
    def n_machines(self) -> int:
        return self.machines.shape[1]


def _due(release: np.ndarray, times: np.ndarray, factor: float) -> np.ndarray:
    return release + np.ceil(factor * times.sum(axis=1)).astype(np.int64)


def static_scenario(inst: Instance, due_factor: float = 1.5) -> Scenario:
    release = np.zeros(inst.n_jobs, dtype=np.int64)
    return Scenario(
        machines=inst.machines,
        times=inst.times,
        real_times=inst.times,
        release=release,
        due=_due(release, inst.times, due_factor),
        windows=tuple(() for _ in range(inst.n_machines)),
        n_initial=inst.n_jobs,
        scale=inst.lower_bound(),
        p_max=int(inst.times.max()),
        name=inst.name,
    )


def probe_scenario(inst: Instance, at: float, repair: float, due_factor: float = 1.5
                   ) -> tuple[Scenario, dict]:
    """Single-breakdown recovery probe: the static instance with one repair window on its most loaded
    machine (ties: lowest index). It starts at `at` x S (S = makespan lower bound) and lasts
    `repair` x the mean processing time. Exogenous, so every method faces the same breakdown.
    Returns the scenario and {breakdown_machine, breakdown_start, repair_length}."""
    load = np.zeros(inst.n_machines, dtype=np.int64)
    np.add.at(load, inst.machines.ravel(), inst.times.ravel())
    machine = int(load.argmax())
    start = max(1, round(at * inst.lower_bound()))
    length = max(1, round(repair * float(inst.times.mean())))
    windows = tuple(((start, start + length),) if i == machine else () for i in range(inst.n_machines))
    scenario = replace(static_scenario(inst, due_factor), windows=windows,
                       name=f"{inst.name}/probe")
    return scenario, {"breakdown_machine": machine, "breakdown_start": start, "repair_length": length}


def sample_scenario(
    inst: Instance, scenario_seed: int, severity: Severity, due_factor: float = 1.5
) -> Scenario:
    """Deterministic in (instance, scenario_seed, severity).

    Breakdowns, noise and arrivals use separate streams, so switching one off (e.g. cutting job
    arrivals) leaves the others unchanged.
    """
    n, m = inst.n_jobs, inst.n_machines
    key = int(inst.hash()[:12], 16)
    breakdown_rng, noise_rng, arrival_rng, arrival_noise_rng = (
        np.random.default_rng(s) for s in np.random.SeedSequence([key, scenario_seed]).spawn(4)
    )
    scale = inst.lower_bound()

    n_new = int(np.ceil(severity.arrival_frac * n - 1e-9))
    machines, times = inst.machines, inst.times
    release = np.zeros(n, dtype=np.int64)
    if n_new:
        new_times = arrival_rng.integers(1, 100, size=(n_new, m))
        new_machines = np.stack([arrival_rng.permutation(m) for _ in range(n_new)])
        new_release = np.sort(arrival_rng.integers(1, max(2, scale // 2 + 1), size=n_new))
        machines = np.concatenate([machines, new_machines])
        times = np.concatenate([times, new_times])
        release = np.concatenate([release, new_release])

    real = times
    if severity.sigma > 0:
        z = noise_rng.standard_normal((n, m))
        if n_new:
            z = np.concatenate([z, arrival_noise_rng.standard_normal((n_new, m))])
        factor = np.exp(severity.sigma * z - severity.sigma**2 / 2)
        real = np.maximum(1, np.rint(times * factor)).astype(np.int64)

    windows: list[tuple[tuple[int, int], ...]] = []
    mean_p = inst.times.mean()
    for rng in breakdown_rng.spawn(m):
        machine_windows: list[tuple[int, int]] = []
        t = 0
        while severity.mtbf_factor > 0:
            t += max(1, round(rng.exponential(severity.mtbf_factor * scale)))
            if t > WINDOW_HORIZON * scale:
                break
            length = max(1, round(rng.uniform(0.5, 1.5) * severity.repair_factor * mean_p))
            machine_windows.append((t, t + length))
            t += length
        windows.append(tuple(machine_windows))

    return Scenario(
        machines=machines,
        times=times,
        real_times=real,
        release=release,
        due=_due(release, times, due_factor),
        windows=tuple(windows),
        n_initial=n,
        scale=scale,
        p_max=int(inst.times.max()),
        name=f"{inst.name}/{severity.name}/{scenario_seed}",
    )
