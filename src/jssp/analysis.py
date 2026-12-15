"""Statistics on the per-schedule result rows: gaps, seed summaries, paired Wilcoxon tests."""
from __future__ import annotations

import numpy as np
import pandas as pd

KEYS = ["group", "severity", "instance", "scenario"]
METRICS = ["makespan", "gap_pct", "tardiness", "utilisation"]


def add_gap(rows: pd.DataFrame) -> pd.DataFrame:
    """Gap (%) to the reference of the same instance and scenario.

    Static synthetic: CP-SAT's makespan (the optimum, or the best found at the time limit).
    Disrupted: CP-SAT's hindsight lower bound. Static Taillard: the published best known solution.
    """
    rows = rows.copy()
    offline = rows[(rows["method"] == "cpsat_offline") & (rows["status"] == "ok")]
    offline = offline.drop_duplicates(KEYS).set_index(KEYS)
    reference = pd.Series(np.nan, index=rows.index)
    if len(offline):
        ref = offline["makespan"].where(offline.index.get_level_values("severity") == "none",
                                        offline.get("cp_bound"))
        reference = rows.join(ref.rename("ref"), on=KEYS)["ref"]
    if "bks" in rows:
        published = rows["bks"].notna() & (rows["severity"] == "none")
        reference = reference.astype(float).where(~published, rows["bks"].astype(float))
    rows["ref"] = reference.astype(float)
    rows["gap_pct"] = 100 * (rows["makespan"] / rows["ref"] - 1)
    return rows


def _t95(k: int) -> float:
    from scipy.stats import t

    return float(t.ppf(0.975, k - 1))


def summarise(rows: pd.DataFrame) -> pd.DataFrame:
    """Per (group, severity, method): each seed's mean over instances and scenarios, then the mean,
    std and 95 % t-interval half-width across seeds (empty for a single seed). Failed rows are
    counted, not averaged."""
    out = []
    for key, part in rows.groupby(["group", "severity", "method"], sort=False):
        ok = part[part["status"] == "ok"]
        row = dict(zip(["group", "severity", "method"], key))
        row |= {"rows": len(part), "failed": int((part["status"] != "ok").sum()),
                "infeasible": int((ok["feasible"].astype(bool) == False).sum()),  # noqa: E712
                "seeds": int(ok["seed"].nunique())}
        per_seed = ok.groupby("seed")[METRICS].mean()
        for metric in METRICS:
            values = per_seed[metric].dropna()
            row[metric] = values.mean() if len(values) else np.nan
            spread = values.std(ddof=1) if len(values) > 1 else np.nan
            row[f"{metric}_std"] = spread
            row[f"{metric}_ci95"] = _t95(len(values)) * spread / np.sqrt(len(values)) \
                if len(values) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def holm(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values."""
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted.tolist()


def _per_instance(rows: pd.DataFrame) -> pd.Series:
    """Instance -> makespan averaged over scenarios and seeds; only instances with every row ok."""
    expected = rows.groupby("instance").size().max()
    ok = rows[rows["status"] == "ok"].groupby("instance")["makespan"]
    return ok.mean()[ok.size() == expected]


def wilcoxon_tests(rows: pd.DataFrame, reference: str, others: list[str]) -> pd.DataFrame:
    """Paired signed-rank tests of `reference` against each other method, per (group, severity),
    on per-instance makespans. Holm correction over the comparisons of one (group, severity)."""
    out = []
    for (group, severity), part in rows.groupby(["group", "severity"], sort=False):
        ref_rows = part[part["method"] == reference]
        if ref_rows.empty:
            continue
        family = []
        for other in others:
            other_rows = part[part["method"] == other]
            if other_rows.empty:
                continue
            paired = pd.concat([_per_instance(ref_rows), _per_instance(other_rows)], axis=1,
                               join="inner", keys=["a", "b"])
            if paired.empty:
                continue
            from scipy.stats import wilcoxon  # here: a machine with no learned rows needs no scipy

            diff = paired["a"] - paired["b"]
            p = float(wilcoxon(paired["a"], paired["b"]).pvalue) if (diff != 0).any() else 1.0
            family.append({"group": group, "severity": severity, "reference": reference,
                           "other": other, "n_instances": len(paired),
                           "mean_reference": paired["a"].mean(), "mean_other": paired["b"].mean(),
                           "mean_diff_pct": float(100 * (diff / paired["b"]).mean()),
                           "wins": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                           "losses": int((diff > 0).sum()), "p": p})
        for row, adjusted in zip(family, holm([r["p"] for r in family])):
            out.append(row | {"p_holm": adjusted})
    return pd.DataFrame(out)


def degradation(rows: pd.DataFrame) -> pd.DataFrame:
    """Mean makespan increase over the same instance, method and seed without disruptions."""
    ok = rows[rows["status"] == "ok"]
    base = ok[ok["severity"] == "none"].set_index(["group", "instance", "method", "seed"])["makespan"]
    disrupted = ok[ok["severity"] != "none"].join(base.rename("static"),
                                                  on=["group", "instance", "method", "seed"])
    disrupted = disrupted.assign(delta=disrupted["makespan"] - disrupted["static"])
    return disrupted.groupby(["group", "severity", "method"], sort=False)["delta"].mean().reset_index()


def recovery(rows: pd.DataFrame) -> pd.DataFrame:
    """Single-breakdown probe, per (group, method): makespan increase over the same instance, method
    and seed without the breakdown, the share of the repair time that reaches the makespan
    (increase / repair length; above 1 if the restarted work costs more than the repair) and the
    share of schedules with no increase. Per seed first, then mean and std across seeds."""
    ok = rows[rows["status"] == "ok"]
    keys = ["group", "instance", "method", "seed"]
    base = ok[ok["severity"] == "none"].set_index(keys)["makespan"]
    hit = ok[ok["severity"] == "probe"].join(base.rename("static"), on=keys).dropna(subset=["static"])
    hit = hit.assign(delta=hit["makespan"] - hit["static"])
    hit = hit.assign(share=hit["delta"] / hit["repair_length"], absorbed=100.0 * (hit["delta"] <= 0))
    values = ["delta", "share", "absorbed", "repair_length"]
    out = []
    for (group, method), part in hit.groupby(["group", "method"], sort=False):
        per_seed = part.groupby("seed")[values].mean()
        row = {"group": group, "method": method, "n": len(part), "seeds": len(per_seed)}
        for v in values:
            row[v] = per_seed[v].mean()
            row[f"{v}_std"] = per_seed[v].std(ddof=1) if len(per_seed) > 1 else np.nan
        out.append(row)
    return pd.DataFrame(out)


def load_experiment(results, name: str) -> pd.DataFrame | None:
    """<results>/<name>.csv with gaps added, or None if that experiment has no rows."""
    path = results / f"{name}.csv"
    return add_gap(pd.read_csv(path)) if path.exists() else None
