"""Vectorised dynamic job-shop environment (PLAN.md sections 1-2).

A batch of B episodes is stored as NumPy arrays of shape (B, N), N = max_jobs * n_machines; node
id = job * n_machines + op index. An action is the node id of an eligible operation. It is inserted
at the earliest gap of its machine that the information available at time t allows (L2D left-shift).
The action fixes the operation's position in the machine sequence; its times follow from the
sequences and can move when a breakdown, a noisy duration or a repair is revealed.

Causality: nothing with a time later than the clock `t` is ever read when building observations.
All times are integers.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .dynamics import Scenario

INF = np.int64(1) << 40
N_FEATURES = 15


class VecEnv:
    def reset(self, scenarios: Sequence[Scenario]) -> dict[str, np.ndarray]:
        self.scenarios = list(scenarios)
        B = len(self.scenarios)
        m = self.scenarios[0].n_machines
        if any(s.n_machines != m for s in self.scenarios):
            raise ValueError("all scenarios in a batch need the same number of machines")
        J = max(s.n_jobs for s in self.scenarios)
        N = J * m
        self.B, self.J, self.m, self.N = B, J, m, N
        self._rows = np.arange(B)

        self.mach = np.zeros((B, N), np.int64)
        self.p_nom = np.zeros((B, N), np.int64)
        self.p_real = np.zeros((B, N), np.int64)
        self.release = np.full((B, J), INF)
        self.due = np.zeros((B, J), np.int64)
        self.scale = np.array([s.scale for s in self.scenarios], np.int64)
        self.p_max = np.array([s.p_max for s in self.scenarios], np.int64)
        n_win = max((len(w) for s in self.scenarios for w in s.windows), default=0)
        self.win_s = np.full((B, m, n_win + 1), INF)
        self.win_e = np.full((B, m, n_win + 1), INF)
        for b, s in enumerate(self.scenarios):
            size = s.n_jobs * m
            self.mach[b, :size] = s.machines.ravel()
            self.p_nom[b, :size] = s.times.ravel()
            self.p_real[b, :size] = s.real_times.ravel()
            self.release[b, : s.n_jobs] = s.release
            self.due[b, : s.n_jobs] = s.due
            for i, windows in enumerate(s.windows):
                for w, (ws, we) in enumerate(windows):
                    self.win_s[b, i, w], self.win_e[b, i, w] = ws, we

        # Job predecessor of each node; N is the "none" sentinel (its end time is always 0).
        self.jpred = np.where(np.arange(N) % m == 0, N, np.arange(N) - 1)

        self.t = np.zeros(B, np.int64)
        self.start = np.zeros((B, N), np.int64)
        self.end = np.zeros((B, N), np.int64)
        self.committed = np.zeros((B, N), bool)
        self.revealed = np.zeros((B, N), bool)  # realised duration known to the agent
        self.mpred = np.full((B, N), N, np.int64)
        self.seq = np.full((B, m, J), N, np.int64)  # machine sequences
        self.seq_len = np.zeros((B, m), np.int64)
        self.next_k = np.zeros((B, J), np.int64)
        self.down_until = np.zeros((B, m), np.int64)  # end of the latest revealed breakdown
        self.win_ptr = np.zeros((B, m), np.int64)
        self.done = np.zeros(B, bool)

        self._advance(self._rows)
        self._H = self._makespan_lb()
        return self._observe()

    # ------------------------------------------------------------------ stepping

    def step(self, actions: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
        """actions[b] is a node id; it is ignored for finished episodes."""
        actions = np.asarray(actions, np.int64)
        live = np.flatnonzero(~self.done)
        a = actions[live]
        if ((a < 0) | (a >= self.N)).any() or not self._mask[live, a].all():
            raise ValueError("invalid action: not an eligible operation")

        jobs = a // self.m
        machines = self.mach[live, a]
        pos = self._pos[live, jobs]
        start = self._est[live, jobs]

        rows = self.seq[live, machines]  # (L, J)
        slot = np.arange(self.J)
        shifted = np.concatenate([rows[:, :1], rows[:, :-1]], axis=1)
        new_rows = np.where(slot < pos[:, None], rows, shifted)
        new_rows[np.arange(len(live)), pos] = a
        self.seq[live, machines] = new_rows
        lengths = self.seq_len[live, machines]
        prev = np.where(pos > 0, new_rows[np.arange(len(live)), np.maximum(pos - 1, 0)], self.N)
        self.mpred[live, a] = prev
        has_next = pos < lengths
        succ = new_rows[has_next, pos[has_next] + 1]
        self.mpred[live[has_next], succ] = a[has_next]
        self.seq_len[live, machines] = lengths + 1

        # The gap was large enough for the nominal duration, so no other operation moves.
        self.start[live, a] = start
        self.end[live, a] = start + self.p_nom[live, a]
        self.committed[live, a] = True
        self.next_k[live, jobs] += 1

        self._advance(live)
        H = self._makespan_lb()
        reward = (self._H - H) / self.scale
        self._H = H
        return self._observe(), reward.astype(np.float64), self.done.copy()

    # ------------------------------------------------------------------ simulation

    def _candidates(self, idx: np.ndarray):
        """For each job's next operation: eligibility, insertion start and sequence position."""
        L, J, m = len(idx), self.J, self.m
        t = self.t[idx, None]
        release = self.release[idx]
        eligible = (release <= t) & (self.next_k[idx] < m)
        node = np.arange(J) * m + np.minimum(self.next_k[idx], m - 1)
        r = idx[:, None]
        machine = self.mach[r, node]
        p = self.p_nom[r, node]
        prev_end = np.where(self.next_k[idx] > 0, self.end[r, np.maximum(node - 1, 0)], 0)
        ready = np.maximum(np.maximum(prev_end, t), self.down_until[r, machine])
        ready = np.maximum(ready, np.where(eligible, release, 0))

        rows = self.seq[r, machine]  # (L, J, J)
        length = self.seq_len[r, machine]
        pad = np.zeros((L, 1), np.int64)
        start_pad = np.concatenate([self.start[idx], pad + INF], axis=1)
        end_pad = np.concatenate([self.end[idx], pad], axis=1)
        flat = rows.reshape(L, J * J)
        lr = np.arange(L)[:, None]
        seq_start = start_pad[lr, flat].reshape(L, J, J)
        seq_end = end_pad[lr, flat].reshape(L, J, J)

        # Gap i lies before the i-th operation of the sequence; gap `length` is the open end.
        before = np.concatenate([np.zeros((L, J, 1), np.int64), seq_end], axis=2)
        after = np.concatenate([seq_start, np.full((L, J, 1), INF)], axis=2)
        s = np.maximum(ready[..., None], before)
        fits = (s + p[..., None] <= after) & (np.arange(J + 1) <= length[..., None])
        pos = fits.argmax(axis=2)
        est = np.take_along_axis(s, pos[..., None], axis=2)[..., 0]
        return eligible, node, est, pos

    def _advance(self, idx: np.ndarray) -> None:
        """Reveal events in time order until a decision is due (or the episode is over)."""
        while idx.size:
            eligible, _, est, _ = self._candidates(idx)
            t = self.t[idx]
            release = self.release[idx]
            has_cand = eligible.any(axis=1)
            arrival = np.where((release > t[:, None]), release, INF).min(axis=1)
            decision = np.where(has_cand, np.maximum(t, np.where(eligible, est, INF).min(axis=1)), INF)

            window = np.take_along_axis(self.win_s[idx], self.win_ptr[idx, :, None], axis=2)[..., 0]
            flushing = ~has_cand & (arrival == INF)
            if flushing.any():
                # Only breakdowns that can still hit a committed operation matter now.
                last = np.zeros((len(idx), self.m), np.int64)
                np.maximum.at(
                    last, (np.arange(len(idx))[:, None], self.mach[idx]), self.end[idx]
                )
                window = np.where(flushing[:, None] & (window >= last), INF, window)

            noisy = self.committed[idx] & ~self.revealed[idx] & (self.p_real[idx] != self.p_nom[idx])
            noisy_start = np.where(noisy, self.start[idx], INF).min(axis=1)

            event = np.minimum(np.minimum(window.min(axis=1), arrival), noisy_start)
            go = (event <= decision) & (event < INF)

            stop = ~go
            due = idx[stop & has_cand]
            self.t[due] = decision[stop & has_cand]
            over = idx[stop & ~has_cand]
            self.done[over] = True
            self.t[over] = self.end[over].max(axis=1)
            settled = idx[stop]
            # Starts up to now with nothing surprising about them.
            self.revealed[settled] |= self.committed[settled] & (
                self.start[settled] <= self.t[settled, None]
            )

            idx = idx[go]
            if idx.size:
                self._process_events(idx, event[go], window[go])

    def _process_events(self, idx: np.ndarray, now: np.ndarray, window: np.ndarray) -> None:
        self.t[idx] = now
        now2 = now[:, None]
        self.revealed[idx] |= self.committed[idx] & (self.start[idx] < now2)

        hit = window <= now2  # (L, m)
        if hit.any():
            ptr = self.win_ptr[idx, :, None]
            win_end = np.take_along_axis(self.win_e[idx], ptr, axis=2)[..., 0]
            self.down_until[idx] = np.where(hit, win_end, self.down_until[idx])
            self.win_ptr[idx] += hit
            r = np.arange(len(idx))[:, None]
            mach = self.mach[idx]
            broke_at = np.where(hit, window, INF)[r, mach]
            # Running operations lose their progress and restart after the repair.
            interrupted = self.committed[idx] & (self.start[idx] < broke_at) & (self.end[idx] > broke_at)
            movable = self.committed[idx] & ((self.start[idx] >= now2) | interrupted)
            self._retime(idx, now, movable)

        newly = self.committed[idx] & ~self.revealed[idx] & (self.start[idx] <= now2)
        if newly.any():
            self.revealed[idx] |= newly
            duration = np.where(self.revealed[idx], self.p_real[idx], self.p_nom[idx])
            self.end[idx] = np.where(self.committed[idx], self.start[idx] + duration, 0)
            self._retime(idx, now, self.committed[idx] & (self.start[idx] > now2))

    def _retime(self, idx: np.ndarray, now: np.ndarray, movable: np.ndarray) -> None:
        """Earliest start of every movable operation given the job and machine sequences."""
        L, N = len(idx), self.N
        lr = np.arange(L)[:, None]
        duration = np.where(self.revealed[idx], self.p_real[idx], self.p_nom[idx])
        release = np.repeat(self.release[idx], self.m, axis=1)
        floor = np.maximum(release, self.down_until[idx][lr, self.mach[idx]])
        floor = np.maximum(floor, now[:, None])
        mpred = self.mpred[idx]
        start = self.start[idx]
        end = np.concatenate([self.end[idx], np.zeros((L, 1), np.int64)], axis=1)
        # The precedence graph is acyclic, so this reaches its unique fixed point.
        for _ in range(N + 1):
            ready = np.maximum(np.maximum(end[:, self.jpred], end[lr, mpred]), floor)
            new_start = np.where(movable, ready, start)
            new_end = np.where(movable, new_start + duration, end[:, :N])
            if np.array_equal(new_start, start) and np.array_equal(new_end, end[:, :N]):
                break
            start = new_start
            end[:, :N] = new_end
        else:
            raise RuntimeError("re-timing did not converge: cycle in the disjunctive graph")
        self.start[idx] = start
        self.end[idx] = end[:, :N]

    # ------------------------------------------------------------------ observation

    def _lower_bounds(self) -> np.ndarray:
        """Completion-time lower bound of every operation, shape (B, J, m)."""
        shape = (self.B, self.J, self.m)
        committed = self.committed.reshape(shape)
        end = self.end.reshape(shape)
        last_end = np.where(committed, end, 0).max(axis=2)
        present = self.release <= self.t[:, None]
        base = np.maximum(np.maximum(last_end, self.t[:, None]), np.where(present, self.release, 0))
        remaining = np.cumsum(np.where(committed, 0, self.p_nom.reshape(shape)), axis=2)
        return np.where(committed, end, base[..., None] + remaining)

    def _makespan_lb(self) -> np.ndarray:
        present = self.release <= self.t[:, None]
        lb = np.where(present[..., None], self._lower_bounds(), 0)
        return np.where(self.done, self.end.max(axis=1), lb.max(axis=(1, 2)))

    def _observe(self) -> dict[str, np.ndarray]:
        B, J, m, N = self.B, self.J, self.m, self.N
        rows = self._rows
        r = rows[:, None]
        eligible, node, est, pos = self._candidates(rows)
        eligible &= ~self.done[:, None]
        self._est, self._pos = est, pos
        mask = np.zeros((B, N + 1), bool)
        mask[r, np.where(eligible, node, N)] = True
        self._mask = mask[:, :N]

        t = self.t[:, None]
        scale = self.scale[:, None].astype(np.float64)
        present = np.repeat(self.release <= t, m, axis=1)
        committed, start, end = self.committed, self.start, self.end
        uncommitted = present & ~committed

        work = np.where(uncommitted, self.p_nom, 0)
        job_work = np.repeat(work.reshape(B, J, m).sum(axis=2), m, axis=1)
        job_ops = np.repeat(m - self.next_k, m, axis=1)
        load = np.zeros((B, m), np.int64)
        np.add.at(load, (r, self.mach), work)
        free = np.zeros((B, m), np.int64)
        np.maximum.at(free, (r, self.mach), np.where(committed, end, 0))
        free = np.maximum(free, self.down_until)

        x = np.zeros((B, N, N_FEATURES), np.float32)
        x[..., 0] = (self._lower_bounds().reshape(B, N) - t) / scale
        x[..., 1] = committed & (start > t)
        x[..., 2] = committed & (start <= t) & (end > t)
        x[..., 3] = committed & (end <= t)
        x[..., 4] = np.where(self.revealed, self.p_real, self.p_nom) / self.p_max[:, None]
        x[..., 5] = self.revealed
        x[..., 6] = job_work / scale
        x[..., 7] = job_ops / m
        x[..., 8] = self._mask
        est_node = np.zeros((B, N + 1), np.int64)
        est_node[r, np.where(eligible, node, N)] = est
        x[..., 9] = np.where(self._mask, (est_node[:, :N] - t) / scale, 0)
        down_left = np.maximum(self.down_until - t, 0)[r, self.mach]
        x[..., 10] = down_left > 0
        x[..., 11] = down_left / scale
        x[..., 12] = load[r, self.mach] / scale
        x[..., 13] = np.maximum(free[r, self.mach] - t, 0) / scale
        x[..., 14] = (np.repeat(self.due, m, axis=1) - t) / scale
        x[~present] = 0

        return {
            "x": x,
            "present": present,
            "mask": self._mask.copy(),
            "jpred": np.where(present & (self.jpred < N), self.jpred, -1),
            "mpred": np.where(self.mpred < N, self.mpred, -1),
            "t": self.t.copy(),
            "time": (self.t / self.scale).astype(np.float32),  # t / S, a global feature (MLP-PPO)
        }

    def candidate_starts(self) -> np.ndarray:
        """Earliest start of every candidate under what is known now, shape (B, N); INF elsewhere."""
        rows = self._rows[:, None]
        node = np.arange(self.J) * self.m + np.minimum(self.next_k, self.m - 1)
        starts = np.full((self.B, self.N), INF)
        starts[rows, node] = np.where(self._mask[rows, node], self._est, starts[rows, node])
        return starts

    # ------------------------------------------------------------------ results

    def schedule(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """(start, end) of episode b with shape (n_jobs, m); -1 where not yet scheduled."""
        n = self.scenarios[b].n_jobs
        size = n * self.m
        committed = self.committed[b, :size]
        start = np.where(committed, self.start[b, :size], -1)
        end = np.where(committed, self.end[b, :size], -1)
        return start.reshape(n, self.m), end.reshape(n, self.m)

    def makespan(self) -> np.ndarray:
        """Realised makespan of every episode (only meaningful once done)."""
        return self.end.max(axis=1)


class JSSPEnv:
    """Single-episode view of VecEnv (same code path, batch of one)."""

    def __init__(self) -> None:
        self.vec = VecEnv()

    def reset(self, scenario: Scenario) -> dict[str, np.ndarray]:
        return {k: v[0] for k, v in self.vec.reset([scenario]).items()}

    def step(self, action: int) -> tuple[dict[str, np.ndarray], float, bool]:
        obs, reward, done = self.vec.step(np.array([action]))
        return {k: v[0] for k, v in obs.items()}, float(reward[0]), bool(done[0])

    def schedule(self) -> tuple[np.ndarray, np.ndarray]:
        return self.vec.schedule(0)

    def makespan(self) -> int:
        return int(self.vec.makespan()[0])
