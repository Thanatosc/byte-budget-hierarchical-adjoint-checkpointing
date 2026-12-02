"""Time byte-budget checkpoint policies on a public 2-D seismic velocity model."""

import argparse
from functools import cache, partial
import hashlib
import itertools
import json
from pathlib import Path
import random
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter
sys.path.append(str(Path(__file__).with_name(".deps")))
import zfpy


def lap(u):
    out = -4 * u
    out[1:, :] += u[:-1, :]
    out[:-1, :] += u[1:, :]
    out[:, 1:] += u[:, :-1]
    out[:, :-1] += u[:, 1:]
    return out


def edge_damping(shape):
    x, z = shape
    a = np.minimum(np.arange(x), np.arange(x)[::-1])
    b = np.minimum(np.arange(z), np.arange(z)[::-1])
    depth = np.minimum(a[:, None], b[None, :])
    return np.exp(-0.035 * (np.maximum(0, 14 - depth) / 14) ** 2).astype(np.float32)


class Acoustic:
    def __init__(self, m, damp, steps, shot, receiver_depth=15):
        self.m = m
        self.damp = damp
        self.steps = steps
        self.source = (int(m.shape[0] * shot), receiver_depth)
        self.receivers = (np.arange(12, m.shape[0] - 12, 4), receiver_depth)
        period = (np.arange(steps) - 26) / 9
        self.wavelet = ((1 - 2 * period**2) * np.exp(-period**2)).astype(m.dtype)

    def zero(self):
        return np.zeros_like(self.m), np.zeros_like(self.m)

    def advance(self, state, t):
        previous, current = state
        following = 2 * current - previous + self.m * lap(current)
        following[self.source] += self.wavelet[t]
        following *= self.damp
        return current, following

    def forward(self, callback=None, keep=False):
        state = self.zero()
        seismograms = [state[1][self.receivers].copy()]
        trajectory = []
        for t in range(self.steps):
            if callback:
                callback(t, state)
            if keep:
                trajectory.append(state[1])
            state = self.advance(state, t)
            seismograms.append(state[1][self.receivers].copy())
        return np.asarray(seismograms), trajectory

    def exact_gradient(self, target):
        modeled, trajectory = self.forward(keep=True)
        consume, gradient = self.adjoint(modeled - target)
        for t in reversed(range(self.steps)):
            consume(t, trajectory[t])
        return gradient

    def adjoint(self, residual):
        gradient = np.zeros(self.m.shape, dtype=np.float64)
        lam_after, lam_now = self.zero()
        lam_after[self.receivers] = residual[-1]
        lam_now[self.receivers] = residual[-2]
        expected = self.steps - 1

        def consume(t, u):
            nonlocal lam_after, lam_now, expected
            assert t == expected
            expected -= 1
            value = self.damp * lam_after
            gradient[:] += value * lap(u)
            lam_now += 2 * value + lap(self.m * value)
            earlier = -value
            if t:
                earlier[self.receivers] += residual[t - 1]
            lam_after, lam_now = lam_now, earlier

        return consume, gradient


def encoded(state, atol):
    return zfpy.compress_numpy(np.stack(state), tolerance=atol)


@cache
def replay_steps(length, scratch):
    return sum(t - 1 for t in range(length, 0, -scratch))


def objective(left, right, scratch):
    return replay_steps(right - left, scratch)


def select_anchors(candidate_sizes, budget, horizon, scratch, *, edge_cost=None,
                   statistics=None):
    """Select retained anchors; optional statistics do not change the objective."""
    cost = edge_cost or partial(objective, scratch=scratch)
    times = [0, *candidate_sizes, horizon]
    states = [{0: (0, ())}]
    if statistics is not None:
        statistics.clear()
        statistics.update(candidate_count=len(candidate_sizes), total_pareto_states=1,
                          maximum_frontier=1, attempted_transitions=0, vertices=[])
    for right in times[1:]:
        best = {}
        if statistics is not None:
            transitions = sum(len(previous) for previous in states)
        for left, prev in zip(times, states):
            incremental = cost(left, right)
            for used, (work, trace) in prev.items():
                after = used + candidate_sizes.get(right, 0)
                if after > budget:
                    continue
                proposal = (work + incremental, (*trace, right))
                if after not in best or proposal < best[after]:
                    best[after] = proposal
        frontier = {}
        fewest = float("inf")
        for used, item in sorted(best.items()):
            if item[0] < fewest:
                fewest = item[0]
                frontier[used] = item
        states.append(frontier)
        if statistics is not None:
            statistics["total_pareto_states"] += len(frontier)
            statistics["maximum_frontier"] = max(
                statistics["maximum_frontier"], len(frontier))
            statistics["attempted_transitions"] += transitions
            statistics["vertices"].append(dict(
                time=right, frontier_size=len(frontier),
                distinct_feasible_bytes=len(best), attempted_transitions=transitions))
    value, trace = min(states[-1].values())
    anchors = trace[:-1]
    if statistics is not None:
        statistics.update(objective=value,
                          selected_predicted_bytes=sum(candidate_sizes[t] for t in anchors))
    return anchors


class Checkpoints:
    def __init__(self, budget, horizon, scratch, *, edge_cost=None):
        self.budget = budget
        self.horizon = horizon
        self.edge_cost = edge_cost or partial(objective, scratch=scratch)
        self.live = {}
        self.bytes = self.peak = self.evicted = 0

    def save(self, t, code):
        if len(code) > self.budget:
            return
        # Make space before retaining a fresh code; compressor workspace is separate.
        used = self.bytes
        victims = []
        times = sorted([0, *self.live, t, self.horizon])
        while used + len(code) > self.budget:
            candidates = []
            for a, b, c in zip(times, times[1:], times[2:]):
                size = len(code) if b == t else len(self.live[b])
                extra = self.edge_cost(a, c) - self.edge_cost(a, b) - self.edge_cost(b, c)
                candidates.append((extra / size, b))
            drop = min(candidates)[1]
            if drop == t:
                return
            times.remove(drop)
            used -= len(self.live[drop])
            victims.append(drop)
        for drop in victims:
            del self.live[drop]
        self.evicted += len(victims)
        self.live[t] = code
        self.bytes = used + len(code)
        self.peak = max(self.peak, self.bytes)


def run(acoustic, target, selected, budget, scratch, atol, reference, *, gradient_out=None):
    storage = Checkpoints(budget, acoustic.steps, scratch)
    selected = set(selected)
    encoded_count = 0
    compression = 0.0
    compress_input_bytes = 0

    def capture(t, state):
        nonlocal encoded_count, compression, compress_input_bytes
        if t in selected:
            start = perf_counter()
            code = encoded(state, atol)
            compression += perf_counter() - start
            encoded_count += 1
            compress_input_bytes += state[0].nbytes * 2
            storage.save(t, code)

    start = perf_counter()
    signal, _ = acoustic.forward(capture)
    forward_seconds = perf_counter() - start
    residual = signal - target
    consume, gradient = acoustic.adjoint(residual)
    starts = [0, *sorted(storage.live), acoustic.steps]
    restored = 0
    executed = 0
    decompression = 0.0
    reverse_start = perf_counter()
    for first, last in reversed(list(itertools.pairwise(starts))):
        if first:
            restored += 1
            start = perf_counter()
            previous, current = zfpy.decompress_numpy(storage.live.pop(first))
            decompression += perf_counter() - start
        else:
            previous, current = acoustic.zero()
        for end in range(last, first, -scratch):
            needed = max(first, end - scratch)
            state = previous, current
            chunk = []
            for step in range(first, end):
                if step >= needed:
                    chunk.append(state[1])
                if step + 1 < end:
                    state = acoustic.advance(state, step)
                    executed += 1
            for step, value in zip(range(end - 1, needed - 1, -1), reversed(chunk)):
                consume(step, value)
    reverse_seconds = perf_counter() - reverse_start
    assert executed == sum(objective(a, b, scratch) for a, b in itertools.pairwise(starts))
    if gradient_out is not None:
        np.copyto(gradient_out, gradient)
    metrics = dict(
        forward_seconds=forward_seconds, reverse_seconds=reverse_seconds,
        seconds=forward_seconds + reverse_seconds, compress_seconds=compression,
        decompress_seconds=decompression,
        compressed_candidates=encoded_count, input_bytes_to_codec=compress_input_bytes,
        peak_checkpoint_bytes=storage.peak, fixed_scratch_bytes=scratch * acoustic.m.nbytes,
        discarded=storage.evicted, checkpoints=starts[1:-1], restores=restored,
        replay_steps=executed, objective=0.5 * float(np.sum(residual.astype(np.float64)**2)),
    )
    if reference is not None:
        metrics["relative_gradient_error"] = float(
            np.linalg.norm(gradient - reference) / np.linalg.norm(gradient)
        )
    return metrics


def revolve_schedule(steps, stride, slots, io_cost):
    from hrevolve_ref.base import Architecture
    from hrevolve_ref.hrevolve import HRevolve

    last_block = (steps - 1) // stride
    write_cost, read_cost = (io_cost, io_cost) if np.isscalar(io_cost) else io_cost
    for count in dict.fromkeys((slots + 1, max(1, slots))):
        architecture = Architecture(None, wd=[write_cost], rd=[read_cost], sizes=[count])
        actions = HRevolve(last_block, last_block, architecture).oplist
        pending, writes, final_reads = set(), set(), set()
        for i in reversed(range(len(actions))):
            action = actions[i]
            if action.type not in ("Read", "Write", "Discard") or not action.index[1]:
                continue
            key = action.index[1]
            if action.type == "Read":
                if key not in pending:
                    final_reads.add(i)
                pending.add(key)
            else:
                if action.type == "Write" and key in pending:
                    writes.add(i)
                pending.discard(key)
        assert not pending
        live = set()
        peak_count = 0
        for i, action in enumerate(actions):
            if i in writes:
                live.add(action.index[1])
                peak_count = max(peak_count, len(live))
            elif i in final_reads:
                live.remove(action.index[1])
        if peak_count <= slots:
            return actions, writes, final_reads
    raise AssertionError("H-Revolve payload count exceeds the allotted slots")


def run_revolve(acoustic, target, plan, budget, stride, atol, reference, rate=None, *, gradient_out=None):
    nsteps = acoustic.steps
    state = acoustic.zero()
    records = [state[1][acoustic.receivers].copy()]
    snapshot = {}
    position = 0
    peak = 0
    saves = restores = forwards = 0
    forward_seconds = None
    compression = 0.0
    decompression = 0.0
    gradient = None
    start = perf_counter()

    def step(pair, t):
        nonlocal forwards
        following = acoustic.advance(pair, t)
        forwards += 1
        if forward_seconds is None:
            records.append(following[1][acoustic.receivers].copy())
        return following

    actions, writes, final_reads = plan
    for i, operation in enumerate(actions):
        kind, idx = operation.type, operation.index
        if kind == "Forward" or kind == "Forwards":
            low, high = (idx, idx) if kind == "Forward" else idx
            assert position == low * stride
            end = min((high + 1) * stride, nsteps)
            while position < end:
                state = step(state, position)
                position += 1
        elif kind in ("Write", "Read", "Discard"):
            time = idx[1] * stride
            if kind == "Write":
                assert position == time
                if i in writes:
                    before = perf_counter()
                    code = (encoded(state, atol) if rate is None
                            else zfpy.compress_numpy(np.stack(state), rate=rate))
                    compression += perf_counter() - before
                    saves += 1
                    held = sum(len(payload) for slot, payload in snapshot.items() if slot != time)
                    if held + len(code) > budget:
                        return {"completed": False, "needed_checkpoint_bytes": held + len(code),
                                "time_before_overflow": perf_counter() - start}
                    snapshot[time] = code
                    peak = max(peak, held + len(code))
            elif kind == "Read":
                position = time
                if time:
                    restores += 1
                    before = perf_counter()
                    state = tuple(zfpy.decompress_numpy(snapshot[time]))
                    decompression += perf_counter() - before
                    if i in final_reads:
                        del snapshot[time]
                else:
                    state = acoustic.zero()
            elif time:
                snapshot.pop(time, None)
        elif kind == "Backward":
            assert position == idx * stride
            end = min(position + stride, nsteps)
            segment = []
            pair = state
            for t in range(position, end):
                segment.append(pair[1])
                if t + 1 < end or forward_seconds is None:
                    pair = step(pair, t)
            if forward_seconds is None:
                assert len(records) == nsteps + 1
                forward_seconds = perf_counter() - start
                residual = np.asarray(records) - target
                consume, gradient = acoustic.adjoint(residual)
            for t, value in zip(range(end - 1, position - 1, -1), reversed(segment)):
                consume(t, value)
        else:
            raise ValueError(f"Unexpected H-Revolve action: {kind}")

    elapsed = perf_counter() - start
    if gradient_out is not None:
        np.copyto(gradient_out, gradient)
    metrics = dict(completed=True, seconds=elapsed, forward_seconds=forward_seconds,
                   reverse_seconds=elapsed - forward_seconds, compress_seconds=compression,
                   decompress_seconds=decompression,
                   compressed_candidates=saves, restores=restores, replay_steps=forwards - nsteps,
                   peak_checkpoint_bytes=peak, fixed_scratch_bytes=stride * acoustic.m.nbytes,
                   objective=0.5 * float(np.sum(residual.astype(np.float64)**2)))
    if reference is not None:
        metrics["relative_gradient_error"] = float(
            np.linalg.norm(gradient - reference) / np.linalg.norm(gradient)
        )
    return metrics


def prepare(raw, shots, steps, stride, atol, depth=15):
    if raw.suffix == ".npy":
        field = np.load(raw, allow_pickle=False)
    else:
        field = np.fromfile(raw, dtype="<f4").reshape(1601, 401)[301:-300]
    velocity = np.ascontiguousarray(field[::3, ::3], dtype=np.float32)
    assert np.isfinite(velocity).all() and velocity.min() > 0
    if not 0 <= depth < velocity.shape[1]:
        raise ValueError("Receiver depth lies outside the velocity grid")
    delta = np.float32(0.65 / velocity.max())
    truth = (velocity * delta) ** 2
    smoothed = (gaussian_filter(velocity, 5) * delta) ** 2
    damp = edge_damping(velocity.shape)
    for shot in shots:
        observed = Acoustic(truth, damp, steps, shot, depth).forward()[0]
        model = Acoustic(smoothed, damp, steps, shot, depth)
        sizes = {}

        def trace(t, state):
            if t and t % stride == 0:
                sizes[t] = len(encoded(state, atol))

        model.forward(trace)
        reference = model.exact_gradient(observed)
        if not np.isfinite(reference).all() or np.linalg.norm(reference) == 0:
            raise ValueError("A nonzero reference gradient is required for the error metric")
        yield model, observed, sizes, reference


def benchmark(path, steps, stride, scratch, atol, repeats, hrevolve, depth):
    shots = (0.19, 0.52, 0.81)
    workloads = list(prepare(path, shots, steps, stride, atol, depth))
    rng = random.Random(1170)
    for index, (model, observed, sizes, reference) in enumerate(workloads):
        # Forecast from a different source location, at the same solver/codec settings.
        prediction = workloads[index - 1][2]
        fixed_size = max(sizes.values())
        observations = []
        for fraction in (0.15, 0.3, 0.55):
            budget = int(sum(sizes.values()) * fraction)
            equal = {t: fixed_size for t in sizes}
            policies, planning = {}, {}
            for name, trace in (("fixed_padded", equal), ("forecast_only", prediction),
                                ("byte_oracle", sizes), ("online_all", None)):
                start = perf_counter()
                policies[name] = select_anchors(trace, budget, steps, scratch) if trace else tuple(sizes)
                planning[name] = perf_counter() - start
            if hrevolve:
                start = perf_counter()
                policies["hrevolve_1tier"] = revolve_schedule(steps, stride, budget // fixed_size, 0.5)
                planning["hrevolve_1tier"] = perf_counter() - start
            for rep in range(repeats):
                for name in rng.sample(list(policies), len(policies)):
                    if name == "hrevolve_1tier":
                        result = run_revolve(model, observed, policies[name], budget, stride, atol, reference)
                        if not result["completed"]:
                            observations.append(dict(policy=name, rep=rep, fraction=fraction,
                                                     budget=budget, **result))
                            continue
                    else:
                        result = run(model, observed, policies[name], budget, scratch, atol, reference)
                    assert result["peak_checkpoint_bytes"] <= budget
                    observations.append(dict(policy=name, rep=rep, fraction=fraction, budget=budget,
                                             planning_seconds=planning[name], **result))
        print(json.dumps(dict(
            dataset=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            shot=shots[index], grid=model.m.shape, steps=steps, checkpoint_stride=stride,
            scratch_states=scratch, zfp_tolerance=atol, measured_sizes=sizes,
            forecast_sizes=prediction, observations=observations,
        )), flush=True)


def rate_sweep(path, steps, stride, atol, repeats, rates, depth, slot_sweep):
    shots = (0.19, 0.52, 0.81)
    rng = random.Random(932)
    workloads = list(prepare(path, shots, steps, stride, atol, depth))
    for index, (model, observed, sizes, reference) in enumerate(workloads):
        initial = np.stack(model.zero())
        prediction = workloads[index - 1][2]
        rows = []
        for fraction in (0.15, 0.3, 0.55):
            budget = int(sum(sizes.values()) * fraction)
            plans = {}
            quantiles = {"fixed_accuracy": 1.0}
            if slot_sweep:
                quantiles.update({"accuracy_q80": 0.8, "accuracy_q65": 0.65, "accuracy_q50": 0.5})
            seen_slots = set()
            for rate in [*rates, *quantiles]:
                code_size = (int(np.quantile(list(sizes.values()), quantiles[rate], method="higher"))
                             if rate in quantiles else len(zfpy.compress_numpy(initial, rate=rate)))
                slots = budget // code_size
                if rate in quantiles and slots in seen_slots:
                    continue
                if rate in quantiles:
                    seen_slots.add(slots)
                start = perf_counter()
                actions = revolve_schedule(steps, stride, slots, 0.5)
                plans[rate] = actions, code_size, perf_counter() - start
            start = perf_counter()
            selected = select_anchors(prediction, budget, steps, stride)
            plans["forecast"] = selected, None, perf_counter() - start
            for rep in range(repeats):
                for rate in rng.sample(list(plans), len(plans)):
                    actions, code_size, planning = plans[rate]
                    if rate == "forecast":
                        result = run(model, observed, actions, budget, stride, atol, reference)
                    else:
                        fixed_rate = None if rate in quantiles else rate
                        result = run_revolve(model, observed, actions, budget, stride, atol, reference,
                                             fixed_rate)
                    rows.append(dict(rate=rate, reserved_bytes_per_slot=code_size,
                                     budget=budget, fraction=fraction, rep=rep,
                                     planning_seconds=planning, **result))
        print(json.dumps(dict(model=path.name, shot=shots[index], grid=list(model.m.shape),
                              steps=steps, stride=stride, receiver_depth=depth, atol=atol,
                              rate_trials=rows)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--scratch", type=int, default=16)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--hrevolve", action="store_true")
    parser.add_argument("--fixed-rates", type=float, nargs="+")
    parser.add_argument("--slot-sweep", action="store_true")
    parser.add_argument("--receiver-depth", type=int, default=15)
    args = parser.parse_args()
    if args.hrevolve and args.scratch != args.stride:
        parser.error("Use the same scratch and stride for the H-Revolve comparison")
    if args.fixed_rates or args.slot_sweep:
        if args.scratch != args.stride:
            parser.error("Use identical scratch and stride when comparing fixed rates")
        rate_sweep(args.model, args.steps, args.stride, args.atol, args.repeats,
                   args.fixed_rates or [], args.receiver_depth, args.slot_sweep)
    else:
        benchmark(args.model, args.steps, args.stride, args.scratch, args.atol, args.repeats,
                  args.hrevolve, args.receiver_depth)
