"""Byte-budget checkpointing with Devito-generated 3D acoustic operators."""

import argparse
from functools import partial
import hashlib
from itertools import pairwise
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
import sys
from time import perf_counter

local_devito = Path(__file__).resolve().with_name(".devito")
if local_devito.is_dir():
    sys.path.insert(0, str(local_devito))

import devito
from devito import Buffer, Eq, Function, Grid, Inc, Operator, SparseTimeFunction, TimeFunction
import numpy as np

from acoustic3d_checkpoint import (
    CALIBRATION_SHOT, GRADIENT_TARGET, TEST_SHOTS, damping, load_model, plans,
)
from marmousi_checkpoint_pilot import (
    Checkpoints, encoded, objective, revolve_schedule, select_anchors, zfpy,
)


class WaveOperators:
    """The second-order damped wave recurrence and its discrete transpose."""

    def __init__(self, shape, steps, buffer_size, threads, dtype):
        self.shape, self.steps, self.threads = shape, steps, threads
        self.grid = grid = Grid(shape=shape, extent=tuple(n - 1 for n in shape), dtype=dtype)
        self.m = Function(name="coef", grid=grid, space_order=0)
        self.damp = Function(name="damp", grid=grid, space_order=0)
        depth = max(3, shape[2] // 4)
        rx, ry = np.meshgrid(np.arange(5, shape[0] - 5, 5),
                             np.arange(5, shape[1] - 5, 5), indexing="ij")
        self.receivers = rx.ravel(), ry.ravel(), np.full(rx.size, depth)
        self.source = SparseTimeFunction(name="src", grid=grid, npoint=1, nt=steps + 2)
        # Physical coordinates share the floating-point type used by the grid.
        rec_args = dict(grid=grid, npoint=rx.size, nt=steps + 2,
                        coordinates=np.column_stack(self.receivers).astype(dtype))
        self.traces = SparseTimeFunction(name="rec", **rec_args)
        self.residual = SparseTimeFunction(name="res", **rec_args)
        self.depth = depth
        self.damp.data[:] = damping(shape)
        period = (np.arange(steps) - 20) / 7.0
        self.wavelet = ((1 - 2 * period**2) * np.exp(-period**2)).astype(dtype)
        self.u = self.wavefield("u", Buffer(buffer_size))
        self.v = self.wavefield("v", None)
        self.weighted = Function(name="weighted", grid=grid, space_order=2)
        self.gradient = Function(name="grad", grid=grid, space_order=0)
        self.first = self.forward_operator(self.u, True, "Record")
        self.replay = self.forward_operator(self.u, False, "Replay")
        self.reverse = self.reverse_operator(self.u, "Reverse")

    def wavefield(self, name, save, space_order=2):
        return TimeFunction(name=name, grid=self.grid, save=save, time_order=2,
                            space_order=space_order)

    def forward_operator(self, u, record, name):
        d, m, src = self.damp, self.m, self.source
        equations = [Eq(u.forward, d * (2 * u - u.backward + m * u.laplace))]
        equations += src.inject(field=u.forward, expr=src)
        if record:
            equations += self.traces.interpolate(expr=u.forward)
        return Operator(equations, name=name, language="openmp")

    def reverse_operator(self, u, name):
        v, d, m = self.v, self.damp, self.m
        equations = [
            Eq(self.weighted, m * d * v),
            Inc(self.gradient, d * v * u.laplace),
            Eq(v.backward, 2 * d * v + self.weighted.laplace - d * v.forward),
        ]
        equations += self.residual.inject(field=v.backward, expr=self.residual)
        return Operator(equations, name=name, language="openmp")

    def apply(self, operator, first, end):
        # Logical step t uses Devito time t+1, avoiding a negative ring index.
        if end > first:
            operator.apply(time_m=first + 1, time_M=end, nthreads=self.threads,
                           nthreads_nonaffine=1)

    def set_shot(self, model, shot):
        self.m.data[:] = model
        point = (
            int(self.shape[0] * shot[0]), int(self.shape[1] * shot[1]), self.depth)
        self.source.coordinates.data[0] = point
        self.source.data[1:self.steps + 1, 0] = self.damp.data[point] * self.wavelet
        self.traces.data.fill(0)

    def pair(self, t):
        ring = np.asarray(self.u.data)
        return ring[t % len(ring)], ring[(t + 1) % len(ring)]

    def restore(self, t, pair):
        previous, current = self.pair(t)
        if pair is None:
            previous.fill(0)
            current.fill(0)
        else:
            previous[:], current[:] = pair

    def begin_reverse(self, target):
        difference = np.asarray(self.traces.data) - target
        self.v.data.fill(0)
        self.gradient.data.fill(0)
        self.v.data[self.steps % 3][self.receivers] = difference[self.steps]
        self.residual.data[1:self.steps + 1] = difference[:self.steps]
        return 0.5 * float(np.sum(difference.astype(np.float64)**2))

    def target(self, model, shot):
        self.set_shot(model, shot)
        self.restore(0, None)
        self.apply(self.first, 0, self.steps)
        return np.array(self.traces.data)

    def check_receiver_sampling(self, model):
        # A unit impulse at one known receiver must appear in that channel alone.
        for channel in sorted({0, len(self.receivers[0]) // 2, len(self.receivers[0]) - 1}):
            self.set_shot(model, CALIBRATION_SHOT)
            self.source.coordinates.data[0] = [axis[channel] for axis in self.receivers]
            self.source.data[1, 0] = 1
            self.restore(0, None)
            self.apply(self.first, 0, 1)
            expected = np.zeros(len(self.receivers[0]))
            expected[channel] = 1
            # Fast-math reciprocal rounding in interpolation is small at these coordinates.
            np.testing.assert_allclose(np.asarray(self.traces.data)[1], expected,
                                       rtol=0, atol=4e-5)

    def full_trajectory(self):
        saved = self.wavefield("saved", self.steps + 2)
        forward = self.forward_operator(saved, True, "FullRecord")
        reverse = self.reverse_operator(saved, "FullReverse")
        return forward, reverse

    def reference(self, target, operators=None):
        forward, reverse = self.full_trajectory() if operators is None else operators
        self.apply(forward, 0, self.steps)
        loss = self.begin_reverse(target)
        self.apply(reverse, 0, self.steps)
        return np.array(self.gradient.data), np.array(self.traces.data), loss


class CheckpointRun:
    def __init__(self, wave, target, budget, stride, atol):
        self.wave, self.target, self.budget = wave, target, budget
        self.stride, self.atol = stride, atol
        self.compress = self.decompress = self.reload = 0.0
        self.encode_input_bytes = self.encode_output_bytes = self.decode_output_bytes = 0
        self.replay_seconds = self.adjoint_seconds = 0.0
        self.saves = self.restores = self.replayed = 0
        self.forward_calls = self.replay_calls = self.reverse_calls = 0
        self.forward_steps = 0
        self.loss = self.forward_seconds = None
        self.wave.restore(0, None)
        self.start = perf_counter()

    def encode(self, t):
        tick = perf_counter()
        state = self.wave.pair(t)
        code = np.stack(state).tobytes() if self.atol is None else encoded(state, self.atol)
        self.compress += perf_counter() - tick
        self.encode_input_bytes = max(self.encode_input_bytes, 2 * state[0].nbytes)
        self.encode_output_bytes = max(self.encode_output_bytes, len(code))
        self.saves += 1
        return code

    def decode(self, code):
        tick = perf_counter()
        if self.atol is None:
            pair = np.frombuffer(code, dtype=self.wave.grid.dtype).reshape(2, *self.wave.shape)
        else:
            pair = zfpy.decompress_numpy(code)
        self.decompress += perf_counter() - tick
        self.decode_output_bytes = max(self.decode_output_bytes, pair.nbytes)
        self.restores += 1
        return pair

    def restore(self, t, pair):
        tick = perf_counter()
        self.wave.restore(t, pair)
        self.reload += perf_counter() - tick

    def advance(self, first, end):
        if end <= first:
            return
        if self.loss is None:
            assert first == self.forward_steps
            self.wave.apply(self.wave.first, first, end)
            self.forward_steps = end
            self.forward_calls += 1
        else:
            tick = perf_counter()
            self.wave.apply(self.wave.replay, first, end)
            self.replay_seconds += perf_counter() - tick
            self.replayed += end - first
            self.replay_calls += 1

    def begin_reverse(self):
        assert self.forward_steps == self.wave.steps
        self.forward_seconds = perf_counter() - self.start
        self.loss = self.wave.begin_reverse(self.target)

    def reverse(self, first, end):
        tick = perf_counter()
        self.wave.apply(self.wave.reverse, first, end)
        self.adjoint_seconds += perf_counter() - tick
        self.reverse_calls += 1

    def finish(self, peak, **extra):
        elapsed = perf_counter() - self.start
        return dict(
            completed=True, seconds=elapsed, forward_seconds=self.forward_seconds,
            reverse_seconds=elapsed - self.forward_seconds, objective=self.loss,
            peak_checkpoint_bytes=peak, compress_seconds=self.compress,
            codec_input_array_bytes=self.encode_input_bytes,
            codec_output_stream_bytes=self.encode_output_bytes,
            codec_decoded_array_bytes=self.decode_output_bytes,
            decompress_seconds=self.decompress, copy_restore_seconds=self.reload,
            replay_seconds=self.replay_seconds, adjoint_seconds=self.adjoint_seconds,
            compressed_candidates=self.saves, restores=self.restores, replay_steps=self.replayed,
            forward_calls=self.forward_calls, replay_calls=self.replay_calls,
            reverse_calls=self.reverse_calls, **extra,
        )

    def forecast(self, anchors, *, reuse_tail=False, retention_cost=None):
        wave = self.wave
        store = Checkpoints(self.budget, wave.steps, self.stride, edge_cost=retention_cost)
        for first, end in pairwise((0, *anchors, wave.steps)):
            self.advance(first, end)
            if end < wave.steps:
                store.save(end, self.encode(end))
        self.begin_reverse()
        starts = [0, *sorted(store.live), wave.steps]
        for first, end in reversed(list(pairwise(starts))):
            if reuse_tail and end == wave.steps:
                tail_start = max(first, end - self.stride)
                self.reverse(tail_start, end)
                end = tail_start
                if end == first:
                    store.live.pop(first, None)
                    continue
            pair = self.decode(store.live.pop(first)) if first else None
            for last in range(end, first, -self.stride):
                self.restore(first, pair)
                self.advance(first, last - 1)
                self.reverse(max(first, last - self.stride), last)
            del pair
        work = (partial(replay_with_tail, horizon=wave.steps, stride=self.stride)
                if reuse_tail else partial(objective, scratch=self.stride))
        expected = sum(work(a, b) for a, b in pairwise(starts))
        assert self.replayed == expected
        return self.finish(store.peak, anchors=starts[1:-1], evictions=store.evicted)

    def hrevolve(self, plan):
        actions, writes, final_reads = plan
        position = peak = live_bytes = 0
        stored = {}
        now_reverse = self.wave.steps
        for i, action in enumerate(actions):
            kind, idx = action.type, action.index
            if kind in ("Forward", "Forwards"):
                low, high = (idx, idx) if kind == "Forward" else idx
                assert position == low * self.stride
                end = min((high + 1) * self.stride, self.wave.steps)
                self.advance(position, end)
                position = end
            elif kind == "Write":
                assert position == idx[1] * self.stride
                if i in writes:
                    code = self.encode(position)
                    live_bytes += len(code) - len(stored.get(position, b""))
                    if live_bytes > self.budget:
                        return dict(completed=False, needed_checkpoint_bytes=live_bytes,
                                    seconds_before_overflow=perf_counter() - self.start,
                                    peak_checkpoint_bytes=peak,
                                    codec_input_array_bytes=self.encode_input_bytes,
                                    codec_output_stream_bytes=self.encode_output_bytes,
                                    codec_decoded_array_bytes=self.decode_output_bytes)
                    stored[position] = code
                    del code
                    peak = max(peak, live_bytes)
            elif kind == "Read":
                position = idx[1] * self.stride
                assert self.loss is not None
                pair = self.decode(stored[position]) if position else None
                self.restore(position, pair)
                del pair
                if i in final_reads:
                    live_bytes -= len(stored.pop(position))
            elif kind == "Discard":
                live_bytes -= len(stored.pop(idx[1] * self.stride, b""))
            elif kind == "Backward":
                assert position == idx * self.stride
                end = min(position + self.stride, self.wave.steps)
                assert end == now_reverse
                if self.loss is None:
                    assert end == self.wave.steps
                    self.advance(position, end)
                    self.begin_reverse()
                else:
                    self.advance(position, end - 1)
                self.reverse(position, end)
                now_reverse = position
            else:
                raise ValueError(f"Unexpected H-Revolve action {kind}")
        assert now_reverse == 0
        return self.finish(peak)


def relative_error(value, reference, norm):
    return float(np.linalg.norm(np.asarray(value, dtype=np.float64) - reference) / norm)


def replay_with_tail(left, right, *, horizon, stride):
    steps = objective(left, right, stride)
    return steps - (right - left - 1) if right == horizon else steps


class RuntimeCosts:
    """Predict execution cost from independent-shot CPU and codec measurements."""

    def __init__(self, profiles, horizon, stride):
        self.horizon, self.stride = horizon, stride
        self.block_seconds = median(row[0] for profile in profiles for row in profile.values())
        self.encode = {t: median(p[t][1] for p in profiles) for t in profiles[0]}
        self.decode = {t: median(p[t][2] for p in profiles) for t in profiles[0]}

    def retention(self, left, right):
        replay = replay_with_tail(left, right, horizon=self.horizon, stride=self.stride)
        needs_checkpoint = right != self.horizon or right - left > self.stride
        decode = self.decode.get(left, 0.0) if needs_checkpoint else 0.0
        return replay * self.block_seconds / self.stride + decode

    def planning(self, left, right):
        return self.retention(left, right) + self.encode.get(right, 0.0)

    def predict(self, anchors, *, reuse_tail):
        if reuse_tail:
            return sum(self.planning(a, b) for a, b in pairwise((0, *anchors, self.horizon)))
        replay = sum(objective(a, b, self.stride)
                     for a, b in pairwise((0, *anchors, self.horizon)))
        return (replay * self.block_seconds / self.stride
                + sum(self.encode[t] + self.decode[t] for t in anchors))


def validate(threads):
    shape, steps, stride = (13, 12, 9), 45, 8
    shot = (0.51, 0.53)
    rng = np.random.default_rng(519146)
    m = 0.13 + 0.025 * rng.random(shape)
    direction = rng.standard_normal(shape)
    direction /= np.linalg.norm(direction)
    wave = WaveOperators(shape, steps, stride + 1, threads, np.float64)
    target = wave.target(m * 1.05, shot)
    wave.set_shot(m, shot)
    gradient, traces, exact_loss = wave.reference(target)
    norm = np.linalg.norm(gradient)
    budget = 2 * m.nbytes * 3
    anchors = (8, 24, 40)
    plan = revolve_schedule(steps, stride, 3, (1.0, 1.0))
    errors = {}
    for policy, schedule in (("forecast", anchors), ("hrevolve", plan)):
        wave.set_shot(m, shot)
        runner = CheckpointRun(wave, target, budget, stride, None)
        result = getattr(runner, policy)(schedule)
        assert result["completed"] and result["peak_checkpoint_bytes"] <= budget
        np.testing.assert_allclose(wave.traces.data, traces, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(result["objective"], exact_loss, rtol=1e-11, atol=1e-13)
        errors[policy] = relative_error(wave.gradient.data, gradient, norm)
        assert errors[policy] < 1e-11, errors
    for tail_anchors in (anchors, anchors[:-1], ()):
        wave.set_shot(m, shot)
        result = CheckpointRun(wave, target, budget, stride, None).forecast(
            tail_anchors, reuse_tail=True)
        name = f"tail_{len(tail_anchors)}"
        errors[name] = relative_error(wave.gradient.data, gradient, norm)
        assert result["peak_checkpoint_bytes"] <= budget and errors[name] < 1e-11, errors

    def loss(coef):
        residual = wave.target(coef, shot) - target
        return 0.5 * np.sum(residual**2)

    h = 1e-5
    computed = np.sum(direction * gradient)
    finite_difference = (loss(m + h * direction) - loss(m - h * direction)) / (2 * h)
    derivative_error = abs(computed - finite_difference) / abs(finite_difference)
    assert derivative_error < 5e-7, derivative_error
    return dict(direction_derivative_error=float(derivative_error), raw_replay_errors=errors)


def telemetry(wave, stride, atol, calibrate=False, *, profile=None):
    sizes = {}
    propagate, encode_times, decode_times = [], [], []
    start = perf_counter()
    wave.restore(0, None)
    for first in range(0, wave.steps, stride):
        end = min(first + stride, wave.steps)
        tick = perf_counter()
        wave.apply(wave.replay, first, end)
        if end < wave.steps:
            propagate.append(perf_counter() - tick)
            tick = perf_counter()
            code = encoded(wave.pair(end), atol)
            encode_times.append(perf_counter() - tick)
            sizes[end] = len(code)
            if calibrate:
                tick = perf_counter()
                zfpy.decompress_numpy(code)
                decode_times.append(perf_counter() - tick)
                if profile is not None:
                    profile[end] = (propagate[-1], encode_times[-1], decode_times[-1])
    elapsed = perf_counter() - start
    rates = None
    if calibrate:
        rates = (median(encode_times) / median(propagate),
                 median(decode_times) / median(propagate))
    return sizes, elapsed, rates


def measure_runtime_costs(wave, stride, atol, first_profile):
    profiles = [first_profile]
    additional_seconds = 0.0
    for _ in range(2):
        sample = {}
        _, elapsed, _ = telemetry(wave, stride, atol, calibrate=True, profile=sample)
        additional_seconds += elapsed
        profiles.append(sample)
    model = RuntimeCosts(profiles, wave.steps, stride)
    info = dict(additional_seconds=additional_seconds, profiles=profiles,
                block_seconds=model.block_seconds, encode=model.encode, decode=model.decode)
    return model, info


def baseline_plans(measured, budget, args, io_cost):
    if not args.all_slots:
        return plans(measured, budget, args.steps, args.stride, io_cost)
    options = {}
    for slots in range((args.steps - 1) // args.stride + 1):
        tick = perf_counter()
        plan = revolve_schedule(args.steps, args.stride, slots, io_cost)
        options[f"hslots{slots}"] = (slots, plan, perf_counter() - tick)
    return options


def benchmark(args, validation):
    true, initial = load_model(args.velocity, args.downsample, args.smooth_sigma)
    tick = perf_counter()
    wave = WaveOperators(initial.shape, args.steps, args.stride + 1, args.threads, np.float32)
    for operator in (wave.first, wave.replay, wave.reverse):
        _ = operator.cfunction
    wave.check_receiver_sampling(initial)
    build_seconds = perf_counter() - tick
    wave.set_shot(initial, CALIBRATION_SHOT)
    profile = {} if args.runtime_costs else None
    prior, calibration_seconds, io_cost = telemetry(
        wave, args.stride, args.atol, calibrate=True, profile=profile)
    model_cost = None
    if profile is not None:
        model_cost, calibration_info = measure_runtime_costs(wave, args.stride, args.atol, profile)
        io_cost = (median(model_cost.encode.values()) / model_cost.block_seconds,
                   median(model_cost.decode.values()) / model_cost.block_seconds)
        tail_work = partial(replay_with_tail, horizon=args.steps, stride=args.stride)
    rng = random.Random(args.seed)
    metadata = dict(
        data=args.velocity.name, sha256=hashlib.sha256(args.velocity.read_bytes()).hexdigest(),
        model_shape=list(initial.shape), dtype="float32", smooth_sigma=args.smooth_sigma,
        devito=devito.__version__, numpy=np.__version__, platform=platform.platform(),
        devito_compiler=str(devito.configuration["compiler"]),
        processor=platform.processor(), steps=args.steps, stride=args.stride,
        atol=args.atol, threads=args.threads, sparse_threads=1, seed=args.seed,
        all_slots=args.all_slots, receiver_sampling_validated=True,
        validation=validation, scratch_domain_bytes=wave.u.data.nbytes,
        scratch_with_halo_bytes=wave.u.data_with_halo.nbytes,
        build_and_load_seconds=build_seconds, calibration_seconds=calibration_seconds,
        calibration_sizes=prior, io_cost=io_cost,
    )
    if model_cost is not None:
        metadata["runtime_cost_calibration"] = calibration_info
    shots = TEST_SHOTS[:args.shots] if args.shot_index is None else (TEST_SHOTS[args.shot_index - 1],)
    for shot in shots:
        tick = perf_counter()
        target = wave.target(true, shot)
        buffered_traces = wave.target(initial, shot)
        buffered_norm = np.linalg.norm(buffered_traces)
        wave.set_shot(initial, shot)
        gradient, traces, loss = wave.reference(target)
        reference = gradient.astype(np.float64)
        norm = np.linalg.norm(reference)
        assert np.isfinite(norm) and norm > 0
        trace_error = relative_error(buffered_traces, traces, np.linalg.norm(traces))
        assert trace_error < 1e-6, trace_error
        reference_seconds = perf_counter() - tick
        measured, slot_calibration_seconds, _ = telemetry(wave, args.stride, args.atol)
        trials = []
        limits = ([(None, value) for value in args.byte_budgets] if args.byte_budgets else
                  [(fraction, max(1, int(fraction * sum(measured.values()))))
                   for fraction in args.budgets])
        for fraction, budget in limits:
            tick = perf_counter()
            anchors = select_anchors(prior, budget, args.steps, args.stride)
            planning_seconds = perf_counter() - tick
            options = baseline_plans(measured, budget, args, io_cost)
            options["forecast"] = (None, anchors, planning_seconds)
            if model_cost is not None:
                for method, cost in (("tail", tail_work), ("runtime", model_cost.planning)):
                    tick = perf_counter()
                    chosen = select_anchors(prior, budget, args.steps, args.stride, edge_cost=cost)
                    options[method] = (None, chosen, perf_counter() - tick)
            print(f"Devito shot {shot}, budget {budget}, {len(options)} policies",
                  file=sys.stderr, flush=True)
            for rep in range(args.repeats):
                for order, method in enumerate(rng.sample(list(options), len(options))):
                    slots, plan, planning_seconds = options[method]
                    run = CheckpointRun(wave, target, budget, args.stride, args.atol)
                    if slots is not None:
                        result = run.hrevolve(plan)
                    else:
                        use_tail = method != "forecast"
                        retention = {"tail": tail_work,
                                     "runtime": model_cost.retention}.get(method) if use_tail else None
                        result = run.forecast(plan, reuse_tail=use_tail, retention_cost=retention)
                        if model_cost is not None:
                            result["planned_anchors"] = plan
                            result["predicted_variable_seconds"] = model_cost.predict(
                                plan, reuse_tail=use_tail)
                    if result["completed"]:
                        assert result["peak_checkpoint_bytes"] <= budget
                        result["forward_trace_relative_error"] = relative_error(
                            wave.traces.data, buffered_traces, buffered_norm)
                        assert result["forward_trace_relative_error"] < 1e-6, result
                        result["relative_gradient_error"] = relative_error(
                            wave.gradient.data, reference, norm)
                        if method == "forecast":
                            assert result["relative_gradient_error"] <= GRADIENT_TARGET, result
                    trials.append(dict(rep=rep, order=order, policy=method, budget=budget,
                                       fraction=fraction, slot_count=slots,
                                       planning_seconds=planning_seconds, **result))
        print(json.dumps(dict(**metadata, shot=shot, measured_sizes=measured,
                              reference_gradient_norm=float(norm), reference_objective=loss,
                              buffered_trace_relative_error=trace_error,
                              reference_seconds=reference_seconds,
                              slot_calibration_seconds=slot_calibration_seconds, trials=trials)),
              flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("velocity", nargs="?", type=Path, help="omit to run numerical checks only")
    parser.add_argument("--downsample", type=int, default=1)
    parser.add_argument("--smooth-sigma", type=float, default=3)
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--atol", type=float, default=2e-5)
    budgets = parser.add_mutually_exclusive_group()
    budgets.add_argument("--budgets", type=float, nargs="+", default=(0.15, 0.30, 0.55))
    budgets.add_argument("--byte-budgets", type=int, nargs="+")
    shots = parser.add_mutually_exclusive_group()
    shots.add_argument("--shots", type=int, choices=(1, 2, 3), default=3)
    shots.add_argument("--shot-index", type=int, choices=(1, 2, 3))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=126580)
    parser.add_argument("--all-slots", action="store_true",
                        help="test every H-Revolve slot count through the last checkpoint")
    parser.add_argument("--runtime-costs", action="store_true",
                        help="compare replay-only, tail reuse and measured runtime costs")
    args = parser.parse_args()
    if args.steps <= args.stride or args.stride < 2:
        parser.error("require steps > stride >= 2")
    if min(args.repeats, args.threads, args.downsample) < 1 or args.atol <= 0:
        parser.error("repeats, threads, downsample and atol must be positive")
    if not all(0 < item <= 1 for item in args.budgets):
        parser.error("budget fractions must be in (0, 1]")
    if args.byte_budgets and min(args.byte_budgets) <= 0:
        parser.error("absolute byte budgets must be positive")
    devito.configuration["log-level"] = "ERROR"
    dll_directory = None
    if os.name == "nt":
        from devito_windows import configure_windows
        dll_directory = configure_windows()
    try:
        validation = validate(args.threads)
        print(json.dumps(validation), file=sys.stderr, flush=True)
        if args.velocity is not None:
            benchmark(args, validation)
    finally:
        if dll_directory is not None:
            dll_directory.close()


if __name__ == "__main__":
    main()
