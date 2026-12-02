"""Matched-budget 3D acoustic gradient and inversion tests using CPU ZFP."""

import argparse
import hashlib
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize

sys.path.append(str(Path(__file__).resolve().parents[1] / "vendor"))
from numba import njit, prange, set_num_threads

from marmousi_checkpoint_pilot import Acoustic, encoded, revolve_schedule, run, run_revolve, select_anchors, zfpy


@njit(inline="always")
def laplace(u, i, j, k):
    out = np.float32(-6.0) * u[i, j, k]
    if i:
        out += u[i - 1, j, k]
    if i + 1 < u.shape[0]:
        out += u[i + 1, j, k]
    if j:
        out += u[i, j - 1, k]
    if j + 1 < u.shape[1]:
        out += u[i, j + 1, k]
    if k:
        out += u[i, j, k - 1]
    if k + 1 < u.shape[2]:
        out += u[i, j, k + 1]
    return out


@njit(parallel=True)
def wave_step(previous, field, coefficient, damp, result):
    for i in prange(field.shape[0]):
        for j in range(field.shape[1]):
            for k in range(field.shape[2]):
                u = field[i, j, k]
                result[i, j, k] = damp[i, j, k] * (
                    np.float32(2.0) * u - previous[i, j, k]
                    + coefficient[i, j, k] * laplace(field, i, j, k)
                )


@njit(parallel=True)
def adjoint_step(field, weighted, weighted_coefficient, current, earlier, gradient):
    for i in prange(field.shape[0]):
        for j in range(field.shape[1]):
            for k in range(field.shape[2]):
                q = weighted[i, j, k]
                current[i, j, k] += np.float32(2.0) * q + laplace(weighted_coefficient, i, j, k)
                earlier[i, j, k] = -q
                gradient[i, j, k] += q * laplace(field, i, j, k)


def damping(shape):
    distances = [
        np.minimum(np.arange(n), np.arange(n)[::-1]).reshape(tuple(n if i == j else 1 for j in range(3)))
        for i, n in enumerate(shape)
    ]
    distance = np.minimum(np.minimum(distances[0], distances[1]), distances[2])
    return np.exp(-0.075 * (np.maximum(0, 8 - distance) / 8) ** 2).astype(np.float32)


class Acoustic3D(Acoustic):
    def __init__(self, model, damp, steps, shot):
        self.m, self.damp, self.steps = model, damp, steps
        nx, ny, nz = model.shape
        depth = max(3, int(nz * 0.25))
        self.source = (int(nx * shot[0]), int(ny * shot[1]), depth)
        rx, ry = np.meshgrid(np.arange(5, nx - 5, 5), np.arange(5, ny - 5, 5), indexing="ij")
        self.receivers = (rx.ravel(), ry.ravel(), depth)
        period = (np.arange(steps) - 20) / 7.0
        self.wavelet = ((1 - 2 * period**2) * np.exp(-period**2)).astype(model.dtype)

    def advance(self, state, t):
        previous, current = state
        following = np.empty_like(current)
        wave_step(previous, current, self.m, self.damp, following)
        following[self.source] += self.damp[self.source] * self.wavelet[t]
        return current, following

    def adjoint(self, residual):
        after, now = self.zero()
        after[self.receivers] = residual[-1]
        now[self.receivers] = residual[-2]
        gradient = np.zeros(self.m.shape, dtype=np.float64)
        expected = self.steps - 1

        def consume(t, field):
            nonlocal after, now, expected
            assert t == expected
            expected -= 1
            weighted = after * self.damp
            earlier = np.empty_like(now)
            adjoint_step(field, weighted, weighted * self.m, now, earlier, gradient)
            if t:
                earlier[self.receivers] += residual[t - 1]
            after, now = now, earlier

        return consume, gradient


CALIBRATION_SHOT = (0.45, 0.58)
TEST_SHOTS = ((0.24, 0.34), (0.60, 0.43), (0.72, 0.72))
GRADIENT_TARGET = 1e-5


def load_model(path, downsample, smooth_sigma=None):
    if path.suffix == ".npy":
        source = np.load(path, allow_pickle=False)
    else:
        source = np.fromfile(path, dtype="<f4").reshape(201, 201, 70)
    if source.ndim != 3:
        raise ValueError("Velocity input must be three-dimensional")
    velocity = np.ascontiguousarray(source[::downsample, ::downsample, ::downsample], dtype=np.float32)
    if min(velocity.shape) < 12 or not np.isfinite(velocity).all() or velocity.min() <= 0:
        raise ValueError("Invalid velocity model")
    scale = np.float32(0.50 / velocity.max())
    target = (velocity * scale) ** 2
    sigma = max(1.3, 6 / downsample) if smooth_sigma is None else smooth_sigma
    initial = (gaussian_filter(velocity, sigma=sigma) * scale) ** 2
    return target, initial


def telemetry(wave, stride, atol, calibrate=False):
    sizes = {}
    encoding, decoding = [], []

    def capture(t, pair):
        if t and t % stride == 0:
            tick = perf_counter()
            blob = encoded(pair, atol)
            sizes[t] = len(blob)
            if calibrate:
                encoding.append(perf_counter() - tick)
                tick = perf_counter()
                zfpy.decompress_numpy(blob)
                decoding.append(perf_counter() - tick)

    start = perf_counter()
    wave.forward(capture)
    elapsed = perf_counter() - start
    io_cost = None
    if calibrate:
        block = (elapsed - sum(encoding) - sum(decoding)) * stride / wave.steps
        assert block > 0
        io_cost = median(encoding) / block, median(decoding) / block
    return sizes, elapsed, io_cost


def warm_and_check():
    shape = (13, 12, 9)
    rng = np.random.default_rng(519146)
    m = 0.13 + 0.025 * rng.random(shape)
    p = rng.standard_normal(shape)
    p /= np.linalg.norm(p)
    damp = damping(shape).astype(np.float64)
    shot = (0.51, 0.53)
    wave = Acoustic3D(m, damp, 45, shot)
    target, _ = Acoustic3D(m * 1.05, damp, 45, shot).forward()

    def loss(coefficient):
        records, _ = Acoustic3D(coefficient, damp, 45, shot).forward()
        return 0.5 * np.sum((records - target) ** 2)

    gradient = wave.exact_gradient(target)
    actual = np.sum(gradient * p)
    step = 1e-5
    finite_difference = (loss(m + step * p) - loss(m - step * p)) / (2 * step)
    error = abs(actual - finite_difference) / abs(finite_difference)
    assert error < 5e-7, error
    m32, damp32 = m.astype(np.float32), damp.astype(np.float32)
    wave32 = Acoustic3D(m32, damp32, 45, shot)
    target32 = Acoustic3D(m32 * np.float32(1.05), damp32, 45, shot).forward()[0]
    wave32.exact_gradient(target32)
    return float(error)


def plans(sizes, budget, steps, stride, io_cost, quantiles=(1.0, 0.8, 0.65, 0.50)):
    output = {}
    seen = set()
    for q in quantiles:
        size = int(np.quantile(list(sizes.values()), q, method="higher"))
        slots = budget // size
        if slots not in seen:
            start = perf_counter()
            plan = revolve_schedule(steps, stride, slots, io_cost)
            output[f"h{int(100*q)}"] = (slots, plan, perf_counter() - start)
            seen.add(slots)
    return output


def benchmark(path, true, initial, damp, args):
    prior, calibration_time, calibrated_io = telemetry(
        Acoustic3D(initial, damp, args.steps, CALIBRATION_SHOT),
        args.stride, args.atol, args.calibrate_io,
    )
    io_cost = calibrated_io if calibrated_io else args.io_cost
    rng = random.Random(126580)
    for shot in TEST_SHOTS[:args.gradient_shots]:
        wave = Acoustic3D(initial, damp, args.steps, shot)
        target = Acoustic3D(true, damp, args.steps, shot).forward()[0]
        reference = wave.exact_gradient(target)
        if np.linalg.norm(reference) == 0:
            raise ValueError(f"Reference gradient for shot {shot} is zero")
        measured, _, _ = telemetry(wave, args.stride, args.atol)
        rows = []
        for fraction in args.budgets:
            budget = max(1, int(sum(measured.values()) * fraction))
            start = perf_counter()
            selected = select_anchors(prior, budget, args.steps, args.stride)
            elapsed = perf_counter() - start
            options = plans(measured, budget, args.steps, args.stride, io_cost)
            options["forecast"] = (None, selected, elapsed)
            print(f"3D shot {shot}, checkpoint budget {budget} bytes", file=sys.stderr, flush=True)
            for rep in range(args.repeats):
                for method in rng.sample(list(options), len(options)):
                    slots, plan, planning = options[method]
                    if method == "forecast":
                        info = run(wave, target, plan, budget, args.stride, args.atol, reference)
                    else:
                        info = run_revolve(wave, target, plan, budget, args.stride, args.atol, reference)
                    if "peak_checkpoint_bytes" in info:
                        assert info["peak_checkpoint_bytes"] <= budget
                    rows.append(dict(rep=rep, fraction=fraction, policy=method, slot_count=slots,
                                     budget=budget, planning_seconds=planning, **info))
        emit(path, initial, args, dict(shot=shot, calibration_seconds=calibration_time,
                                      io_cost=io_cost, calibration_sizes=prior,
                                      measured_sizes=measured, trials=rows))


def emit(path, model, args, payload):
    print(json.dumps(dict(data=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          shape=list(model.shape), steps=args.steps, stride=args.stride,
                          atol=args.atol, threads=args.threads, smooth_sigma=args.smooth_sigma,
                          **payload)), flush=True)


def inversion_order(order, repeats):
    if repeats == 1:
        return [(0, policy) for policy in order]
    pair = tuple(policy for policy in order if policy != "full")
    return [
        (repeat, policy)
        for repeat in range(repeats)
        for policy in (pair if repeat % 2 == 0 else pair[::-1])
    ] + [(0, "full")]


def inversion(path, true, initial, damp, args):
    # A coarse multiplicative model keeps all trial wave speeds in the stable range.
    controls = tuple(min(n, k) for n, k in zip(initial.shape, (10, 10, 6)))
    axes = [np.arange(n) * c // n for n, c in zip(initial.shape, controls)]
    cells = np.ravel_multi_index(np.ix_(*axes), controls).ravel()
    ncontrols = int(np.prod(controls))
    zeros = np.zeros(ncontrols, dtype=np.float64)
    theta_scale = 0.14

    def make_model(theta):
        factor = np.exp(theta_scale * theta[cells]).reshape(initial.shape)
        return (initial * factor).astype(np.float32)

    truth_controls = None
    if args.recovery_test:
        i, j, k = np.indices(controls, dtype=np.float64)
        positive = np.exp(-0.5 * (((i - 3.2) / 1.3) ** 2 + ((j - 4.2) / 1.2) ** 2 + ((k - 1.4) / 0.6) ** 2))
        negative = np.exp(-0.5 * (((i - 6.0) / 1.1) ** 2 + ((j - 5.2) / 1.1) ** 2 + ((k - 1.8) / 0.7) ** 2))
        truth_controls = (1.04 * positive - 0.79 * negative).ravel()
        true = make_model(truth_controls)
    targets = [
        Acoustic3D(true, damp, args.steps, shot).forward()[0]
        for shot in TEST_SHOTS[:args.shots]
    ]
    calibration = Acoustic3D(initial, damp, args.steps, CALIBRATION_SHOT)
    start = perf_counter()
    sizes, telemetry_time, calibrated_io = telemetry(calibration, args.stride, args.atol,
                                                     args.calibrate_io)
    io_cost = calibrated_io if calibrated_io else args.io_cost
    budget = int(sum(sizes.values()) * args.inversion_budget)
    selected = select_anchors(sizes, budget, args.steps, args.stride)
    calibration_signal = Acoustic3D(true, damp, args.steps, CALIBRATION_SHOT).forward()[0]
    reference = calibration.exact_gradient(calibration_signal)
    choices = plans(sizes, budget, args.steps, args.stride, io_cost)
    viable = []
    calibration_profiles = []
    for name, (slots, plan, planning) in choices.items():
        info = run_revolve(calibration, calibration_signal, plan, budget, args.stride, args.atol, reference)
        calibration_profiles.append(dict(policy=name, slots=slots, **info))
        if info.get("relative_gradient_error", float("inf")) <= GRADIENT_TARGET:
            viable.append((info["seconds"] + planning, name, slots))
    if not viable:
        raise ValueError("No H-Revolve plan met calibration accuracy and capacity")
    picked = min(viable)
    calibration_total = perf_counter() - start

    def exact_loss(theta):
        model = make_model(theta)
        out = 0.0
        for shot, observed in zip(TEST_SHOTS, targets):
            record = Acoustic3D(model, damp, args.steps, shot).forward()[0]
            out += 0.5 * np.sum((record - observed).astype(np.float64) ** 2)
        return float(out)

    norm = exact_loss(zeros)
    assert norm > 0
    cached_plans = {slots: plan for slots, plan, _ in choices.values()}
    for rep, policy in inversion_order(args.inversion_order, args.inversion_repeats):
        info_rows, accepted = [], []
        slots = picked[2]
        previous_result = None
        run_start = perf_counter()

        def evaluate(theta):
            nonlocal slots, previous_result
            model = make_model(theta)
            values = np.zeros(ncontrols, dtype=np.float64)
            loss = 0.0
            measurements = []
            call_start = perf_counter()
            for shot, observed in zip(TEST_SHOTS, targets):
                wave = Acoustic3D(model, damp, args.steps, shot)
                field = np.empty(initial.shape, dtype=np.float64)
                if policy == "full":
                    signal, trajectory = wave.forward(keep=True)
                    residual = signal - observed
                    consume, field = wave.adjoint(residual)
                    for t in reversed(range(args.steps)):
                        consume(t, trajectory[t])
                    del trajectory
                    measures = {"objective": 0.5 * float(np.sum(residual.astype(np.float64)**2))}
                elif policy == "forecast":
                    measures = run(wave, observed, selected, budget, args.stride, args.atol, None,
                                   gradient_out=field)
                else:
                    retries = 0
                    while True:
                        if slots not in cached_plans:
                            cached_plans[slots] = revolve_schedule(args.steps, args.stride, slots, io_cost)
                        plan = cached_plans[slots]
                        measures = run_revolve(wave, observed, plan, budget, args.stride, args.atol,
                                               None, gradient_out=field)
                        if measures["completed"]:
                            break
                        assert slots > 0
                        slots -= 1
                        retries += 1
                    measures["num_retries"] = retries
                    measures["slots"] = slots
                if "peak_checkpoint_bytes" in measures:
                    assert measures["peak_checkpoint_bytes"] <= budget
                loss += measures["objective"]
                values += np.bincount(cells, weights=(theta_scale * model * field).ravel(),
                                      minlength=ncontrols)
                measurements.append(measures)
            previous_result = (theta.copy(), loss / norm, values / norm)
            info_rows.append(dict(loss=loss / norm, seconds=perf_counter() - call_start,
                                  projected_gradient_norm=float(np.linalg.norm(values / norm)),
                                  per_shot=measurements))
            return loss / norm, values / norm

        def callback(theta):
            last, value, _ = previous_result
            assert np.array_equal(last, theta)
            accepted.append(value)
            print(f"3D inversion block {rep + 1}, {policy}, iteration {len(accepted)}, loss {value:.6f}",
                  file=sys.stderr, flush=True)

        result = minimize(evaluate, zeros.copy(), jac=True, method="L-BFGS-B",
                          bounds=[(-1.25, 1.25)] * ncontrols, callback=callback,
                          options=dict(maxiter=args.iterations, ftol=1e-12, gtol=1e-8, maxls=16, maxcor=5))
        solve_time = perf_counter() - run_start
        actual_loss = exact_loss(result.x) / norm
        assert abs(actual_loss - result.fun) < 1e-10
        final_model = make_model(result.x)
        model_error = np.linalg.norm(final_model - true) / np.linalg.norm(true)
        relative_anomaly_error = np.linalg.norm(final_model - true) / np.linalg.norm(initial - true)
        projected_error = None
        if np.array_equal(previous_result[0], result.x):
            exact_projected = np.zeros(ncontrols, dtype=np.float64)
            for shot, observed in zip(TEST_SHOTS, targets):
                field = Acoustic3D(final_model, damp, args.steps, shot).exact_gradient(observed)
                exact_projected += np.bincount(
                    cells, weights=(theta_scale * final_model * field).ravel(), minlength=ncontrols
                )
            exact_projected /= norm
            if np.linalg.norm(exact_projected):
                projected_error = float(
                    np.linalg.norm(previous_result[2] - exact_projected) / np.linalg.norm(exact_projected)
                )
        emit(path, initial, args, dict(
            policy=policy, rep=rep, shots=TEST_SHOTS[:args.shots], budget=budget, controls=controls,
            initial_loss=norm, final_normalized_loss=actual_loss, model_error=float(model_error),
            initial_model_error=float(np.linalg.norm(initial - true) / np.linalg.norm(true)),
            seconds=solve_time, optimizer_evaluations=int(result.nfev), iterations=int(result.nit),
            optimizer_message=str(result.message), accepted=accepted, evaluations=info_rows,
            final_coefficients=result.x.tolist(), final_projected_gradient_error=projected_error,
            target_kind="prescribed_control_perturbation" if args.recovery_test else "public_volume",
            relative_anomaly_error=float(relative_anomaly_error),
            relative_control_error=(float(np.linalg.norm(result.x - truth_controls) / np.linalg.norm(truth_controls))
                                    if truth_controls is not None else None),
            calibrated_hrevolve=picked[1], calibration_profiles=calibration_profiles,
            telemetry_seconds=telemetry_time, calibration_seconds=calibration_total, io_cost=io_cost,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("velocity", type=Path)
    parser.add_argument("--mode", choices=("gradient", "inversion"), default="gradient")
    parser.add_argument("--steps", type=int, default=256)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--downsample", type=int, default=2)
    parser.add_argument("--smooth-sigma", type=float)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--atol", type=float, default=2e-5)
    parser.add_argument("--io-cost", type=float, default=0.5)
    parser.add_argument("--calibrate-io", action="store_true")
    parser.add_argument("--budgets", type=float, nargs="+", default=(0.15, 0.30, 0.55))
    parser.add_argument("--inversion-budget", type=float, default=0.30)
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--shots", type=int, choices=(1, 2, 3), default=2)
    parser.add_argument("--gradient-shots", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--recovery-test", action="store_true")
    parser.add_argument("--inversion-order", nargs=3, choices=("forecast", "hrevolve", "full"),
                        default=("forecast", "hrevolve", "full"))
    parser.add_argument("--inversion-repeats", type=int, default=1)
    args = parser.parse_args()
    if args.stride < 1 or args.steps <= args.stride or not 1 <= args.downsample <= 4 or args.atol <= 0:
        parser.error("Use at least two time blocks, positive tolerance, and a downsample between 1 and 4")
    if len(set(args.inversion_order)) != 3:
        parser.error("Each inversion policy must appear once")
    if args.inversion_repeats < 1 or (args.smooth_sigma is not None and args.smooth_sigma <= 0):
        parser.error("Use positive inversion repetitions and smoothing")
    set_num_threads(args.threads)
    verified_error = warm_and_check()
    print(f"3D exact adjoint directional check {verified_error:.3g}", file=sys.stderr, flush=True)
    true, initial = load_model(args.velocity, args.downsample, args.smooth_sigma)
    action = benchmark if args.mode == "gradient" else inversion
    action(args.velocity, true, initial, damping(initial.shape), args)
