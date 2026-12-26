"""Accuracy-matched baselines for smooth-tensor experiments.

Compare T3 with TT-family and Tucker-family methods across tensor orders,
mode sizes, and target ranks.
"""

from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
import time
import warnings

# Set a reproducible single-thread default before NumPy/SciPy load BLAS.
DEFAULT_BLAS_THREADS = os.environ.get("T3_BLAS_THREADS", "1")
for _thread_env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_thread_env, DEFAULT_BLAS_THREADS)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dense_t3svd_fixed import dense_t3svd_deterministic, dense_t3svd_randomized
from randomized_tensor_decompositions import (
    mode_product,
    pstt,
    randomized_tt_svd,
    tt_reconstruct,
    tt_svd,
    tucker_hosvd,
    tucker_reconstruct,
)
from reconstruct_t3 import reconstruct_t3


FLOP_CONVENTION = (
    "estimate: matmul 2mnk; thin SVD 4mn*min(m,n); QR 2mn^2-2n^3/3; "
    "includes decomposition and representation reconstruction; randomized "
    "method FLOPs assume no deterministic fallback"
)


def _svd_flops(m, n):
    return float(4 * m * n * min(m, n))


def _qr_flops(m, n):
    k = min(m, n)
    return float(max(0.0, 2 * m * k * k - (2.0 / 3.0) * k**3))


def _mode_product_flops(shape, mode, out_rank):
    return float(2 * int(np.prod(shape)) * int(out_rank))


def make_order_N_tensor(label, order, mode_size=5, dtype=np.float64):
    """General-order extension of the paper's smooth tensor A/B formulas."""
    axes = [np.arange(1, mode_size + 1, dtype=dtype) for _ in range(order)]
    coords = np.meshgrid(*axes, indexing="ij", sparse=True)
    if label.upper() == "A":
        radius_sq = None
        for coord in coords:
            x = (coord - 1) / dtype(mode_size - 1)
            term = x * x
            radius_sq = term if radius_sq is None else radius_sq + term
        tensor = np.sin(np.sqrt(radius_sq))
    elif label.upper() == "B":
        tensor = dtype(mode_size - 1) / (dtype(mode_size) + sum(coords))
    else:
        raise ValueError("tensor label must be A or B")
    return np.asarray(tensor, dtype=dtype)


def deterministic_sthosvd(tensor, ranks):
    """Sequentially truncated HOSVD, deterministic SVD at each reduced step."""
    core = np.asarray(tensor).copy()
    factors = [None] * core.ndim
    for mode, rank in enumerate(ranks):
        unfolding = np.moveaxis(core, mode, 0).reshape(core.shape[mode], -1)
        u, _, _ = np.linalg.svd(unfolding, full_matrices=False)
        factor = u[:, :min(int(rank), u.shape[1])]
        factors[mode] = factor
        core = mode_product(core, factor.T, mode)
    return factors, core


def estimate_flops(method, shape, rank, p=5, q=0):
    """Consistent leading-order estimate for factorization and reconstruction."""
    dims = tuple(int(x) for x in shape)
    tensor_order = len(dims)
    r = min(int(rank), min(dims))
    total = 0.0

    if method in {"HOSVD", "ST-HOSVD"}:
        current = list(dims)
        for mode in range(tensor_order):
            m = current[mode]
            n = int(np.prod(current) // m)
            total += _svd_flops(m, n)
            total += _mode_product_flops(current, mode, r)
            current[mode] = r
        # Expand the compressed core back to the original tensor.
        core_shape = [r] * tensor_order
        for mode in range(tensor_order):
            total += _mode_product_flops(core_shape, mode, dims[mode])
            core_shape[mode] = dims[mode]
        return total

    if method in {"TT-SVD", "randTT-SVD", "PSTT"}:
        left_rank = 1
        for mode in range(tensor_order - 1):
            m = left_rank * dims[mode]
            n = int(np.prod(dims[mode + 1:]))
            target = min(r, m, n)
            if method == "TT-SVD":
                total += _svd_flops(m, n)
            elif method == "randTT-SVD":
                ell = min(target + p, min(m, n))
                # Sketch, power iteration, QR and compressed SVD.
                total += 2 * m * n * ell
                total += q * (4 * m * n * ell)
                total += (q + 1) * _qr_flops(m, ell)
                total += _svd_flops(ell, n)
            else:  # PSTT builds a randomized basis for every prefix unfolding.
                pm = int(np.prod(dims[:mode + 1]))
                pn = int(np.prod(dims[mode + 1:]))
                ell = min(target + p, min(pm, pn))
                total += 2 * pm * pn * ell
                total += q * (4 * pm * pn * ell)
                total += (q + 1) * _qr_flops(pm, ell)
            left_rank = target
        # Reconstruction: each contraction creates an output prefix tensor.
        left_rank = 1
        prefix_size = 1
        for mode in range(tensor_order):
            right_rank = 1 if mode == tensor_order - 1 else min(r, int(np.prod(dims[:mode + 1])))
            total += 2 * prefix_size * dims[mode] * left_rank * right_rank
            prefix_size *= dims[mode]
            left_rank = right_rank
        return total

    if method in {"detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1"}:
        current = list(dims)
        tucker_dims = [r] * tensor_order
        # T3 Tucker stage, with progressively reduced residual dimensions.
        for mode in range(tensor_order):
            m = current[mode]
            n = int(np.prod(current) // m)
            if method == "detT3-SVD":
                total += _svd_flops(m, n)
            else:
                pp, qq = (5, 0) if method.endswith("5-0") else (10, 1)
                ell = min(r + pp, min(m, n))
                total += 2 * m * n * ell + qq * (4 * m * n * ell)
                total += (qq + 1) * _qr_flops(m, ell) + _svd_flops(ell, n)
            current[mode] = r
        # TT stage on the Tucker core.
        left_rank = 1
        for mode in range(tensor_order - 1):
            m = left_rank * r
            n = r ** (tensor_order - mode - 1)
            if method == "detT3-SVD":
                total += _svd_flops(m, n)
            else:
                pp, qq = (5, 0) if method.endswith("5-0") else (10, 1)
                ell = min(r + pp, min(m, n))
                total += 2 * m * n * ell + qq * (4 * m * n * ell)
                total += (qq + 1) * _qr_flops(m, ell) + _svd_flops(ell, n)
            left_rank = min(r, m, n)
        # Include final expansion by Tucker factors using the growing output shape.
        core_shape = [r] * tensor_order
        for mode in range(tensor_order):
            total += 2 * int(np.prod(core_shape)) * dims[mode]
            core_shape[mode] = dims[mode]
        return total

    raise ValueError(f"No FLOP model for {method}")


def decompose_reconstruct(tensor, method, rank, seed, p_randtt, q_randtt,
                          p_pstt, q_pstt):
    """Return the reconstruction, diagnostics, and separated stage timings."""
    tensor_order = tensor.ndim
    tucker_ranks = (rank,) * tensor_order
    tt_ranks = (rank,) * (tensor_order - 1)
    if method == "detT3-SVD":
        start = time.perf_counter()
        u, g = dense_t3svd_deterministic(tensor, tucker_ranks, tt_ranks, verbose=False)
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = reconstruct_t3(u, g, verbose=False)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    elif method.startswith("T3-rSVD"):
        p, q = (5, 0) if method.endswith("5-0") else (10, 1)
        start = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            u, g, diagnostics = dense_t3svd_randomized(
                tensor, tucker_ranks, tt_ranks, p=p, q=q, reorthogonalize=True,
                on_fallback="ignore", fallback_rank_ratio="auto",
                small_matrix_size=128, return_diagnostics=True, verbose=False,
            )
        decomposition_time = time.perf_counter() - start
        steps = diagnostics.get("randomized_fallbacks", [])
        fallback_count = sum(bool(step.get("fallback")) for step in steps)
        randomized_count = len(steps) - fallback_count
        start = time.perf_counter()
        approximation = reconstruct_t3(u, g, verbose=False)
        reconstruction_time = time.perf_counter() - start
    elif method == "TT-SVD":
        start = time.perf_counter()
        cores = tt_svd(tensor, tt_ranks)
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = tt_reconstruct(cores)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    elif method == "randTT-SVD":
        start = time.perf_counter()
        cores = randomized_tt_svd(
            tensor, tt_ranks, p=p_randtt, q=q_randtt, seed=seed,
            fallback_rank_ratio=None, small_matrix_size=0,
        )
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = tt_reconstruct(cores)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    elif method == "PSTT":
        start = time.perf_counter()
        cores = pstt(tensor, tt_ranks, p=p_pstt, q=q_pstt, seed=seed)
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = tt_reconstruct(cores)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    elif method == "HOSVD":
        start = time.perf_counter()
        factors, core = tucker_hosvd(tensor, tucker_ranks)
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = tucker_reconstruct(core, factors)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    elif method == "ST-HOSVD":
        start = time.perf_counter()
        factors, core = deterministic_sthosvd(tensor, tucker_ranks)
        decomposition_time = time.perf_counter() - start
        start = time.perf_counter()
        approximation = tucker_reconstruct(core, factors)
        reconstruction_time = time.perf_counter() - start
        randomized_count = fallback_count = 0
    else:
        raise ValueError(f"Unknown method: {method}")
    return (approximation, randomized_count, fallback_count,
            decomposition_time, reconstruction_time)


def pareto_mask(times, errors):
    mask = np.ones(len(times), dtype=bool)
    for i, (ti, ei) in enumerate(zip(times, errors)):
        for j, (tj, ej) in enumerate(zip(times, errors)):
            if j != i and tj <= ti and ej <= ei and (tj < ti or ej < ei):
                mask[i] = False
                break
    return mask


def _save_pareto(rows, output_dir, tensor_name, family, methods):
    colors = {"detT3-SVD": "#0072B2", "T3-rSVD-5-0": "#D55E00",
              "T3-rSVD-10-1": "#009E73", "TT-SVD": "#CC79A7",
              "randTT-SVD": "#E69F00", "PSTT": "#56B4E9",
              "HOSVD": "#9467BD", "ST-HOSVD": "#333333"}
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for method in methods:
        subset = sorted((r for r in rows if r["method"] == method), key=lambda r: r["rank"])
        if not subset:
            continue
        times = np.asarray([r["wall_time_median_s"] for r in subset])
        errors = np.asarray([r["relative_frobenius_error_mean"] for r in subset])
        # Do not join different ranks: randomized errors can be non-monotone,
        # and a connecting line can imply an unmeasured continuous trajectory.
        ax.scatter(times, errors, color=colors[method], label=method,
                   alpha=0.78, s=48)
        mask = pareto_mask(times, errors)
        frontier = sorted(zip(times[mask], errors[mask]), key=lambda pair: pair[0])
        if frontier:
            ax.plot([point[0] for point in frontier],
                    [point[1] for point in frontier],
                    color=colors[method], linewidth=2.2, alpha=0.95)
        for r, (t, e) in zip(subset, zip(times, errors)):
            ax.annotate(f"{r['rank']}", (t, e), xytext=(4, 4),
                        textcoords="offset points", fontsize=7, alpha=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("End-to-end wall-clock time (s, median)")
    ax.set_ylabel("Relative Frobenius reconstruction error")
    ax.set_title(f"{family} baseline: time-to-accuracy Pareto ({tensor_name})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, f"{tensor_name.lower()}_{family.lower()}_time_accuracy_pareto.png")
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_flop_accuracy(rows, output_dir, tensor_name, family, methods):
    """Plot estimated arithmetic work against error, separate from wall time."""
    colors = {"detT3-SVD": "#0072B2", "T3-rSVD-5-0": "#D55E00",
              "T3-rSVD-10-1": "#009E73", "TT-SVD": "#CC79A7",
              "randTT-SVD": "#E69F00", "PSTT": "#56B4E9",
              "HOSVD": "#9467BD", "ST-HOSVD": "#333333"}
    fig, ax = plt.subplots(figsize=(8.2, 6.2))
    for method in methods:
        subset = sorted((r for r in rows if r["method"] == method), key=lambda r: r["rank"])
        if not subset:
            continue
        flops = np.asarray([r["estimated_flops"] for r in subset], dtype=float)
        errors = np.asarray([r["relative_frobenius_error_mean"] for r in subset], dtype=float)
        ax.scatter(flops, errors, color=colors[method], label=method, alpha=0.8, s=48)
        for r, x, y in zip(subset, flops, errors):
            ax.annotate(f"{r['rank']}", (x, y), xytext=(4, 4),
                        textcoords="offset points", fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Estimated FLOPs (algorithm-level model)")
    ax.set_ylabel("Relative Frobenius reconstruction error")
    ax.set_title(f"{family} baseline: estimated work vs accuracy ({tensor_name})")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir, f"{tensor_name.lower()}_{family.lower()}_flops_accuracy.png")
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_order_scaling(rows, output_dir, tensor_name, family, methods, metric):
    """Plot one accuracy-matched statistic against tensor order."""
    colors = {"detT3-SVD": "#0072B2", "T3-rSVD-5-0": "#D55E00",
              "T3-rSVD-10-1": "#009E73", "TT-SVD": "#CC79A7",
              "randTT-SVD": "#E69F00", "PSTT": "#56B4E9",
              "HOSVD": "#9467BD", "ST-HOSVD": "#333333"}
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for method in methods:
        series = sorted((r for r in rows if r["method"] == method),
                        key=lambda r: r["order"])
        if not series:
            continue
        values = np.asarray([r[metric] for r in series], dtype=float)
        if metric == "wall_time_median_s":
            lower = np.asarray([r.get("wall_time_median_s", 0.0) - r.get("wall_time_q1_s", 0.0)
                                for r in series])
            upper = np.asarray([r.get("wall_time_q3_s", 0.0) - r.get("wall_time_median_s", 0.0)
                                for r in series])
            errors = np.vstack((lower, upper))
            ylabel = "End-to-end wall-clock time (s, median)"
            filename_metric = "time"
        elif metric == "relative_frobenius_error_mean":
            errors = np.asarray([r.get("relative_frobenius_error_std", 0.0) for r in series])
            ylabel = "Relative Frobenius reconstruction error"
            filename_metric = "error"
        else:
            errors = None
            ylabel = "Estimated FLOPs"
            filename_metric = "flops"
        ax.errorbar([r["order"] for r in series], values, yerr=errors,
                    fmt="o-", capsize=3, linewidth=1.6, markersize=5,
                    color=colors[method], label=method)
    mode_size = series[0]["mode_size"] if series else 5
    ax.set_xlabel(f"Tensor order N (fixed mode size I_i={mode_size})")
    ax.set_ylabel(ylabel)
    if metric == "relative_frobenius_error_mean":
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(f"{family} baselines: {filename_metric} versus order ({tensor_name})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir,
                        f"{tensor_name.lower()}_{family.lower()}_{filename_metric}_vs_order.png")
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def _save_mode_scaling(rows, output_dir, tensor_name, family, methods, metric):
    """Plot fixed-order results as the physical mode size grows."""
    colors = {"detT3-SVD": "#0072B2", "T3-rSVD-5-0": "#D55E00",
              "T3-rSVD-10-1": "#009E73", "TT-SVD": "#CC79A7",
              "randTT-SVD": "#E69F00", "PSTT": "#56B4E9",
              "HOSVD": "#9467BD", "ST-HOSVD": "#333333"}
    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    for method in methods:
        series = sorted((r for r in rows if r["method"] == method),
                        key=lambda r: r["mode_size"])
        if not series:
            continue
        values = np.asarray([r[metric] for r in series], dtype=float)
        if metric == "wall_time_median_s":
            lower = np.asarray([r.get("wall_time_median_s", 0.0) - r.get("wall_time_q1_s", 0.0)
                                for r in series])
            upper = np.asarray([r.get("wall_time_q3_s", 0.0) - r.get("wall_time_median_s", 0.0)
                                for r in series])
            errors = np.vstack((lower, upper))
            ylabel, suffix = "End-to-end wall-clock time (s, median)", "time"
        else:
            errors = np.asarray([r.get("relative_frobenius_error_std", 0.0) for r in series])
            ylabel, suffix = "Relative Frobenius reconstruction error", "error"
        ax.errorbar([r["mode_size"] for r in series], values, yerr=errors,
                    fmt="o-", capsize=3, linewidth=1.6, markersize=5,
                    color=colors[method], label=method)
    fixed_order = sorted({int(row["order"]) for row in rows})
    order_label = str(fixed_order[0]) if len(fixed_order) == 1 else "varied"
    ax.set_xlabel(f"Mode size I_i (fixed tensor order N={order_label})")
    ax.set_ylabel(ylabel)
    if metric != "wall_time_median_s":
        ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(f"{family} baselines: {suffix} versus mode size ({tensor_name})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(output_dir,
                        f"{tensor_name.lower()}_{family.lower()}_{suffix}_vs_mode_size.png")
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    return path


def _write_accuracy_thresholds(rows, output_path, targets):
    methods = sorted({r["method"] for r in rows})
    with open(output_path, "w", newline="", encoding="utf-8-sig") as stream:
        fields = ["target_relative_error", "method", "reached", "rank",
                  "wall_time_median_s", "wall_time_std_s", "estimated_flops",
                  "achieved_error", "achieved_error_std"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for target in targets:
            for method in methods:
                eligible = [r for r in rows if r["method"] == method and
                            r["relative_frobenius_error_mean"] <= target]
                if eligible:
                    best = min(eligible, key=lambda r: r["wall_time_median_s"])
                    writer.writerow({"target_relative_error": target, "method": method,
                                     "reached": True, "rank": best["rank"],
                                     "wall_time_median_s": best["wall_time_median_s"],
                                     "wall_time_std_s": best["wall_time_std_s"],
                                     "estimated_flops": best["estimated_flops"],
                                     "achieved_error": best["relative_frobenius_error_mean"],
                                     "achieved_error_std": best["relative_frobenius_error_std"]})
                else:
                    writer.writerow({"target_relative_error": target, "method": method,
                                     "reached": False, "rank": "", "wall_time_median_s": "",
                                     "wall_time_std_s": "", "estimated_flops": "",
                                     "achieved_error": "", "achieved_error_std": ""})


def run_experiment(tensor_name="A", max_rank=None, min_rank=1,
                   repeats=5, warmup=True, seed=2026, output_dir=None,
                   p_randtt=5, q_randtt=1, p_pstt=10, q_pstt=0,
                   target_errors=(1e-2, 5e-3, 1e-3),
                   orders=(4, 5, 6, 7, 8), mode_size=8,
                   fixed_rank=3, rank_match_accuracy=True,
                   max_input_gib=0.20):
    tensor_name = tensor_name.upper()
    # Original generator names the two smooth tensors C,D; present as A,B here.
    if tensor_name not in {"A", "B"}:
        raise ValueError("tensor_name must be A or B")
    if repeats < 1:
        raise ValueError("repeats must be positive")
    mode_size = int(mode_size)
    orders = tuple(sorted(set(int(d) for d in orders)))
    if mode_size < 2 or not orders or min(orders) < 2:
        raise ValueError("mode_size and all orders must be >=2")
    max_rank = min(mode_size, 3) if max_rank is None else min(int(max_rank), mode_size)
    fixed_rank = min(int(fixed_rank), mode_size)
    if min_rank < 1 or min_rank > max_rank:
        raise ValueError("rank range must satisfy 1 <= min_rank <= max_rank")

    output_dir = output_dir or f"order_scaling_{tensor_name.lower()}_I{mode_size}"
    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    print(f"Tensor {tensor_name}; fixed mode sizes I_i={mode_size}; tensor orders N={orders}")
    print(f"Rank sweep: {min_rank}..{max_rank}; fixed-rank comparison={fixed_rank}; repeats={repeats}")
    print("FLOPs are analytical estimates, not hardware-counter measurements.")

    all_methods = ["detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1",
                   "TT-SVD", "randTT-SVD", "PSTT", "HOSVD", "ST-HOSVD"]
    rows = []
    raw_rows = []
    replicate_rows = []
    threshold_rows = []
    for order in orders:
        input_gib_estimate = 8.0 * mode_size ** order / 1024**3
        if input_gib_estimate > max_input_gib:
            raise ValueError(
                f"Dense tensor I_i={mode_size}, N={order} needs about "
                f"{input_gib_estimate:.3f} GiB for the input alone, above the "
                f"{max_input_gib:.2f} GiB experiment limit. Reduce I_i or N."
            )
        tensor = make_order_N_tensor(tensor_name, order, mode_size)
        input_gib = tensor.nbytes / 1024**3
        print(f"\nTensor order N={order}, shape={(mode_size,) * order}, input={input_gib:.3f} GiB")
        order_rows = []
        for rank in range(min_rank, max_rank + 1):
            print(f"  Candidate rank {rank}")
            method_order = list(all_methods)
            np.random.default_rng(seed + 10000 * order + rank).shuffle(method_order)
            for method in method_order:
                # One untimed warm-up per method/rank, using the same algorithm path.
                if warmup:
                    try:
                        warm, _, _, _, _ = decompose_reconstruct(
                            tensor, method, rank, seed - 1,
                            p_randtt, q_randtt, p_pstt, q_pstt,
                        )
                        del warm
                        gc.collect()
                    except Exception as exc:
                        print(f"Warm-up skipped for {method}: {exc}")

                times, decomposition_times, reconstruction_times, error_times = [], [], [], []
                errors = []
                randomized_step_counts, fallback_step_counts = [], []
                for rep in range(repeats):
                    start = time.perf_counter()
                    try:
                        (approx, randomized_steps, fallback_steps,
                         decomposition_time, reconstruction_time) = decompose_reconstruct(
                            tensor, method, rank, seed + 100000 * order + 1000 * rank + rep,
                            p_randtt, q_randtt, p_pstt, q_pstt,
                        )
                        wall = time.perf_counter() - start
                        error_start = time.perf_counter()
                        err = float(np.linalg.norm((tensor - approx).ravel()) /
                                    max(np.linalg.norm(tensor.ravel()), 1e-300))
                        error_time = time.perf_counter() - error_start
                        times.append(wall)
                        decomposition_times.append(decomposition_time)
                        reconstruction_times.append(reconstruction_time)
                        error_times.append(error_time)
                        errors.append(err)
                        randomized_step_counts.append(randomized_steps)
                        fallback_step_counts.append(fallback_steps)
                        replicate_rows.append({
                            "tensor": tensor_name, "mode_size": mode_size,
                            "order": order, "rank": rank, "method": method,
                            "repeat": rep + 1,
                            "seed": seed + 100000 * order + 1000 * rank + rep,
                            "wall_time_s": wall,
                            "decomposition_time_s": decomposition_time,
                            "reconstruction_time_s": reconstruction_time,
                            "error_evaluation_time_s": error_time,
                            "relative_frobenius_error": err,
                            "randomized_steps": randomized_steps,
                            "fallback_steps": fallback_steps,
                        })
                        del approx
                        gc.collect()
                    except Exception as exc:
                        print(f"ERROR {method}, N={order}, rank={rank}, repeat={rep + 1}: {exc}")
                        break
                if not times:
                    continue

                row = {
                "tensor": tensor_name, "mode_size": mode_size,
                "order": order, "rank": rank, "method": method,
                "p": (5 if method == "T3-rSVD-5-0" else 10 if method == "T3-rSVD-10-1"
                      else p_randtt if method == "randTT-SVD" else p_pstt if method == "PSTT" else ""),
                "q": (0 if method == "T3-rSVD-5-0" else 1 if method == "T3-rSVD-10-1"
                      else q_randtt if method == "randTT-SVD" else q_pstt if method == "PSTT" else ""),
                "wall_time_median_s": float(np.median(times)),
                "wall_time_mean_s": float(np.mean(times)),
                "wall_time_std_s": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
                "wall_time_q1_s": float(np.percentile(times, 25)),
                "wall_time_q3_s": float(np.percentile(times, 75)),
                "wall_time_cv": (float(np.std(times, ddof=1) / np.mean(times))
                                 if len(times) > 1 and np.mean(times) > 0 else 0.0),
                "decomposition_time_median_s": float(np.median(decomposition_times)),
                "reconstruction_time_median_s": float(np.median(reconstruction_times)),
                "error_evaluation_time_median_s": float(np.median(error_times)),
                "relative_frobenius_error_mean": float(np.mean(errors)),
                "relative_frobenius_error_std": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
                "randomized_steps_mean": float(np.mean(randomized_step_counts)),
                "fallback_steps_mean": float(np.mean(fallback_step_counts)),
                "randomized_step_fraction": (
                    float(np.sum(randomized_step_counts) /
                          max(1, np.sum(randomized_step_counts) + np.sum(fallback_step_counts)))
                    if method.startswith("T3-rSVD") else ""
                ),
                "estimated_flops": estimate_flops(method, tensor.shape, rank,
                                                  p=(5 if method == "T3-rSVD-5-0" else 10 if method == "T3-rSVD-10-1" else p_randtt if method == "randTT-SVD" else p_pstt),
                                                  q=(0 if method == "T3-rSVD-5-0" else 1 if method == "T3-rSVD-10-1" else q_randtt if method == "randTT-SVD" else q_pstt)),
                "flop_convention": FLOP_CONVENTION,
                "repeats": len(times),
                }
                raw_rows.append(row)
                order_rows.append(row)
                print(f"    {method:14s} error={row['relative_frobenius_error_mean']:.3e} "
                      f"wall={row['wall_time_median_s']:.4g}s "
                      f"rand/fallback={row['randomized_steps_mean']:.1f}/"
                      f"{row['fallback_steps_mean']:.1f} "
                      f"FLOPs~{row['estimated_flops']:.3e}")

        # For time-to-accuracy, choose the fastest configuration meeting each
        # shared tolerance. If unavailable, choose the most accurate candidate.
        for method in all_methods:
            method_rows = [r for r in order_rows if r["method"] == method]
            for target in target_errors:
                eligible = [r for r in method_rows if
                            r["relative_frobenius_error_mean"] +
                            r["relative_frobenius_error_std"] <= target]
                if eligible:
                    chosen = min(eligible, key=lambda r: r["wall_time_median_s"])
                    reached = True
                else:
                    chosen = min(method_rows, key=lambda r: r["relative_frobenius_error_mean"]) if method_rows else None
                    reached = False
                if chosen is not None:
                    item = dict(chosen)
                    item["target_relative_error"] = target
                    item["target_reached"] = reached
                    threshold_rows.append(item)

        # Main order-scaling plots use one common, fixed rank across methods
        # and orders. The full rank sweep remains available in raw_rows, and
        # threshold_rows separately reports precision-matched time-to-accuracy.
        primary = []
        for method in all_methods:
            chosen = next((r for r in order_rows
                           if r["method"] == method and r["rank"] == fixed_rank), None)
            if chosen is not None:
                primary.append(chosen)
        order_rows = primary

        rows.extend(order_rows)
        del tensor
        gc.collect()

    summary_path = os.path.join(output_dir, f"{tensor_name.lower()}_accuracy_matched_by_order.csv")
    raw_path = os.path.join(output_dir, f"{tensor_name.lower()}_all_ranks_summary.csv")
    replicate_path = os.path.join(output_dir, f"{tensor_name.lower()}_all_repeats.csv")
    target_path = os.path.join(output_dir, f"{tensor_name.lower()}_time_to_accuracy_by_order.csv")
    if raw_rows:
        with open(raw_path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0].keys()))
            writer.writeheader()
            writer.writerows(raw_rows)
    if replicate_rows:
        with open(replicate_path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(replicate_rows[0].keys()))
            writer.writeheader()
            writer.writerows(replicate_rows)
    if rows:
        with open(summary_path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        with open(target_path, "w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(threshold_rows[0].keys()))
            writer.writeheader()
            writer.writerows(threshold_rows)
        if len(orders) > 1:
            tt_methods = ["detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1",
                          "TT-SVD", "randTT-SVD", "PSTT"]
            tucker_methods = ["detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1",
                              "HOSVD", "ST-HOSVD"]
            # Scaling plots use fixed-rank rows; time-to-accuracy is in the separate CSV.
            tt_plot = _save_order_scaling(rows, output_dir, tensor_name, "TT", tt_methods, "wall_time_median_s")
            tt_error_plot = _save_order_scaling(rows, output_dir, tensor_name, "TT", tt_methods, "relative_frobenius_error_mean")
            tucker_plot = _save_order_scaling(rows, output_dir, tensor_name, "HOSVD", tucker_methods, "wall_time_median_s")
            tucker_error_plot = _save_order_scaling(rows, output_dir, tensor_name, "HOSVD", tucker_methods, "relative_frobenius_error_mean")
        else:
            print("One tensor order was run. Order-scaling plots were skipped.")
        print(f"Summary CSV: {summary_path}")
        print(f"All-ranks raw CSV: {raw_path}")
        print(f"Per-repeat CSV: {replicate_path}")
        print(f"Per-order target-accuracy CSV: {target_path}")
        if len(orders) > 1:
            print(f"TT family: {tt_plot}; {tt_error_plot}")
            print(f"HOSVD family: {tucker_plot}; {tucker_error_plot}")
    else:
        print("No successful runs; no output files written.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor", choices=("A", "B"), default="A")
    parser.add_argument("--mode-size", type=int, default=16,
                        help="common mode size I_i for the order-scaling study")
    parser.add_argument("--orders", type=int, nargs="+", default=(4, 5, 6),
                        help="tensor orders N to sweep at the selected mode size")
    parser.add_argument("--study", choices=("order", "mode-size", "both"), default="mode-size",
                        help="scan tensor order N, mode size I_i, or both")
    parser.add_argument("--mode-sizes", type=int, nargs="+", default=(20, 30, 40, 50, 60),
                        help="mode sizes I_i for the fixed-order N=4 scan")
    parser.add_argument("--min-rank", type=int, default=1)
    parser.add_argument("--max-rank", type=int, default=None)
    parser.add_argument("--fixed-rank", type=int, default=3,
                        help="rank used for the fixed-rank time/error-vs-order curves")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--max-input-gib", type=float, default=0.20,
                        help="refuse dense tensors whose input alone exceeds this size")
    parser.add_argument("--no-warmup", action="store_true")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    base_output = args.output_dir or f"accuracy_matched_{args.tensor.lower()}"
    shared = {
        "tensor_name": args.tensor,
        "max_rank": args.max_rank,
        "min_rank": args.min_rank,
        "repeats": args.repeats,
        "warmup": not args.no_warmup,
        "seed": args.seed,
        "fixed_rank": args.fixed_rank,
        "max_input_gib": args.max_input_gib,
    }

    if args.study in {"order", "both"}:
        run_experiment(
            **shared,
            mode_size=args.mode_size,
            orders=args.orders,
            output_dir=os.path.join(base_output, f"order_N{args.mode_size}"),
        )

    if args.study in {"mode-size", "both"}:
        mode_rows = []
        mode_rank_rows = []
        for mode_size in sorted(set(args.mode_sizes)):
            run_output = os.path.join(base_output, f"mode_size_I{mode_size}")
            mode_rows.extend(run_experiment(
                **shared,
                mode_size=mode_size,
                orders=(4,),
                output_dir=run_output,
            ))
            rank_summary = os.path.join(
                run_output, f"{args.tensor.lower()}_all_ranks_summary.csv"
            )
            if os.path.exists(rank_summary):
                with open(rank_summary, newline="", encoding="utf-8-sig") as stream:
                    mode_rank_rows.extend(csv.DictReader(stream))
        if mode_rows:
            mode_output = os.path.join(base_output, "mode_size_summary")
            os.makedirs(mode_output, exist_ok=True)
            csv_path = os.path.join(mode_output, f"{args.tensor.lower()}_fixed_order_mode_size.csv")
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(mode_rows[0].keys()))
                writer.writeheader()
                writer.writerows(mode_rows)
            if mode_rank_rows:
                all_ranks_path = os.path.join(
                    mode_output, f"{args.tensor.lower()}_all_mode_sizes_all_ranks.csv"
                )
                with open(all_ranks_path, "w", newline="", encoding="utf-8-sig") as stream:
                    writer = csv.DictWriter(stream, fieldnames=list(mode_rank_rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(mode_rank_rows)

                threshold_rows = []
                for mode_size in sorted(set(int(row["mode_size"]) for row in mode_rank_rows)):
                    for method in sorted(set(row["method"] for row in mode_rank_rows)):
                        candidates = [
                            row for row in mode_rank_rows
                            if int(row["mode_size"]) == mode_size and row["method"] == method
                        ]
                        for target in (1e-2, 5e-3, 1e-3):
                            eligible = [
                                row for row in candidates
                                if float(row["relative_frobenius_error_mean"])
                                + float(row["relative_frobenius_error_std"]) <= target
                            ]
                            if eligible:
                                chosen = min(eligible, key=lambda row: float(row["wall_time_median_s"]))
                                reached = True
                            elif candidates:
                                chosen = min(
                                    candidates,
                                    key=lambda row: float(row["relative_frobenius_error_mean"]),
                                )
                                reached = False
                            else:
                                continue
                            threshold_rows.append({
                                "mode_size": mode_size, "order": 4,
                                "target_relative_error": target, "method": method,
                                "target_reached": reached, "rank": chosen["rank"],
                                "wall_time_median_s": chosen["wall_time_median_s"],
                                "wall_time_std_s": chosen["wall_time_std_s"],
                                "wall_time_cv": chosen["wall_time_cv"],
                                "achieved_error": chosen["relative_frobenius_error_mean"],
                                "randomized_step_fraction": chosen["randomized_step_fraction"],
                                "randomized_steps_mean": chosen["randomized_steps_mean"],
                                "fallback_steps_mean": chosen["fallback_steps_mean"],
                            })
                threshold_path = os.path.join(
                    mode_output, f"{args.tensor.lower()}_mode_size_time_to_accuracy.csv"
                )
                if threshold_rows:
                    with open(threshold_path, "w", newline="", encoding="utf-8-sig") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(threshold_rows[0].keys()))
                        writer.writeheader()
                        writer.writerows(threshold_rows)
                    print(f"Combined all-rank CSV: {all_ranks_path}")
                    print(f"Mode-size time-to-accuracy CSV: {threshold_path}")
            tt_methods = ["detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1",
                          "TT-SVD", "randTT-SVD", "PSTT"]
            hosvd_methods = ["detT3-SVD", "T3-rSVD-5-0", "T3-rSVD-10-1",
                             "HOSVD", "ST-HOSVD"]
            for family, methods in (("TT", tt_methods), ("HOSVD", hosvd_methods)):
                time_plot = _save_mode_scaling(
                    mode_rows, mode_output, args.tensor, family, methods,
                    "wall_time_median_s",
                )
                error_plot = _save_mode_scaling(
                    mode_rows, mode_output, args.tensor, family, methods,
                    "relative_frobenius_error_mean",
                )
                print(f"{family} mode-size plots: {time_plot}; {error_plot}")
            print(f"Combined mode-size CSV: {csv_path}")


if __name__ == "__main__":
    main()
