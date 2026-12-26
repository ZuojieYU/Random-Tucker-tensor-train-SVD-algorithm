"""
Example 3: five-order random/symmetrized tensor experiment.

This script follows the tensor definition in the manuscript:

    A in R^(I x I x I x I x J),
    A has iid N(0,1) entries,
    the first four modes are symmetrized, and
    each mode is weighted by the diagonal sequence i^(-2).

The script compares deterministic T3-SVD, hybrid T3-rSVD, and
forced T3-rSVD for two parameter settings.  It reports repeated-runtime statistics, relative
Frobenius error, optional five-order forward error, speedup, and
the fraction of randomized SVD steps.
"""
from __future__ import annotations

import csv
import ctypes
import gc
import itertools
import math
import os
import sys
import time
from dataclasses import dataclass

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# In a normal .py run, use the script location.  In Jupyter/Notebook,
# __file__ is undefined, so use the notebook's current working directory.
# T3_PROJECT_DIR can be set explicitly when the notebook is elsewhere.
if "T3_PROJECT_DIR" in os.environ:
    SCRIPT_DIR = os.path.abspath(os.environ["T3_PROJECT_DIR"])
elif "__file__" in globals():
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
else:
    SCRIPT_DIR = os.getcwd()
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dense_t3svd_fixed import (
    dense_t3svd_deterministic,
    dense_t3svd_randomized,
)
from reconstruct_t3 import reconstruct_t3


def available_memory_gb() -> float:
    """Return currently available physical memory in GiB when detectable."""
    try:
        import psutil
        return float(psutil.virtual_memory().available) / (1024 ** 3)
    except Exception:
        pass

    if os.name == "nt":
        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return float(status.ullAvailPhys) / (1024 ** 3)

    # AutoDL commonly runs Linux; use /proc when psutil is unavailable.
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as stream:
            for line in stream:
                if line.startswith("MemAvailable:"):
                    available_kib = float(line.split()[1])
                    return available_kib / (1024 ** 2)
    except (OSError, ValueError, IndexError):
        pass

    # If the platform does not expose available memory, do not reject a run
    # based only on an unavailable estimate; MemoryError is handled below.
    return float("inf")


def estimated_memory_requirement_gb(N: int, dtype=np.float32) -> float:
    """Conservative estimate for one dense five-order run in GiB.

    The estimate includes the input tensor, the symmetrized/scaled copies,
    float64 SVD work arrays used by the decomposition, and a small reserve.
    It is only a pre-check; actual MemoryError handling remains necessary.
    """
    raw_bytes = int(N) ** 5 * np.dtype(dtype).itemsize
    svd_bytes = int(N) ** 5 * max(np.dtype(dtype).itemsize, np.dtype(np.float64).itemsize)
    # Do not add a fixed 1 GiB reserve: that would incorrectly reject small
    # cases such as N=20.  The reserve is deliberately small and the actual
    # MemoryError handler below remains the final safeguard.
    return (2.0 * raw_bytes + 2.0 * svd_bytes) / (1024 ** 3) + 0.10


@dataclass(frozen=True)
class Method:
    name: str
    kind: str
    p: int = 0
    q: int = 0
    mode: str = "det"


def symmetrize_first_k_modes(A: np.ndarray, k: int) -> np.ndarray:
    """Average all permutations of the first k modes."""
    if k < 1 or k > A.ndim:
        raise ValueError("k must satisfy 1 <= k <= A.ndim")
    if any(A.shape[i] != A.shape[0] for i in range(k)):
        raise ValueError("the first k modes must have the same dimension")

    result = np.zeros_like(A)
    for perm in itertools.permutations(range(k)):
        axes = list(perm) + list(range(k, A.ndim))
        result += np.transpose(A, axes)
    result /= math.factorial(k)
    return result


def generate_example3_tensor(
    I: int = 20,
    J: int | None = None,
    seed: int = 2026,
    dtype=np.float32,
) -> np.ndarray:
    """Generate the five-order Example 3 random tensor.

    The tensor has shape (I, I, I, I, J). The first four modes are
    symmetrized, while the fifth mode may have a different size.
    """
    if J is None:
        J = max(2, round(5 * I / 6))
    if I < 2 or J < 2:
        raise ValueError("Example 3 requires I >= 2 and J >= 2")

    shape = (I, I, I, I, J)
    rng = np.random.default_rng(seed)
    A = rng.standard_normal(shape, dtype=dtype)

    # The definition symmetrizes the first four indices.
    A_sym = symmetrize_first_k_modes(A, k=4)
    del A

    # Apply the i^(-2) weighting independently along each mode.
    T = A_sym
    for mode, mode_size in enumerate(shape):
        shape_weights = [1] * 5
        shape_weights[mode] = mode_size
        weights = np.arange(1, mode_size + 1, dtype=dtype) ** (-2.0)
        T = T * weights.reshape(shape_weights)

    del A_sym
    gc.collect()
    return np.asarray(T, dtype=dtype)


def relative_frobenius_error(U, G, T: np.ndarray) -> float:
    T_hat = reconstruct_t3(U, G)
    if T_hat.shape != T.shape:
        raise RuntimeError(f"reconstruction shape {T_hat.shape} != {T.shape}")
    denominator = max(float(np.linalg.norm(T.ravel())), 1e-30)
    return float(np.linalg.norm((T - T_hat).ravel()) / denominator)


def forward_error_5d(U, G, T: np.ndarray, samples: int, seed: int) -> float:
    """Relative error of the full contraction with mode-sized test vectors."""
    T_hat = reconstruct_t3(U, G)
    if T.ndim != 5 or T_hat.shape != T.shape:
        raise ValueError("forward_error_5d requires a five-order tensor")

    rng = np.random.default_rng(seed)
    numerator = 0.0
    denominator = 0.0
    for _ in range(int(samples)):
        a = T
        ahat = T_hat
        for mode_size in T.shape:
            x = rng.standard_normal(mode_size)
            a = np.tensordot(x, a, axes=(0, 0))
            ahat = np.tensordot(x, ahat, axes=(0, 0))
        diff = float(a - ahat)
        numerator += diff * diff
        denominator += float(a) * float(a)
    return float(np.sqrt(numerator / max(denominator, 1e-30)))


def fallback_summary(stats: list[dict]) -> tuple[int, int, int, float]:
    total = len(stats)
    fallback = sum(bool(item.get("fallback", False)) for item in stats)
    randomized = total - fallback
    fraction = randomized / total if total else np.nan
    return randomized, fallback, total, fraction


def decompose(T, tucker_ranks, tt_ranks, method: Method):
    if method.kind == "det":
        U, G, info = dense_t3svd_deterministic(
            T, tucker_ranks, tt_ranks, return_time=True
        )
        return U, G, float(info["total"]), []

    if method.mode == "forced":
        fallback_rank_ratio = None
        small_matrix_size = 0
    else:
        fallback_rank_ratio = "auto"
        small_matrix_size = 128

    U, G, info, diagnostics = dense_t3svd_randomized(
        T,
        tucker_ranks,
        tt_ranks,
        p=method.p,
        q=method.q,
        reorthogonalize=True,
        on_fallback="ignore",
        fallback_rank_ratio=fallback_rank_ratio,
        small_matrix_size=small_matrix_size,
        return_time=True,
        return_diagnostics=True,
    )
    return U, G, float(info["total"]), diagnostics.get("randomized_fallbacks", [])


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"median": np.nan, "mean": np.nan, "std": np.nan,
                "q25": np.nan, "q75": np.nan}
    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "q25": float(np.percentile(values, 25)),
        "q75": float(np.percentile(values, 75)),
    }


def run_one_size(
    N: int,
    tucker_rank: int,
    tt_rank: int,
    methods: tuple[Method, ...],
    repeats: int = 10,
    seed: int = 2026,
    dtype=np.float32,
    forward_samples: int = 50,
):
    T = generate_example3_tensor(N=N, M=N, seed=seed, dtype=dtype)
    tucker_ranks = (min(tucker_rank, N),) * 5
    tt_ranks = (min(tt_rank, N),) * 4
    rows = []

    for method_id, method in enumerate(methods):
        times = []
        errors = []
        forward_errors = []
        fractions = []
        fallback_counts = []

        for repeat in range(int(repeats)):
            # Pair hybrid and forced runs with the same (p, q) using the
            # same random seed; this makes the fallback comparison fairer.
            parameter_seed = 100 * method.p + method.q
            run_seed = seed + 100000 * N + 1000 * parameter_seed + repeat
            np.random.seed(run_seed)
            try:
                U, G, elapsed, stats = decompose(
                    T, tucker_ranks, tt_ranks, method
                )
                times.append(elapsed)
                errors.append(relative_frobenius_error(U, G, T))
                forward_errors.append(
                    forward_error_5d(
                        U, G, T,
                        samples=forward_samples,
                        seed=run_seed + 1,
                    )
                )
                randomized, fallback, total, fraction = fallback_summary(stats)
                fractions.append(fraction)
                fallback_counts.append(fallback)
                del U, G
                gc.collect()
            except MemoryError:
                print(
                    f"MEMORY LIMIT: N={N}, method={method.name}, "
                    f"repeat={repeat}; stopping this experiment."
                )
                raise
            except Exception as exc:
                print(f"FAILED: N={N}, method={method.name}, repeat={repeat}: {exc}")

        t = summarize(times)
        e = summarize(errors)
        f = summarize(forward_errors)
        rows.append({
            "N": N,
            "shape": str((N, N, N, N, N)),
            "method": method.name,
            "mode": method.mode,
            "p": method.p,
            "q": method.q,
            "repeats": len(times),
            "time_median": t["median"],
            "time_mean": t["mean"],
            "time_std": t["std"],
            "time_q25": t["q25"],
            "time_q75": t["q75"],
            "frob_mean": e["mean"],
            "frob_std": e["std"],
            "forward_mean": f["mean"],
            "forward_std": f["std"],
            "randomized_fraction": float(np.nanmean(fractions)) if fractions else np.nan,
            "fallback_count": float(np.nanmean(fallback_counts)) if fallback_counts else 0.0,
        })

    del T
    gc.collect()
    return rows


def load_saved_rows(csv_path):
    """Load a previous checkpoint so an interrupted run can resume."""
    if not os.path.exists(csv_path):
        return []

    int_fields = {"N", "p", "q", "repeats"}
    float_fields = {
        "time_median", "time_mean", "time_std", "time_q25", "time_q75",
        "frob_mean", "frob_std", "forward_mean", "forward_std",
        "randomized_fraction", "fallback_count", "speedup",
    }
    rows = []
    with open(csv_path, "r", newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            for key in int_fields:
                if key in row and row[key] not in {"", None}:
                    row[key] = int(float(row[key]))
            for key in float_fields:
                if key in row:
                    row[key] = float(row[key]) if row[key] not in {"", None} else np.nan
            rows.append(row)
    return rows


def save_results_checkpoint(all_rows, completed_sizes, output_dir,
                            tucker_rank, tt_rank, repeats, seed):
    """Save all current results after each completed tensor size."""
    if not all_rows:
        return

    det_by_N = {
        row["N"]: row["time_median"]
        for row in all_rows if row["method"] == "T3-SVD"
    }
    for row in all_rows:
        base = det_by_N.get(row["N"], np.nan)
        row["speedup"] = (
            base / row["time_median"]
            if np.isfinite(base) and row["time_median"] > 0
            else np.nan
        )

    csv_path = os.path.join(output_dir, "example3_random_tensor_5d_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_rows[0].keys()))
        writer.writeheader()
        writer.writerows(all_rows)

    np.savez(
        os.path.join(output_dir, "example3_random_tensor_5d_results.npz"),
        rows=np.array(all_rows, dtype=object),
        N=np.asarray(sorted(set(completed_sizes)), dtype=int),
        tucker_rank=tucker_rank,
        tt_rank=tt_rank,
        repeats=repeats,
        seed=seed,
    )
    make_plots(all_rows, output_dir)
    save_hybrid_forced_table(all_rows, output_dir, max(completed_sizes))


def run_experiment(
    size_list=None,
    tucker_rank: int = 6,
    tt_rank: int = 4,
    p: int = 5,
    q: int = 0,
    p2: int = 10,
    q2: int = 1,
    repeats: int = 10,
    seed: int = 2026,
    dtype=np.float32,
    forward_samples: int = 50,
    output_dir: str = "example3_random_tensor_5d_results",
    resume: bool = True,
):
    if size_list is None:
        size_list = list(range(20, 51, 5))
    else:
        size_list = list(size_list)
    os.makedirs(output_dir, exist_ok=True)

    methods = (
        Method("T3-SVD", "det", mode="det"),
        Method(f"hybrid-rSVD({p},{q})", "rand", p, q, "hybrid"),
        Method(f"forced-rSVD({p},{q})", "rand", p, q, "forced"),
        Method(f"hybrid-rSVD({p2},{q2})", "rand", p2, q2, "hybrid"),
        Method(f"forced-rSVD({p2},{q2})", "rand", p2, q2, "forced"),
    )

    csv_path = os.path.join(output_dir, "example3_random_tensor_5d_results.csv")
    method_names = {method.name for method in methods}
    all_rows = []
    completed_sizes = []
    if resume:
        saved_rows = load_saved_rows(csv_path)
        for N in size_list:
            rows_at_N = [
                row for row in saved_rows
                if row.get("N") == N and row.get("method") in method_names
            ]
            if {row["method"] for row in rows_at_N} == method_names:
                all_rows.extend(rows_at_N)
                completed_sizes.append(N)
        if completed_sizes:
            print(f"Resume mode: skipping completed N={completed_sizes}")

    pending_sizes = [N for N in size_list if N not in completed_sizes]
    stop_reason = None
    for N in pending_sizes:
        gc.collect()
        available = available_memory_gb()
        required = estimated_memory_requirement_gb(N, dtype)
        if np.isfinite(available) and available < required:
            stop_reason = (
                f"N={N} requires about {required:.2f} GiB, "
                f"but only {available:.2f} GiB is available"
            )
            print(f"MEMORY CHECK: {stop_reason}; stopping before N={N}.")
            break

        print(
            f"Running Example 3 five-order tensor, N={N} "
            f"(estimated memory {required:.2f} GiB, "
            f"available {available:.2f} GiB)"
        )
        try:
            rows = run_one_size(
                N=N,
                tucker_rank=tucker_rank,
                tt_rank=tt_rank,
                methods=methods,
                repeats=repeats,
                seed=seed,
                dtype=dtype,
                forward_samples=forward_samples,
            )
        except MemoryError as exc:
            stop_reason = f"MemoryError while running N={N}: {exc}"
            print(f"MEMORY LIMIT: {stop_reason}; stopping before later sizes.")
            break

        all_rows.extend(rows)
        completed_sizes.append(N)
        completed_sizes.sort()
        save_results_checkpoint(
            all_rows, completed_sizes, output_dir,
            tucker_rank, tt_rank, repeats, seed,
        )
        print(f"Checkpoint saved after N={N}.")

    if not all_rows:
        print("No completed sizes; existing output files were left unchanged.")
        return []

    save_results_checkpoint(
        all_rows, completed_sizes, output_dir,
        tucker_rank, tt_rank, repeats, seed,
    )
    if stop_reason:
        print(f"Partial run preserved: completed N={completed_sizes}")
        print(f"Stop reason: {stop_reason}")
    print(f"Saved results to {os.path.abspath(output_dir)}")
    return all_rows


def make_plots(rows, output_dir):
    methods = list(dict.fromkeys(row["method"] for row in rows))
    color_map = {
        "T3-SVD": "#0072B2",
        "hybrid-rSVD(5,0)": "#D55E00",
        "forced-rSVD(5,0)": "#9467BD",
        "hybrid-rSVD(10,1)": "#CC79A7",
        "forced-rSVD(10,1)": "#009E73",
    }

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    error_methods = [method for method in methods if method != "T3-SVD"]
    error_offsets = {
        method: 0.16 * (index - (len(error_methods) - 1) / 2.0)
        for index, method in enumerate(error_methods)
    }

    for method in methods:
        color = color_map.get(method, "#009E73")
        data = [row for row in rows if row["method"] == method]
        data.sort(key=lambda row: row["N"])
        x = [row["N"] for row in data]
        axes[0].errorbar(
            x, [row["time_median"] for row in data],
            yerr=[
                [row["time_median"] - row["time_q25"] for row in data],
                [row["time_q75"] - row["time_median"] for row in data],
            ], marker="o", capsize=3, label=method, color=color,
        )
        # Offset only the error-panel x positions so overlapping error bars
        # remain visible. The x ticks still denote the actual N values.
        if method == "T3-SVD":
            error_x = np.asarray(x, dtype=float)
        else:
            error_x = np.asarray(x, dtype=float) + error_offsets[method]
        axes[1].errorbar(
            error_x, [row["frob_mean"] for row in data],
            yerr=[row["frob_std"] for row in data],
            fmt="-o", capsize=5, capthick=1.3, elinewidth=1.5,
            markersize=5, markeredgecolor="white", markeredgewidth=0.5,
            label=method, color=color, zorder=3,
        )

        # T3-SVD is deterministic and has no randomized steps, so it is not
        # included in the randomized-step fraction panel.
        if method != "T3-SVD":
            axes[2].plot(
                x, [row["randomized_fraction"] for row in data],
                marker="o", label=method, color=color,
            )

    axes[0].set_title("CPU time")
    axes[0].set_xlabel("I")
    axes[0].set_ylabel("median time (s)")
    axes[1].set_title("Relative Frobenius error (offset for visibility)")
    axes[1].set_xlabel("I")
    axes[1].set_yscale("log")
    axes[2].set_title("Randomized-step fraction (rSVD methods)")
    axes[2].set_xlabel("I")
    axes[2].set_ylabel("fraction")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "example3_random_tensor_5d_summary.png"), dpi=300)
    plt.close(fig)


def save_hybrid_forced_table(rows, output_dir, target_N):
    """Save a compact LaTeX table for the fallback ablation."""
    selected_names = {
        "T3-SVD",
        "hybrid-rSVD(5,0)",
        "forced-rSVD(5,0)",
        "hybrid-rSVD(10,1)",
        "forced-rSVD(10,1)",
    }
    selected = [
        row for row in rows
        if int(row["N"]) == int(target_N)
        and row["method"] in selected_names
    ]
    if not selected:
        return

    order = {
        "T3-SVD": 0,
        "hybrid-rSVD(5,0)": 1,
        "forced-rSVD(5,0)": 2,
        "hybrid-rSVD(10,1)": 3,
        "forced-rSVD(10,1)": 4,
    }
    selected.sort(key=lambda row: order.get(row["method"], 99))
    path = os.path.join(output_dir, f"hybrid_forced_N{target_N}.tex")
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("\\begin{table}[H]\n\\centering\n")
        stream.write(
            "\\caption{Hybrid and forced randomized T3-SVD at "
            f"$N={target_N}$.}}\n"
        )
        stream.write("\\begin{tabular}{lrrrr}\\hline\n")
        stream.write(
            "Method & Median time & Frobenius error & "
            "Fallback count & Randomized fraction \\\\\n"
        )
        stream.write("\\hline\n")
        for row in selected:
            stream.write(
                f"{row['method']} & "
                f"{row['time_median']:.4e} & "
                f"{row['frob_mean']:.4e} $\\pm$ {row['frob_std']:.2e} & "
                f"{row['fallback_count']:.2f} & "
                f"{row['randomized_fraction']:.3f} \\\\\n"
            )
        stream.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    print(f"Saved: {path}")


if __name__ == "__main__":
    run_experiment(
        size_list=list(range(20, 51, 5)),
        tucker_rank=6,
        tt_rank=4,
        p=5,
        q=0,
        p2=10,
        q2=1,
        repeats=10,
        seed=2026,
        dtype=np.float32,
        forward_samples=50,
        output_dir="example3_random_tensor_5d_results",
    )
