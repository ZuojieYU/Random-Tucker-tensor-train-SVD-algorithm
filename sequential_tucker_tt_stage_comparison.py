"""Compare four deterministic/randomized Tucker--TT stage combinations.

The experiment uses the smooth order-five Tensor A/B examples, fixed Tucker
and TT ranks, and randomized SVD parameters (p, q)=(5,0).
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ("A1", "Deterministic Tucker + deterministic TT", "det", "det", "#0072B2", "o"),
    ("A2", "Randomized Tucker + deterministic TT", "rand", "det", "#D55E00", "s"),
    ("A3", "Deterministic Tucker + randomized TT", "det", "rand", "#009E73", "^"),
    ("A4", "Randomized Tucker + randomized TT", "rand", "rand", "#9467BD", "D"),
)


def make_tensor(label: str, mode_size: int, order: int = 5) -> np.ndarray:
    """Generate the smooth Tensor A or B used in the supplied experiments."""
    axes = [np.arange(1, mode_size + 1, dtype=np.float64) for _ in range(order)]
    coordinates = np.meshgrid(*axes, indexing="ij", sparse=True)
    label = label.upper()
    if label == "A":
        radius_squared = sum(
            ((coordinate - 1) / (mode_size - 1)) ** 2
            for coordinate in coordinates
        )
        return np.asarray(np.sin(np.sqrt(radius_squared)), dtype=np.float64)
    if label == "B":
        return np.asarray(
            (mode_size - 1) / (mode_size + sum(coordinates)), dtype=np.float64
        )
    raise ValueError("tensor must be A or B")


def mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    order = (mode,) + tuple(i for i in range(tensor.ndim) if i != mode)
    moved = np.transpose(tensor, order)
    product = matrix @ moved.reshape(tensor.shape[mode], -1)
    shape = (matrix.shape[0],) + tuple(tensor.shape[i] for i in order[1:])
    return np.transpose(product.reshape(shape), np.argsort(order))


def randomized_svd(matrix: np.ndarray, rank: int, rng: np.random.Generator):
    """Gaussian randomized range finder with p=5 and q=0."""
    m, n = matrix.shape
    target = min(int(rank), m, n)
    sketch_size = min(target + 5, m, n)
    omega = rng.standard_normal((n, sketch_size))
    basis, _ = np.linalg.qr(matrix @ omega, mode="reduced")
    small_matrix = basis.T @ matrix
    left, singular, right = np.linalg.svd(small_matrix, full_matrices=False)
    return basis @ left[:, :target], singular[:target], right[:target, :]


def tucker_stage(tensor, rank, method, rng):
    factors = []
    for mode in range(tensor.ndim):
        unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
        if method == "rand":
            factor, _, _ = randomized_svd(unfolding, rank, rng)
        else:
            factor, _, _ = np.linalg.svd(unfolding, full_matrices=False)
            factor = factor[:, :rank]
        factors.append(factor)

    core = tensor
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    return factors, core


def tt_stage(core, rank, method, rng):
    """Left-to-right TT-SVD of the Tucker core."""
    cores = []
    remainder = core.copy()
    left_rank = 1
    for mode in range(core.ndim - 1):
        matrix = remainder.reshape(left_rank * core.shape[mode], -1)
        target = min(rank, *matrix.shape)
        if method == "rand":
            left, singular, right = randomized_svd(matrix, target, rng)
        else:
            left, singular, right = np.linalg.svd(matrix, full_matrices=False)
            left, singular, right = left[:, :target], singular[:target], right[:target, :]
        cores.append(left.reshape(left_rank, core.shape[mode], target))
        remainder = (singular[:, None] * right).reshape(
            (target,) + core.shape[mode + 1:]
        )
        left_rank = target
    cores.append(remainder.reshape(left_rank, core.shape[-1], 1))
    return cores


def reconstruct_tt(cores):
    result = cores[0]
    for core in cores[1:]:
        result = np.tensordot(result, core, axes=([-1], [0]))
    return np.squeeze(result, axis=(0, -1))


def reconstruct_tucker_tt(factors, cores):
    tensor = reconstruct_tt(cores)
    for mode, factor in enumerate(factors):
        tensor = mode_product(tensor, factor, mode)
    return tensor


def run_method(tensor, tucker_rank, tt_rank, tucker_kind, tt_kind, seed):
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    factors, core = tucker_stage(tensor, tucker_rank, tucker_kind, rng)
    tt_cores = tt_stage(core, tt_rank, tt_kind, rng)
    approximation = reconstruct_tucker_tt(factors, tt_cores)
    elapsed = time.perf_counter() - start
    error = np.linalg.norm(tensor - approximation) / np.linalg.norm(tensor)
    return elapsed, float(error)


def summarize(samples):
    times = np.asarray([sample[0] for sample in samples], dtype=float)
    errors = np.asarray([sample[1] for sample in samples], dtype=float)
    return {
        "time_median_s": float(np.median(times)),
        "time_mean_s": float(np.mean(times)),
        "time_std_s": float(np.std(times, ddof=1)) if len(times) > 1 else 0.0,
        "time_q25_s": float(np.quantile(times, 0.25)),
        "time_q75_s": float(np.quantile(times, 0.75)),
        "error_mean": float(np.mean(errors)),
        "error_std": float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0,
        "error_ratio_to_A1_mean": float("nan"),
        "error_ratio_to_A1_std": float("nan"),
    }


def save_table(path: Path, summary_rows):
    columns = ("tensor", "order", "mode_size", "tucker_rank", "tt_rank", "variant", "method",
               "tucker_stage", "tt_stage", "p", "q", "repeats",
               "time_median_s", "time_mean_s", "time_std_s", "time_q25_s",
               "time_q75_s", "error_mean", "error_std",
               "error_ratio_to_A1_mean", "error_ratio_to_A1_std")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(summary_rows)


def save_latex(path: Path, tensor_label: str, summary_rows):
    sizes = sorted({row["mode_size"] for row in summary_rows})
    methods = [method for method, *_ in METHODS]
    by_key = {(row["variant"], row["mode_size"]): row for row in summary_rows}
    with path.open("w", encoding="utf-8") as stream:
        stream.write("\\begin{table}[htbp]\n\\centering\n")
        stream.write(
            f"\\caption{{Runtime and relative Frobenius error for four "
            f"sequential Tucker--TT variants on Tensor $\\mathcal{{{tensor_label}}}$.}}\n"
        )
        stream.write(f"\\label{{tab:tucker-tt-stages-{tensor_label.lower()}}}\n")
        stream.write("\\begin{tabular}{ll" + "rrr" * len(sizes) + "}\n\\hline\n")
        stream.write("Variant & Method")
        for size in sizes:
            stream.write(f" & \\multicolumn{{3}}{{c}}{{ $I={size}$ }}")
        stream.write(" \\\\\n\\hline\n")
        stream.write(" & ")
        for _ in sizes:
            stream.write(" & Time (s) & Error & Error ratio")
        stream.write(" \\\\\n\\hline\n")
        for variant in methods:
            method = next(entry[1] for entry in METHODS if entry[0] == variant)
            stream.write(f"{variant} & {method}")
            for size in sizes:
                row = by_key[variant, size]
                stream.write(
                    f" & {row['time_median_s']:.3g}"
                    f" & {row['error_mean']:.3e}"
                    f" & {row['error_ratio_to_A1_mean']:.6f}"
                )
            stream.write(" \\\\\n")
        stream.write("\\hline\n\\end{tabular}\n\\end{table}\n")


def save_figure(path: Path, tensor_label: str, summary_rows):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for variant, method, _, _, color, marker in METHODS:
        rows = sorted((row for row in summary_rows if row["variant"] == variant),
                      key=lambda row: row["mode_size"])
        sizes = [row["mode_size"] for row in rows]
        axes[0].errorbar(
            sizes, [row["time_median_s"] for row in rows],
            yerr=np.vstack((
                np.maximum(np.asarray([row["time_median_s"] for row in rows])
                           - np.asarray([row["time_q25_s"] for row in rows]), 0),
                np.maximum(np.asarray([row["time_q75_s"] for row in rows])
                           - np.asarray([row["time_median_s"] for row in rows]), 0),
            )), color=color,
            marker=marker, linewidth=1.8, capsize=3, label=f"{variant}: {method}",
        )
        axes[1].errorbar(
            sizes, [row["error_ratio_to_A1_mean"] for row in rows],
            yerr=[row["error_ratio_to_A1_std"] for row in rows], color=color,
            marker=marker, linewidth=1.8, capsize=3, label=f"{variant}: {method}",
        )
    axes[0].set_title("CPU runtime")
    axes[0].set_ylabel("Median runtime (s), bars show IQR")
    axes[1].set_title("Accuracy relative to A1")
    axes[1].set_ylabel("Relative error ratio (variant / A1)")
    axes[1].set_yscale("log")
    axes[1].axhline(1.0, color="0.35", linestyle="--", linewidth=1.0,
                    label="A1 reference (ratio = 1)")
    for axis in axes:
        axis.set_xlabel("Mode size $I$ (tensor order $d=5$)")
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(fontsize=7, frameon=True)
    fig.suptitle(f"Sequential Tucker--TT stage variants on Tensor {tensor_label}")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_experiment(tensor_label, mode_sizes, tucker_rank, tt_rank,
                   repeats, warmup_runs, seed, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows = []
    summary_rows = []
    for mode_size in mode_sizes:
        tensor = make_tensor(tensor_label, mode_size)
        samples_by_variant = {}
        for variant, method, tucker_kind, tt_kind, _, _ in METHODS:
            samples = []
            for warmup in range(warmup_runs):
                run_method(
                    tensor, tucker_rank, tt_rank, tucker_kind, tt_kind,
                    seed + 10_000_000 + 100_000 * mode_size
                    + 100 * warmup + ord(variant[-1]),
                )
            for repeat in range(repeats):
                result = run_method(
                    tensor, tucker_rank, tt_rank, tucker_kind, tt_kind,
                    seed + 100_000 * mode_size + 100 * repeat + ord(variant[-1]),
                )
                samples.append(result)
                raw_rows.append({
                    "tensor": tensor_label, "order": tensor.ndim,
                    "mode_size": mode_size, "tucker_rank": tucker_rank,
                    "tt_rank": tt_rank, "variant": variant,
                    "method": method, "repeat": repeat + 1,
                    "tucker_stage": "randomized" if tucker_kind == "rand" else "deterministic",
                    "tt_stage": "randomized" if tt_kind == "rand" else "deterministic",
                    "p": 5 if "rand" in (tucker_kind, tt_kind) else 0,
                    "q": 0, "time_s": result[0], "relative_frobenius_error": result[1],
                })
            samples_by_variant[variant] = samples

        reference_error = float(np.mean([sample[1] for sample in samples_by_variant["A1"]]))
        if reference_error <= 0:
            raise ValueError(f"A1 error must be positive at mode size {mode_size}")

        for variant, method, tucker_kind, tt_kind, _, _ in METHODS:
            samples = samples_by_variant[variant]
            stats = summarize(samples)
            ratios = np.asarray([sample[1] / reference_error for sample in samples])
            stats["error_ratio_to_A1_mean"] = float(np.mean(ratios))
            stats["error_ratio_to_A1_std"] = (
                float(np.std(ratios, ddof=1)) if len(ratios) > 1 else 0.0
            )
            summary_rows.append({
                "tensor": tensor_label, "order": tensor.ndim,
                "mode_size": mode_size, "tucker_rank": tucker_rank,
                "tt_rank": tt_rank, "variant": variant,
                "method": method, "tucker_stage": tucker_kind,
                "tt_stage": tt_kind, "p": 5, "q": 0, "repeats": repeats,
                **stats,
            })
            print(
                f"Tensor {tensor_label}, I={mode_size}, {variant}: "
                f"{stats['time_median_s']:.4g}s, error={stats['error_mean']:.4e}"
            )

    raw_path = output_dir / f"tensor_{tensor_label.lower()}_stage_variants_raw.csv"
    with raw_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(raw_rows[0]))
        writer.writeheader()
        writer.writerows(raw_rows)
    save_table(output_dir / f"tensor_{tensor_label.lower()}_stage_variants_summary.csv", summary_rows)
    save_latex(output_dir / f"tensor_{tensor_label.lower()}_stage_variants_table.tex", tensor_label, summary_rows)
    save_figure(output_dir / f"tensor_{tensor_label.lower()}_stage_variants.png", tensor_label, summary_rows)
    print(f"Saved experiment outputs in {output_dir.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tensor", choices=("A", "B"), default="A")
    parser.add_argument("--mode-sizes", type=int, nargs="+", default=(10, 15, 20, 25, 30, 35, 40, 45))
    parser.add_argument("--tucker-rank", type=int, default=8)
    parser.add_argument("--tt-rank", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--warmup-runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output-dir", type=Path, default=Path("tucker_tt_stage_variants"))
    args = parser.parse_args()
    if (args.tucker_rank < 1 or args.tt_rank < 1 or args.repeats < 1
            or args.warmup_runs < 0 or any(size < 2 for size in args.mode_sizes)):
        parser.error("ranks/repeats must be positive, warmup runs nonnegative, and mode sizes >= 2")
    if args.tucker_rank > min(args.mode_sizes) or args.tt_rank > min(args.mode_sizes):
        parser.error("Tucker and TT ranks cannot exceed the smallest mode size")
    run_experiment(args.tensor, sorted(set(args.mode_sizes)), args.tucker_rank,
                   args.tt_rank, args.repeats, args.warmup_runs,
                   args.seed, args.output_dir)


if __name__ == "__main__":
    main()
