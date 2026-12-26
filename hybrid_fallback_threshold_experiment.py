"""Numerical sensitivity study for Dense T3-rSVD fallback thresholds.

The experiment independently varies the sketch-size, target-rank, and
small-matrix criteria and records runtime, approximation error, and fallback
frequency for the fifth-order random tensor.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

import numpy as np


SOURCE_DIR = Path(r"E:\studyAPP\PythonProject\T3")
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "hybrid_fallback_threshold_results_I40_J33"
ALPHAS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
BETAS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
M0_VALUES = (10, 20, 30, 40, 50, 60, 80)

if str(SOURCE_DIR) not in sys.path:
    sys.path.insert(0, str(SOURCE_DIR))

import dense_t3svd_fixed as t3  # noqa: E402
from example3_random_tensor_5d_revised import (  # noqa: E402
    generate_example3_tensor,
    relative_frobenius_error,
)
from reconstruct_t3 import reconstruct_t3  # noqa: E402


def _threshold_randomized_svd(alpha, beta, m0, force_random=False):
    """Temporarily install a policy wrapper, preserving the original SVD code."""
    original = t3.randomized_svd

    def wrapped(A, k, p=5, q=1, reorthogonalize=True, on_fallback="warn",
                fallback_rank_ratio="auto", stats=None, small_matrix_size=128):
        A = np.asarray(A)
        m, n = A.shape
        r = min(m, n)
        k_eff = min(int(k), r)
        ell = min(k_eff + int(p), r)
        reason = "randomized"

        if force_random:
            use_det = False
            reason = "forced_randomized"
        else:
            conditions = []
            if alpha is not None:
                conditions.append(("sketch_threshold", ell >= float(alpha) * r))
            if m0 is not None and int(m0) > 0:
                conditions.append(("small_matrix_threshold", r <= int(m0)))
            if beta is not None:
                conditions.append(("target_rank_threshold", k_eff >= float(beta) * r))
            use_det = any(hit for _, hit in conditions)
            reason = next((name for name, hit in conditions if hit), "randomized")

        if stats is not None:
            stats.append({
                "matrix_shape": (int(m), int(n)),
                "k": int(k_eff),
                "l": int(ell),
                "max_rank": int(r),
                "fallback": bool(use_det),
                "reason": reason,
                "triggered_conditions": tuple(name for name, hit in conditions if hit)
                if not force_random else (),
                "effective_fallback_rank_ratio": None,
                "small_matrix_size": 0 if m0 is None else int(m0),
            })

        if use_det:
            if on_fallback == "raise":
                raise RuntimeError(f"Deterministic fallback requested: {reason}")
            return t3.deterministic_svd(A, k_eff)

        # Disable the source module's bundled policy. This isolates the
        # separately specified alpha/beta/m0 criteria above.
        return original(
            A, k_eff, p=p, q=q, reorthogonalize=reorthogonalize,
            on_fallback=on_fallback, fallback_rank_ratio=None,
            stats=None, small_matrix_size=0,
        )

    t3.randomized_svd = wrapped
    try:
        yield
    finally:
        t3.randomized_svd = original


@contextmanager
def threshold_policy(alpha, beta, m0, force_random=False):
    yield from _threshold_randomized_svd(alpha, beta, m0, force_random)


def _run_decomposition(T, tucker_ranks, tt_ranks, method, p, q,
                       alpha=0.6, beta=0.8, m0=20, seed=2026):
    np.random.seed(seed)
    stats = []
    condition_counts = Counter()
    started = time.perf_counter()
    if method == "deterministic":
        U, G = t3.t3svd_deterministic(
            T, tucker_ranks, tt_ranks, verbose=False
        )
        elapsed = time.perf_counter() - started
        # For a five-way tensor this algorithm performs d Tucker and d-1 TT
        # truncations: nine local SVD calls in total.
        call_count = 2 * T.ndim - 1
        fallback_count = call_count
        reasons = Counter({"deterministic_method": call_count})
    else:
        forced = method == "forced_randomized"
        with threshold_policy(alpha, beta, m0, force_random=forced):
            U, G, info, diagnostics = t3.dense_t3svd_randomized(
                T, tucker_ranks, tt_ranks, p=p, q=q,
                reorthogonalize=True, on_fallback="ignore",
                fallback_rank_ratio=None, small_matrix_size=0,
                return_time=True, return_diagnostics=True, verbose=False,
            )
        elapsed = float(info["total"])
        stats = diagnostics.get("randomized_fallbacks", [])
        call_count = len(stats)
        fallback_count = sum(bool(item.get("fallback")) for item in stats)
        reasons = Counter(item.get("reason", "unknown") for item in stats)
        condition_counts = Counter(
            condition
            for item in stats
            for condition in item.get("triggered_conditions", ())
        )

    error = relative_frobenius_error(U, G, T)
    # Count calls observed in the actual decomposition, not 2*N-1 where N
    # could be misread as the matrix dimension. Here the tensor order is 5.
    return {
        "method": method,
        "time_s": elapsed,
        "relative_frobenius_error": error,
        "fallback_count": fallback_count,
        "local_svd_calls": call_count,
        "fallback_percent": 100.0 * fallback_count / call_count if call_count else 0.0,
        "fallback_reasons": dict(reasons),
        "sketch_threshold_count": condition_counts.get("sketch_threshold", 0),
        "small_matrix_threshold_count": condition_counts.get("small_matrix_threshold", 0),
        "target_rank_threshold_count": condition_counts.get("target_rank_threshold", 0),
        "call_stats": stats,
    }


def _write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _median_summary(rows):
    groups = {}
    for row in rows:
        key = (row["experiment"], row["parameter"], row["value"], row["method"])
        groups.setdefault(key, []).append(row)
    out = []
    for (experiment, parameter, value, method), group in groups.items():
        record = {
            "experiment": experiment,
            "parameter": parameter,
            "value": value,
            "method": method,
            "repeats": len(group),
        }
        for field in ("time_s", "relative_frobenius_error", "fallback_count",
                      "fallback_percent", "local_svd_calls",
                      "sketch_threshold_count", "small_matrix_threshold_count",
                      "target_rank_threshold_count"):
            record[f"median_{field}"] = float(np.median([r[field] for r in group]))
        out.append(record)
    return out


def make_plots(output_dir=DEFAULT_OUTPUT):
    """Create comparison and threshold-sensitivity figures from the raw CSV."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir).resolve()
    raw_path = output_dir / "hybrid_fallback_raw.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"找不到实验原始结果：{raw_path}")
    with raw_path.open("r", newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"结果文件为空：{raw_path}")

    def numeric(group, field):
        return np.asarray([float(row[field]) for row in group], dtype=float)

    def median_iqr(ax, x, group, field, color, marker="o"):
        values = numeric(group, field)
        med = float(np.median(values))
        low, high = np.percentile(values, [25, 75])
        ax.errorbar(
            x, med, yerr=[[max(0.0, med - low)], [max(0.0, high - med)]],
            fmt=marker + "-", color=color, linewidth=1.8, markersize=6,
            capsize=3,
        )
        return med

    colors = {
        "deterministic": "#4C78A8",
        "forced_randomized": "#F58518",
        "hybrid": "#54A24B",
    }
    labels = {
        "deterministic": "Deterministic T3-SVD",
        "forced_randomized": "Forced randomized T3-rSVD",
        "hybrid": "Hybrid T3-rSVD",
    }

    # Figure 1: direct method comparison, with medians and IQR across repeats.
    methods = ["deterministic", "forced_randomized", "hybrid"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), constrained_layout=True)
    fields = (
        ("time_s", "Execution time (s)"),
        ("relative_frobenius_error", "Relative Frobenius error"),
        ("fallback_percent", "Deterministic fallback (%)"),
    )
    for ax, (field, ylabel) in zip(axes, fields):
        for x, method in enumerate(methods):
            group = [r for r in rows if r["experiment"] == "method_comparison"
                     and r["method"] == method]
            if group:
                median_iqr(ax, x, group, field, colors[method])
        ax.set_xticks(range(len(methods)), ["Deterministic", "Forced\nrandomized", "Hybrid"])
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.spines[["top", "right"]].set_visible(False)
    axes[2].set_ylim(bottom=0)
    fig.suptitle("T3-SVD method comparison (median and IQR)", fontsize=14)
    comparison_path = output_dir / "hybrid_fallback_method_comparison.png"
    fig.savefig(comparison_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: each threshold gets its own row; columns show time, error,
    # and fallback rate so unlike parameter scales are never mixed together.
    params = [
        ("alpha", "Sketch-size threshold α", "α"),
        ("m0", "Minimum matrix-size threshold m₀", "m₀"),
        ("beta", "Target-rank threshold β", "β"),
    ]
    fields = (
        ("time_s", "Median execution time (s)"),
        ("relative_frobenius_error", "Median relative error"),
        ("fallback_percent", "Median fallback (%)"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(12.8, 10.0), constrained_layout=True)
    for row_idx, (parameter, title, xlabel) in enumerate(params):
        values = sorted(
            {float(r["value"]) for r in rows
             if r["experiment"] == f"{parameter}_sensitivity"}
        )
        for col_idx, (field, ylabel) in enumerate(fields):
            ax = axes[row_idx, col_idx]
            for x, value in enumerate(values):
                group = [r for r in rows
                         if r["experiment"] == f"{parameter}_sensitivity"
                         and float(r["value"]) == value]
                if group:
                    median_iqr(ax, x, group, field, "#4C78A8", marker="o")
            ax.set_xticks(range(len(values)), [f"{v:g}" for v in values])
            ax.set_xlabel(xlabel)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", linestyle="--", alpha=0.35)
            ax.spines[["top", "right"]].set_visible(False)
            if col_idx == 0:
                ax.set_title(title, loc="left", fontsize=11)
            if field == "fallback_percent":
                ax.set_ylim(0, 105)
    fig.suptitle("Isolated sensitivity of hybrid T3-rSVD fallback thresholds\n"
                 "Only the swept threshold is active; markers are medians, bars are IQR",
                 fontsize=14)
    sensitivity_path = output_dir / "hybrid_fallback_threshold_sensitivity.png"
    fig.savefig(sensitivity_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"图已保存：\n  {comparison_path}\n  {sensitivity_path}")
    return comparison_path, sensitivity_path


def run(I=40, J=None, repeats=10, seed=2026, p=5, q=0, tucker_rank=20,
        tt_rank=18, output_dir=DEFAULT_OUTPUT, quick=False):
    if J is None:
        J = max(2, round(5 * I / 6))
    if I < 8 or J < 2:
        raise ValueError("I 至少为 8 且 J 至少为 2，才能运行当前固定秩实验。")
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if quick:
        I, J, repeats, tucker_rank, tt_rank = 8, 7, 1, 3, 2
        alpha_values, beta_values, m0_values = (0.6,), (0.8,), (20,)
    else:
        alpha_values, beta_values, m0_values = ALPHAS, BETAS, M0_VALUES

    shape = (I, I, I, I, J)
    print(f"生成五阶随机张量: shape={shape}, seed={seed}")
    T = generate_example3_tensor(I=I, J=J, seed=seed, dtype=np.float32)
    tucker_ranks = tuple(min(tucker_rank, dim) for dim in shape)
    tt_ranks = tuple(
        min(tt_rank, shape[mode], shape[mode + 1])
        for mode in range(len(shape) - 1)
    )
    raw_rows = []
    call_rows = []

    def append_run(row, result, rep):
        raw_rows.append(row)
        for call_index, call in enumerate(result.get("call_stats", []), start=1):
            m, n_local = call["matrix_shape"]
            r = call["max_rank"]
            call_rows.append({
                "experiment": row["experiment"],
                "parameter": row["parameter"],
                "value": row["value"],
                "repeat": rep + 1,
                "call_index": call_index,
                "stage": call.get("stage", ""),
                "matrix_rows": m,
                "matrix_cols": n_local,
                "r_min_dimension": r,
                "k": call["k"],
                "l": call["l"],
                "k_over_r": call["k"] / r if r else np.nan,
                "l_over_r": call["l"] / r if r else np.nan,
                "fallback": bool(call["fallback"]),
                "primary_reason": call.get("reason", ""),
                "triggered_conditions": ";".join(call.get("triggered_conditions", ())),
                "alpha": row["alpha"],
                "beta": row["beta"],
                "m0": row["m0"],
            })

    # Baselines under the recommended/default hybrid thresholds.
    baseline_methods = ("deterministic", "forced_randomized", "hybrid")
    for rep in range(repeats):
        for method in baseline_methods:
            result = _run_decomposition(
                T, tucker_ranks, tt_ranks, method, p, q,
                alpha=0.6, beta=0.8, m0=20,
                seed=seed + 10_000 + rep,
            )
            append_run(_row("method_comparison", "method", method,
                            rep, I, J, tucker_ranks, tt_ranks, p, q,
                            0.6, 0.8, 20, result), result, rep)
            print(f"comparison {method} rep={rep + 1}/{repeats}: "
                  f"{result['time_s']:.4g}s, err={result['relative_frobenius_error']:.3g}")

    sweeps = (
        ("alpha", alpha_values, lambda v: (v, None, 0)),
        ("m0", m0_values, lambda v: (None, None, v)),
        ("beta", beta_values, lambda v: (None, v, 0)),
    )
    sweep_tasks = [
        (parameter, value, rep)
        for parameter, values, _ in sweeps
        for value in values
        for rep in range(repeats)
    ]
    np.random.default_rng(seed + 30_000).shuffle(sweep_tasks)
    configure_by_parameter = {parameter: configure for parameter, _, configure in sweeps}
    for parameter, value, rep in sweep_tasks:
        alpha, beta, m0 = configure_by_parameter[parameter](value)
        result = _run_decomposition(
            T, tucker_ranks, tt_ranks, "hybrid", p, q,
            alpha=alpha, beta=beta, m0=m0,
            seed=seed + 20_000 + rep,
        )
        append_run(_row(
            f"{parameter}_sensitivity", parameter, value, rep,
            I, J, tucker_ranks, tt_ranks, p, q, alpha, beta, m0, result,
        ), result, rep)
        print(f"{parameter}={value}: rep={rep + 1}/{repeats}, "
              f"fallback={result['fallback_count']}/{result['local_svd_calls']}, "
              f"{result['time_s']:.4g}s")

    _write_csv(output_dir / "hybrid_fallback_raw.csv", raw_rows)
    summary_rows = _median_summary(raw_rows)
    _write_csv(output_dir / "hybrid_fallback_summary.csv", summary_rows)
    _write_csv(output_dir / "hybrid_fallback_local_calls.csv", call_rows)
    make_plots(output_dir)
    if not quick:
        for parameter in ("alpha", "beta", "m0"):
            counts = {
                row["median_fallback_count"]
                for row in summary_rows
                if row["experiment"] == f"{parameter}_sensitivity"
            }
            if len(counts) <= 1:
                print(
                    f"提示：{parameter} 扫描没有改变回退总数；请结合 "
                    "hybrid_fallback_local_calls.csv 中的 k/r、l/r 和矩阵尺寸，"
                    "调整固定秩或 I、J 后再测。"
                )
    print(f"结果已写入: {output_dir}")


def _row(experiment, parameter, value, repeat, I, J, tucker_ranks, tt_ranks,
         p, q, alpha, beta, m0, result):
    return {
        "experiment": experiment,
        "parameter": parameter,
        "value": value,
        "repeat": repeat + 1,
        "tensor_order": 5,
        "I": I,
        "J": J,
        "tensor_shape": "x".join(map(str, (I, I, I, I, J))),
        "tucker_ranks": str(tucker_ranks),
        "tt_ranks": str(tt_ranks),
        "p": p,
        "q": q,
        "alpha": alpha,
        "beta": beta,
        "m0": m0,
        **{key: value for key, value in result.items() if key != "call_stats"},
        "fallback_reasons": ";".join(
            f"{reason}:{count}" for reason, count in result["fallback_reasons"].items()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--I", type=int, default=40, help="size of the first four modes (default: 40)")
    parser.add_argument("--J", type=int, default=None, help="fifth-mode size (default: round(5I/6))")
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--p", type=int, default=5)
    parser.add_argument("--q", type=int, default=0)
    parser.add_argument("--tucker-rank", type=int, default=20,
                        help="阈值敏感性默认用较高目标秩，以覆盖 alpha/beta 判据")
    parser.add_argument("--tt-rank", type=int, default=18)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--quick", action="store_true", help="small smoke test only")
    parser.add_argument("--plot-only", action="store_true",
                        help="只根据已有 raw CSV 出图，不重新运行实验")
    args = parser.parse_args()
    if args.plot_only:
        make_plots(args.output)
    else:
        run(I=args.I, J=args.J, repeats=args.repeats, seed=args.seed, p=args.p, q=args.q,
            tucker_rank=args.tucker_rank, tt_rank=args.tt_rank,
            output_dir=args.output, quick=args.quick)


if __name__ == "__main__":
    main()
