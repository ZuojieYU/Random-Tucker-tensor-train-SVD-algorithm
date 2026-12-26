"""Shared runner for one Example 3 smooth tensor at a time.

The actual entry points are run_example3_tensor_c.py and
run_example3_tensor_d.py.  Keeping the runners separate makes a failed
Tensor C experiment independent from Tensor D and keeps each output folder
small and easy to inspect.
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from example1_fixed_rank_5d_revised import (
    estimate_tensor_memory_gb,
    plot_parameter_comparison_combined,
    run_single_size_experiment,
    tt_parameter_count,
    tucker_tt_parameter_count,
)


def _write_csv(kind, results, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    summary_path = os.path.join(output_dir, f"tensor_{kind.lower()}_summary.csv")
    with open(summary_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "N", "method", "p", "q", "cpu_median_s", "cpu_std_s",
            "cpu_q25_s", "cpu_q75_s", "relative_frobenius_error",
            "error_std", "error_q25", "error_q75", "format",
            "parameter_count", "t3_parameter_count", "tt_parameter_count",
            "tt_rank_vector", "parameter_gap",
            "t3_variant", "n_random_steps", "n_fallback",
        ])
        for item in results:
            dims = item["shape"]
            t3_n = tuple(item["tucker_ranks"])
            t3_r = tuple(item["tt_ranks"])
            tt_r = tuple(item["tt_baseline_ranks"])
            t3_parameters = sum(dims[i] * t3_n[i] for i in range(5))
            t3_parameters += sum(
                (1 if i == 0 else t3_r[i - 1]) * t3_n[i]
                * (1 if i == 4 else t3_r[i])
                for i in range(5)
            )
            tt_parameters = sum(
                (1 if i == 0 else tt_r[i - 1]) * dims[i]
                * (1 if i == 4 else tt_r[i])
                for i in range(5)
            )
            for row in item["rows"][:3] + item["tt_rows"]:
                name = row["name"]
                if name == "Tucker-TT":
                    fmt = "Tucker-TT"
                elif name.startswith("T3") or name == "detT3-SVD":
                    fmt = "T3"
                else:
                    fmt = "TT"
                row_ranks = tuple(row.get("rank_vector", tt_r))
                row_tt_parameters = tt_parameter_count(dims, row_ranks)
                row_tucker_tt_parameters = tucker_tt_parameter_count(
                    dims, t3_n, row_ranks
                )
                row_parameter_count = (
                    t3_parameters if fmt == "T3" else (
                        row_tucker_tt_parameters if fmt == "Tucker-TT"
                        else row_tt_parameters
                    )
                )
                row_parameter_gap = (
                    (row_parameter_count - t3_parameters) / t3_parameters
                    if t3_parameters else ""
                )
                writer.writerow([
                    item["N"], name, row.get("p"), row.get("q"),
                    row.get("time"), row.get("time_std"),
                    row.get("time_q25"), row.get("time_q75"),
                    row.get("frobenius_error"),
                    row.get("frobenius_error_std"),
                    row.get("frobenius_error_q25"),
                    row.get("frobenius_error_q75"), fmt,
                    row_parameter_count,
                    item.get("t3_parameter_count", t3_parameters),
                    item.get("tt_parameter_count", tt_parameters),
                    row_ranks,
                    row_parameter_gap,
                    row.get("t3_variant"),
                    row.get("n_random_steps"), row.get("n_fallback"),
                ])
    return summary_path


def load_results_from_csv(csv_path):
    """Load the saved summary CSV for plotting without recomputing tensors."""
    groups = defaultdict(list)
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            def number(key, default):
                value = raw.get(key, "")
                return float(value) if value not in {"", None} else default

            row = {
                "name": raw["method"],
                "t3_variant": raw.get("t3_variant", ""),
                "time": number("cpu_median_s", np.nan),
                "time_q25": number("cpu_q25_s", number("cpu_median_s", np.nan)),
                "time_q75": number("cpu_q75_s", number("cpu_median_s", np.nan)),
                "frobenius_error": number("relative_frobenius_error", np.nan),
                "frobenius_error_q25": number(
                    "error_q25", number("relative_frobenius_error", np.nan)
                ),
                "frobenius_error_q75": number(
                    "error_q75", number("relative_frobenius_error", np.nan)
                ),
            }
            groups[int(raw["N"])].append(row)

    results = []
    for N, rows in sorted(groups.items()):
        t3_rows = [
            row for row in rows
            if row["name"] == "detT3-SVD" or row["name"].startswith("T3-rSVD")
        ]
        tt_rows = [row for row in rows if row not in t3_rows]
        results.append({"N": N, "rows": t3_rows, "tt_rows": tt_rows})
    return results


def _method_label(name, results):
    if name == "detT3-SVD":
        return "Deterministic T3-SVD"
    if name.startswith("T3-rSVD"):
        variants = {
            row.get("t3_variant") for item in results for row in item["rows"]
            if row["name"] == name
        }
        if variants == {"hybrid"}:
            return f"Hybrid {name}"
        if variants == {"forced-randomized"}:
            return f"Forced-randomized {name}"
    return name


def redraw_one_kind(kind, csv_path=None, output_dir=None, display_name=None):
    """Regenerate a scaling figure from an existing summary CSV."""
    kind = kind.upper().strip()
    display_name = (display_name or {"C": "A", "D": "B"}.get(kind, kind)).upper().strip()
    if csv_path is None:
        output_dir = output_dir or f"example3_tensor_{kind.lower()}_results_5d"
        csv_path = os.path.join(output_dir, f"tensor_{kind.lower()}_summary.csv")
    else:
        output_dir = output_dir or os.path.dirname(csv_path)
    results = load_results_from_csv(csv_path)
    path = plot_one_kind_scaling(kind, results, output_dir,
                                 display_name=display_name)
    table_path = write_summary_table_tex(display_name, results, output_dir)
    print(f"Redrawn figure: {path}")
    print(f"Redrawn table: {table_path}")
    return path


def write_summary_table_tex(kind, results, output_dir,
                            selected_N=(10, 20, 30, 40),
                            p=5, q=0, p2=10, q2=1, tt_p=10, tt_q=1):
    """Write a LaTeX CPU-time/error table using the existing experiment data."""
    if not results:
        return None

    os.makedirs(output_dir, exist_ok=True)
    kind = kind.upper().strip()
    base_names = [
        "detT3-SVD",
        f"T3-rSVD (p={p},q={q})",
        f"T3-rSVD (p={p2},q={q2})",
    ]
    pstt_name = f"PSTT (p={tt_p},q={tt_q})" if tt_q else f"PSTT (p={tt_p})"
    names = base_names + [
        "TT-SVD",
        f"randTT-SVD (p={tt_p},q={tt_q})",
        pstt_name,
        "Tucker-TT",
    ]

    by_N = {}
    for item in results:
        rows = item["rows"][:3] + item["tt_rows"]
        by_N[int(item["N"])] = {row["name"]: row for row in rows}
    available_N = [int(N) for N in selected_N if int(N) in by_N]
    if not available_N:
        raise ValueError("No requested N values are available in the summary CSV")

    def fmt_time(value):
        return "--" if not np.isfinite(value) else f"{value:.3g}"

    def fmt_error(value):
        return "--" if not np.isfinite(value) else f"{value:.3e}"

    body = []
    for name in names:
        row_data = [_method_label(name, results)]
        for N in available_N:
            row = by_N[N].get(name)
            row_data.extend([
                fmt_time(np.nan if row is None else row["time"]),
                fmt_error(np.nan if row is None else row["frobenius_error"]),
            ])
        body.append(row_data)

    path = os.path.join(output_dir, f"tensor_{kind.lower()}_summary_table.tex")
    column_spec = "|l|" + "".join("cc|" for _ in available_N)
    with open(path, "w", encoding="utf-8") as stream:
        stream.write("% Generated from the experiment summary CSV.\n")
        stream.write("% Requires: \\usepackage{float}\n")
        stream.write("\\begin{table}[H]\n\\centering\n")
        stream.write(
            f"\\caption{{Tensor {kind}: CPU time and relative Frobenius error.}}\n"
        )
        stream.write(f"\\label{{tab:tensor-{kind.lower()}-summary}}\n")
        stream.write(f"\\begin{{tabular}}{{{column_spec}}}\n\\hline\n")
        stream.write("Method")
        for N in available_N:
            stream.write(f" & \\multicolumn{{2}}{{c|}}{{$I={N}$}}")
        stream.write(" \\\\\n\\hline\n")
        stream.write(" ")
        for _ in available_N:
            stream.write("& CPU time (s) & RE Frobenius error ")
        stream.write("\\\\\n\\hline\n")
        for row_data in body:
            stream.write(" & ".join(row_data) + " \\\\\n")
        stream.write("\\hline\n\\end{tabular}\n\\end{table}\n")
    return path


def plot_one_kind_scaling(kind, results, output_dir, p=5, q=0, p2=10, q2=1,
                          tt_p=10, tt_q=1, tt_rank=5,
                          tucker_rank=8, t3_tt_rank=8, display_name=None):
    """Plot scaling and normalized time–error comparisons."""
    if not results:
        return None
    os.makedirs(output_dir, exist_ok=True)

    kind = kind.upper()
    display_name = (display_name or kind).upper().strip()
    base_names = [
        "detT3-SVD",
        f"T3-rSVD (p={p},q={q})",
        f"T3-rSVD (p={p2},q={q2})",
    ]
    pstt_name = f"PSTT (p={tt_p},q={tt_q})" if tt_q else f"PSTT (p={tt_p})"
    baseline_names = [
        "TT-SVD",
        f"randTT-SVD (p={tt_p},q={tt_q})",
        pstt_name,
        "Tucker-TT",
    ]
    names = base_names + baseline_names
    display_labels = {name: _method_label(name, results) for name in names}
    styles = {
        name: ("-", marker)
        for name, marker in zip(base_names, ("o", "s", "^"))
    }
    styles.update({
        "TT-SVD": ("--", "D"),
        f"randTT-SVD (p={tt_p},q={tt_q})": ("--", "v"),
        pstt_name: ("--", "P"),
        "Tucker-TT": ("-.", "X"),
    })
    colors = {
        base_names[0]: "#0072B2",
        base_names[1]: "#D55E00",
        base_names[2]: "#009E73",
        "TT-SVD": "#CC79A7",
        f"randTT-SVD (p={tt_p},q={tt_q})": "#E69F00",
        pstt_name: "#56B4E9",
        "Tucker-TT": "#9467BD",
    }

    Ns = np.asarray([item["N"] for item in results], dtype=float)
    series = {
        name: {
            "time": [], "time_q25": [], "time_q75": [],
            "error": [], "error_q25": [], "error_q75": [],
        }
        for name in names
    }
    for item in results:
        for row in item["rows"][:3] + item["tt_rows"]:
            name = row["name"]
            series[name]["time"].append(row["time"])
            series[name]["time_q25"].append(row.get("time_q25", row["time"]))
            series[name]["time_q75"].append(row.get("time_q75", row["time"]))
            series[name]["error"].append(row["frobenius_error"])
            series[name]["error_q25"].append(
                row.get("frobenius_error_q25", row["frobenius_error"])
            )
            series[name]["error_q75"].append(
                row.get("frobenius_error_q75", row["frobenius_error"])
            )

    def asymmetric_error(values, q25, q75):
        values = np.asarray(values, dtype=float)
        q25 = np.asarray(q25, dtype=float)
        q75 = np.asarray(q75, dtype=float)
        return np.vstack((np.maximum(values - q25, 0.0),
                          np.maximum(q75 - values, 0.0)))

    def draw_runtime(ax, selected_names):
        for name in selected_names:
            linestyle, marker = styles[name]
            ax.errorbar(
                Ns, series[name]["time"],
                yerr=asymmetric_error(
                    series[name]["time"], series[name]["time_q25"],
                    series[name]["time_q75"]
                ),
                color=colors[name], linestyle=linestyle, marker=marker,
                linewidth=1.8, capsize=3, label=display_labels[name],
            )
        ax.set_xlabel("I")
        ax.set_ylabel("CPU time (s)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True)

    def draw_accuracy_runtime(ax):
        for name in names:
            time_values = np.asarray(series[name]["time"], dtype=float)
            error_values = np.asarray(series[name]["error"], dtype=float)
            valid = (
                np.isfinite(time_values) & (time_values > 0)
                & np.isfinite(error_values) & (error_values > 0)
            )
            if not np.any(valid):
                continue
            time_q25 = np.asarray(series[name]["time_q25"], dtype=float)[valid]
            time_q75 = np.asarray(series[name]["time_q75"], dtype=float)[valid]
            error_q25 = np.asarray(series[name]["error_q25"], dtype=float)[valid]
            error_q75 = np.asarray(series[name]["error_q75"], dtype=float)[valid]
            ax.errorbar(
                time_values[valid], error_values[valid],
                xerr=asymmetric_error(time_values[valid], time_q25, time_q75),
                yerr=asymmetric_error(error_values[valid], error_q25, error_q75),
                color=colors[name], linestyle=styles[name][0],
                marker=styles[name][1], linewidth=1.6, markersize=5,
                capsize=2.5, label=display_labels[name],
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("CPU time (s, log scale)")
        ax.set_ylabel("Relative Frobenius error (log scale)")
        ax.set_title(f"Tensor {display_name}: runtime--accuracy trade-off")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7, loc="best", ncol=1, frameon=True)

    def draw_error(ax, selected_names):
        for name in selected_names:
            linestyle, marker = styles[name]
            ax.errorbar(
                Ns, series[name]["error"],
                yerr=asymmetric_error(
                    series[name]["error"], series[name]["error_q25"],
                    series[name]["error_q75"]
                ),
                color=colors[name], linestyle=linestyle, marker=marker,
                linewidth=1.8, capsize=3, label=display_labels[name],
            )
        ax.set_xlabel("I")
        ax.set_ylabel("Relative Frobenius error")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True)

    def draw_relative_comparison(ax):
        # I=45 is the benchmark size. Use the largest available size for shorter runs.
        target = 45 if 45 in Ns else int(Ns.max())
        item = next(item for item in results if item["N"] == target)
        rows = {row["name"]: row for row in item["rows"] + item["tt_rows"]}
        reference = rows[base_names[0]]
        offsets = dict(zip(names, [
            (-10, -16), (10, -20), (10, 15), (-12, 16),
            (-12, 7), (12, -18), (10, 16),
        ]))
        ax.axvline(1, color="0.55", linestyle="--", linewidth=0.9)
        ax.axhline(1, color="0.55", linestyle="--", linewidth=0.9)
        ax.set_yscale("log")
        for name in names:
            row = rows[name]
            values = [reference["time"], row["time"], reference["frobenius_error"],
                      row["frobenius_error"]]
            if not all(np.isfinite(value) and value > 0 for value in values):
                raise ValueError(f"Invalid time or error for {name} at I={target}")
            x = values[0] / values[1]
            y = values[3] / values[2]
            highlight = name in base_names[1:]
            color = colors[name]
            ax.scatter(x, y, color=color, marker=styles[name][1],
                       s=67 if highlight else 42, edgecolors="white", linewidths=0.6,
                       zorder=4)
            dx, dy = offsets[name]
            label = "detT3-SVD" if name == base_names[0] else display_labels[name]
            if name in baseline_names:
                label = label.split(" (")[0]
            elif highlight:
                label = label.replace(" (", "\n(", 1)
            ax.annotate(
                label, (x, y), xytext=(dx, dy), textcoords="offset points",
                ha="right" if dx < 0 else "left", va="center",
                fontsize=7.5, fontweight="bold" if highlight else "normal",
                color=color if highlight else "0.19",
                arrowprops={"arrowstyle": "-", "color": color, "linewidth": 0.7},
                zorder=5,
            )
        ax.margins(x=0.12, y=0.20)
        ax.set_xlim(left=0)
        ax.set_xlabel(r"Speedup vs. detT3-SVD, $t_{\mathrm{det}}/t_{\mathrm{method}}$ (higher is better)")
        ax.set_ylabel(r"Error ratio, $e_{\mathrm{method}}/e_{\mathrm{det}}$ (lower is better)")
        ax.set_title(f"Tensor {display_name}: relative performance at $I={target}$")
        ax.grid(True, alpha=0.25)

    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5), sharex=False)
    draw_runtime(axes[0, 0], names)
    axes[0, 0].set_title(f"Tensor {display_name}: CPU time (all methods)")

    draw_accuracy_runtime(axes[0, 1])

    draw_error(axes[1, 0], names)
    axes[1, 0].set_title(f"Tensor {display_name}: relative Frobenius error")

    draw_relative_comparison(axes[1, 1])

    fig.tight_layout()
    path = os.path.join(output_dir, f"tensor_{kind.lower()}_all_methods_scaling.png")
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path


def run_one_kind(
    kind,
    size_list=tuple(range(10, 46, 5)),
    tucker_rank=8,
    tt_rank=8,
    p=5,
    q=0,
    p2=10,
    q2=1,
    tt_baseline_rank="budget",
    tt_p=10,
    tt_q=1,
    repeats=10,
    warmup_runs=1,
    random_seed=2026,
    max_memory_gb=8.0,
    output_dir=None,
    parameter_sensitivity=True,
):
    """Run exactly one smooth tensor with a parameter-matched TT baseline."""
    kind = kind.upper().strip()
    if kind not in {"C", "D"}:
        raise ValueError("kind must be 'C' or 'D'")
    display_name = {"C": "A", "D": "B"}[kind]
    if output_dir is None:
        output_dir = f"example3_tensor_{kind.lower()}_results_5d"
    os.makedirs(output_dir, exist_ok=True)

    results = []
    comparison_specs = (
        [(5, 0), (5, 1), (5, 2), (5, 3), (10, 1), (15, 1)]
        if parameter_sensitivity else []
    )
    print(
        f"Tensor {kind}: T3 Tucker rank={tucker_rank}, T3 TT rank={tt_rank}; "
        f"pure TT/Tucker-TT setting={tt_baseline_rank}"
    )
    for N in size_list:
        if estimate_tensor_memory_gb(N, np.float64) > max_memory_gb:
            print(f"Skip Tensor {kind}, N={N}: dense tensor exceeds memory limit")
            continue
        result = run_single_size_experiment(
            kind=display_name, N=N,
            tucker_rank=tucker_rank, tt_rank=tt_rank,
            p=p, q=q, p2=p2, q2=q2,
            random_seed=random_seed, repeats=repeats,
            small_matrix_size=128,
            primary_fallback_ratios=(1.5 if q == 0 else 2.0,
                                     1.5 if q2 == 0 else 2.0),
            comparison_specs=comparison_specs,
            # Only the separate p/q sensitivity runs force randomization.
            comparison_force_randomized=True,
            tt_baseline_rank=tt_baseline_rank, tt_p=tt_p, tt_q=tt_q,
            warmup_runs=warmup_runs,
        )
        for row in result["rows"][1:3]:
            row["t3_variant"] = "hybrid"
        if result.get("parameter_match"):
            print(
                f"N={N}: budget-matched TT rank="
                f"{result['tt_baseline_rank_scalar']}"
            )
        results.append(result)

    csv_path = _write_csv(kind, results, output_dir)
    figure_path = plot_one_kind_scaling(
        kind, results, output_dir, p, q, p2, q2, tt_p, tt_q,
        tt_baseline_rank, tucker_rank, tt_rank, display_name=display_name,
    )
    if parameter_sensitivity and results:
        plot_parameter_comparison_combined(display_name, results, output_dir)
    table_path = write_summary_table_tex(
        display_name, results, output_dir, p=p, q=q, p2=p2, q2=q2,
        tt_p=tt_p, tt_q=tt_q,
    )
    print(f"Tensor {kind} results: {output_dir}")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved figure: {figure_path}")
    print(f"Saved table: {table_path}")
    return results
