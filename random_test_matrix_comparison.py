"""
Compare the four Section-5.6 random matrices along the original rank sweeps.

The tensor, rank configurations, repetition count, and random seed follow
``low_rucker_rank_sweep.py``. Only the randomized test matrix is changed:
Gaussian, Uniform, KR-Gaussian, and KR-Uniform.

The comparison uses forced-rSVD so every requested matrix type is used in
every randomized SVD step. Results are written to a separate directory; the
original rank-sweep data and figures are not overwritten.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import io
import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dense_t3svd_fixed import dense_t3svd_randomized
from low_rucker_rank_sweep import (
    construct_tucker_tensor,
    make_tt_sweep_configs,
    make_tucker_sweep_configs,
)
from reconstruct_t3 import reconstruct_t3


MATRIX_SPECS = (
    ("Gaussian", "gaussian"),
    ("Uniform", "uniform"),
    ("KR-Gaussian", "kr_gaussian"),
    ("KR-Uniform", "kr_uniform"),
)

# Both randomized parameter settings from the original experiment.
P_Q_SPECS = ((5, 0), (10, 1))


def relative_frobenius_error(U, G, T: np.ndarray) -> float:
    T_hat = reconstruct_t3(U, G)
    denominator = max(float(np.linalg.norm(T.ravel())), 1e-30)
    return float(np.linalg.norm((T - T_hat).ravel()) / denominator)


def run_one(
    T: np.ndarray,
    tucker_ranks: tuple[int, ...],
    tt_ranks: tuple[int, ...],
    matrix_type: str,
    p: int,
    q: int,
    repeats: int,
    seed: int,
) -> dict:
    """Run one configuration with paired seeds and quiet timing.

    The same seed schedule is used for every matrix type at a fixed rank
    configuration.  This makes the comparison paired rather than allowing
    the matrix type to receive a different random realization.  The solver's
    diagnostic printing is also excluded from the timed region.
    """
    times = []
    errors = []

    for repeat in range(repeats):
        gc.collect()
        rng = np.random.default_rng(seed + 1009 * repeat)
        start = time.perf_counter()

        # dense_t3svd_randomized prints the shape of every intermediate
        # matrix.  Redirecting that output prevents console I/O from making
        # the timing curves artificially irregular.
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(
            io.StringIO()
        ):
            U, G = dense_t3svd_randomized(
                T,
                tucker_ranks,
                tt_ranks,
                p=p,
                q=q,
                return_time=False,
                return_diagnostics=False,
                reorthogonalize=True,
                on_fallback="raise",
                fallback_rank_ratio=None,
                small_matrix_size=0,
                matrix_type=matrix_type,
                random_state=rng,
            )

        times.append(time.perf_counter() - start)
        errors.append(relative_frobenius_error(U, G, T))
        del U, G

    return {
        "matrix_type": matrix_type,
        "p": p,
        "q": q,
        "repeats": len(times),
        "cpu_time_median": float(np.median(times)),
        "cpu_time_q25": float(np.percentile(times, 25)),
        "cpu_time_q75": float(np.percentile(times, 75)),
        "relative_frobenius_error_median": float(np.median(errors)),
        "relative_frobenius_error_std": (
            float(np.std(errors, ddof=1)) if len(errors) > 1 else 0.0
        ),
        "status": "ok",
        "error_message": "",
    }


def _valid_rows(rows, experiment, matrix_type, p, q):
    return sorted(
        [
            row
            for row in rows
            if row["experiment"] == experiment
            and row["matrix_type"] == matrix_type
            and int(row["p"]) == p
            and int(row["q"]) == q
            and row["status"] == "ok"
        ],
        key=lambda row: int(row["rank_index"]),
    )


def plot_rank_sweep(rows: list[dict], output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    colors = {
        "gaussian": "#1f77b4",
        "uniform": "#ff7f0e",
        "kr_gaussian": "#2ca02c",
        "kr_uniform": "#d62728",
    }
    labels = {matrix_type: label for label, matrix_type in MATRIX_SPECS}
    styles = {
        "gaussian": {"linestyle": "-", "marker": "o"},
        "uniform": {"linestyle": "--", "marker": "s"},
        "kr_gaussian": {"linestyle": "-.", "marker": "^"},
        "kr_uniform": {"linestyle": ":", "marker": "D"},
    }

    def draw_error_inset(ax, data_by_type, rank_labels=None):
        """Add a linear-scale inset for the overlapping, non-exact errors."""
        if not data_by_type:
            return

        # The last point is usually the full-rank, roundoff-level result.
        # Exclude it so that the inset resolves the meaningful truncation
        # errors instead of being compressed by the 1e-14 point.
        first_data = next(iter(data_by_type.values()))
        zoom_count = max(3, len(first_data) - 1)
        zoom_count = min(zoom_count, len(first_data))
        zoom_values = []
        for data in data_by_type.values():
            zoom_values.extend(
                float(row["relative_frobenius_error_median"])
                for row in data[:zoom_count]
            )
        zoom_values = np.asarray(zoom_values, dtype=float)
        zoom_values = zoom_values[np.isfinite(zoom_values) & (zoom_values > 0)]
        if zoom_values.size == 0:
            return

        ymin = float(np.min(zoom_values))
        ymax = float(np.max(zoom_values))
        spread = max(ymax - ymin, 0.01 * max(abs(ymax), 1.0))
        inset_ymin = max(0.0, ymin - 0.18 * spread)
        inset_ymax = ymax + 0.18 * spread

        inset = inset_axes(
            ax,
            width="42%",
            height="42%",
            loc="lower left",
            borderpad=1.0,
            bbox_to_anchor=(0.12, 0.02, 0.86, 0.90),
            bbox_transform=ax.transAxes,
        )
        inset.set_facecolor("white")
        inset.set_zorder(10)
        offsets = np.linspace(-0.12, 0.12, len(MATRIX_SPECS))
        for style_index, (_, matrix_type) in enumerate(MATRIX_SPECS):
            data = data_by_type.get(matrix_type)
            if not data:
                continue
            base_x = (
                np.arange(zoom_count)
                if rank_labels is not None
                else np.asarray(
                    [int(row["rank_value"]) for row in data[:zoom_count]],
                    dtype=float,
                )
            )
            x = base_x + offsets[style_index]
            e = [
                float(row["relative_frobenius_error_median"])
                for row in data[:zoom_count]
            ]
            style = styles[matrix_type]
            inset.plot(
                x,
                e,
                color=colors[matrix_type],
                linewidth=0.9,
                markersize=4.0,
                alpha=0.9,
                linestyle=style["linestyle"],
                marker=style["marker"],
            )

        if rank_labels is not None:
            inset.set_xlim(-0.35, zoom_count - 0.65)
            inset.set_xticks(np.arange(zoom_count))
        else:
            inset.set_xlim(float(np.min(base_x)) - 0.35,
                           float(np.max(base_x)) + 0.35)
            inset.set_xticks(base_x)
        # The main axis already contains the rank labels.  Hiding the inset's
        # x tick text prevents the two sets of labels from colliding.
        inset.tick_params(
            axis="x",
            which="both",
            bottom=False,
            top=False,
            labelbottom=False,
            labeltop=False,
        )
        inset.set_ylim(inset_ymin, inset_ymax)
        inset.tick_params(axis="both", labelsize=7)
        inset.grid(True, alpha=0.25, linestyle="--")
        inset.set_title("zoomed error (first rank points)", fontsize=8, pad=2)

    for p, q in P_Q_SPECS:
        suffix = f"p{p}_q{q}"

        # Tucker-rank sweep: x-axis is the target Tucker rank n.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        tucker_data = {}
        for _, matrix_type in MATRIX_SPECS:
            data = _valid_rows(rows, "tucker_rank_sweep", matrix_type, p, q)
            if not data:
                continue
            tucker_data[matrix_type] = data
            x = [int(row["rank_value"]) for row in data]
            t = np.asarray([float(row["cpu_time_median"]) for row in data])
            q25 = np.asarray([float(row["cpu_time_q25"]) for row in data])
            q75 = np.asarray([float(row["cpu_time_q75"]) for row in data])
            e = np.asarray(
                [float(row["relative_frobenius_error_median"]) for row in data]
            )
            es = np.asarray(
                [float(row["relative_frobenius_error_std"]) for row in data]
            )
            color = colors[matrix_type]
            style = styles[matrix_type]
            axes[0].plot(
                x, t, color=color, label=labels[matrix_type], **style
            )
            axes[0].fill_between(x, q25, q75, color=color, alpha=0.15)
            axes[1].plot(
                x,
                e,
                color=color,
                label=labels[matrix_type],
                linewidth=1.4,
                markersize=5.5,
                alpha=0.9,
                **style,
            )

        axes[0].set_title(f"Tucker-rank sweep: CPU time ($p={p},q={q}$)")
        axes[0].set_xlabel("Target Tucker rank n")
        axes[0].set_ylabel("CPU time (s)")
        axes[1].set_title(f"Tucker-rank sweep: relative error ($p={p},q={q}$)")
        axes[1].set_xlabel("Target Tucker rank n")
        axes[1].set_ylabel("Relative Frobenius error")
        axes[1].set_yscale("log")
        draw_error_inset(axes[1], tucker_data)
        for axis in axes:
            axis.grid(True, alpha=0.3, linestyle="--")
            axis.legend(fontsize=8)
        fig.suptitle(
            "Random test matrices on the controlled Tucker-rank sweep\n"
            "TT-rank request fixed at the largest configuration"
        )
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.16,
                            top=0.80, wspace=0.22)
        fig.savefig(
            os.path.join(output_dir, f"tucker_rank_sweep_{suffix}.png"),
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)

        # TT-rank sweep: use categorical labels to show the actual TT ranks.
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
        rank_labels = None
        tt_data = {}
        for _, matrix_type in MATRIX_SPECS:
            data = _valid_rows(rows, "tt_rank_sweep", matrix_type, p, q)
            if not data:
                continue
            tt_data[matrix_type] = data
            x = np.arange(len(data))
            rank_labels = [row["rank_label"] for row in data]
            t = np.asarray([float(row["cpu_time_median"]) for row in data])
            q25 = np.asarray([float(row["cpu_time_q25"]) for row in data])
            q75 = np.asarray([float(row["cpu_time_q75"]) for row in data])
            e = np.asarray(
                [float(row["relative_frobenius_error_median"]) for row in data]
            )
            es = np.asarray(
                [float(row["relative_frobenius_error_std"]) for row in data]
            )
            color = colors[matrix_type]
            style = styles[matrix_type]
            axes[0].plot(
                x, t, color=color, label=labels[matrix_type], **style
            )
            axes[0].fill_between(x, q25, q75, color=color, alpha=0.15)
            axes[1].plot(
                x,
                e,
                color=color,
                label=labels[matrix_type],
                linewidth=1.4,
                markersize=5.5,
                alpha=0.9,
                **style,
            )

        axes[0].set_title(f"TT-rank sweep: CPU time ($p={p},q={q}$)")
        axes[0].set_xlabel("TT ranks")
        axes[0].set_ylabel("CPU time (s)")
        axes[1].set_title(f"TT-rank sweep: relative error ($p={p},q={q}$)")
        axes[1].set_xlabel("TT ranks")
        axes[1].set_ylabel("Relative Frobenius error")
        axes[1].set_yscale("log")
        draw_error_inset(axes[1], tt_data, rank_labels=rank_labels)
        if rank_labels is not None:
            axes[0].set_xticks(range(len(rank_labels)), rank_labels, rotation=25)
            axes[1].set_xticks(range(len(rank_labels)), rank_labels, rotation=25)
        for axis in axes:
            axis.grid(True, alpha=0.3, linestyle="--")
            axis.legend(fontsize=8)
        fig.suptitle("Random test matrices on the controlled TT-rank sweep")
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.20,
                            top=0.84, wspace=0.22)
        fig.savefig(
            os.path.join(output_dir, f"tt_rank_sweep_{suffix}.png"),
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)


def run_experiment(
    N: int = 100,
    true_tucker_rank: int = 10,
    seed: int = 2026,
    repeats: int = 7,
    tucker_values: tuple[int, ...] = (2, 4, 6, 8, 10),
    tt_tucker_rank: int = 10,
    output_dir: str = "random_test_matrix_sweep_results",
    original_coupled_tucker_sweep: bool = False,
) -> list[dict]:
    """Run controlled rank sweeps for the four random test matrices.

    Set ``original_coupled_tucker_sweep=True`` to reproduce the earlier
    experiment in which the TT-rank request changes together with the Tucker
    rank.  The controlled sweep is the default because it separates the two
    effects.
    """
    os.makedirs(output_dir, exist_ok=True)
    T = construct_tucker_tensor(N, true_tucker_rank, seed, noise_level=0.0)

    if original_coupled_tucker_sweep:
        tucker_configs = make_tucker_sweep_configs(tucker_values)
    else:
        # Do not change the TT target rank together with the Tucker rank.
        # The solver clips the requested TT rank when the current Tucker
        # core is too small, so the only intentional sweep variable is the
        # Tucker rank.
        fixed_tt_ranks = make_tt_sweep_configs(tt_tucker_rank)[-1][1]
        tucker_configs = [
            (tuple(int(v) for v in (n,) * 4), fixed_tt_ranks)
            for n in tucker_values
        ]
    configs = {
        "tucker_rank_sweep": tucker_configs,
        "tt_rank_sweep": make_tt_sweep_configs(tt_tucker_rank),
    }

    rows = []
    config_index = 0
    for experiment_index, (experiment, sweep_configs) in enumerate(configs.items()):
        for rank_index, (tucker_ranks, tt_ranks) in enumerate(sweep_configs):
            if experiment == "tucker_rank_sweep":
                rank_value = int(tucker_ranks[0])
                rank_label = str(rank_value)
            else:
                rank_value = rank_index
                rank_label = "(" + ",".join(str(v) for v in tt_ranks) + ")"

            for p, q in P_Q_SPECS:
                for label, matrix_type in MATRIX_SPECS:
                    config_index += 1
                    # One seed per rank/p/q configuration, shared by all
                    # matrix types.  This is a paired comparison.
                    config_seed = (
                        seed
                        + 100000 * experiment_index
                        + 1000 * rank_index
                        + 100 * p
                        + q
                    )
                    print(
                        f"[{config_index}] {experiment}, {label}, "
                        f"p={p}, q={q}, rank={rank_label}"
                    )
                    try:
                        row = run_one(
                            T,
                            tuple(int(v) for v in tucker_ranks),
                            tuple(int(v) for v in tt_ranks),
                            matrix_type,
                            p,
                            q,
                            repeats,
                            config_seed,
                        )
                    except Exception as exc:
                        row = {
                            "matrix_type": matrix_type,
                            "p": p,
                            "q": q,
                            "repeats": 0,
                            "cpu_time_median": float("nan"),
                            "cpu_time_q25": float("nan"),
                            "cpu_time_q75": float("nan"),
                            "relative_frobenius_error_median": float("nan"),
                            "relative_frobenius_error_std": float("nan"),
                            "status": "failed",
                            "error_message": f"{type(exc).__name__}: {exc}",
                        }

                    row.update(
                        {
                            "experiment": experiment,
                            "rank_index": rank_index,
                            "rank_value": rank_value,
                            "rank_label": rank_label,
                            "N": N,
                            "true_tucker_rank": true_tucker_rank,
                            "tucker_ranks": json.dumps(list(tucker_ranks)),
                            "tt_ranks": json.dumps(list(tt_ranks)),
                            "seed": config_seed,
                        }
                    )
                    rows.append(row)

                    if row["status"] == "ok":
                        print(
                            f"    time={row['cpu_time_median']:.4f} s, "
                            f"error={row['relative_frobenius_error_median']:.4e}"
                        )
                    else:
                        print(f"    FAILED: {row['error_message']}")

    csv_path = os.path.join(output_dir, "random_test_matrix_sweep.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    plot_rank_sweep(rows, output_dir)
    print(f"CSV saved to: {os.path.abspath(csv_path)}")
    print(f"Figures saved to: {os.path.abspath(output_dir)}")
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--N", type=int, default=100)
    parser.add_argument(
        "--repeats",
        type=int,
        default=7,
        help="Measured repetitions per configuration; 10 is recommended for final figures.",
    )
    parser.add_argument(
        "--output-dir", default="random_test_matrix_sweep_results"
    )
    parser.add_argument(
        "--csv",
        default=None,
        help="CSV file to use with --plot-only; defaults to output-dir/random_test_matrix_sweep.csv.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figures from an existing CSV without rerunning the experiment.",
    )
    parser.add_argument(
        "--original-coupled-tucker-sweep",
        action="store_true",
        help="Reproduce the earlier Tucker sweep where TT ranks vary with n.",
    )
    args = parser.parse_args()

    if args.plot_only:
        csv_path = args.csv or os.path.join(
            args.output_dir, "random_test_matrix_sweep.csv"
        )
        with open(csv_path, newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        plot_rank_sweep(rows, args.output_dir)
        print(f"Figures regenerated from: {os.path.abspath(csv_path)}")
        print(f"Figures saved to: {os.path.abspath(args.output_dir)}")
        return

    run_experiment(
        N=args.N,
        repeats=args.repeats,
        output_dir=args.output_dir,
        original_coupled_tucker_sweep=args.original_coupled_tucker_sweep,
    )


if __name__ == "__main__":
    main()
