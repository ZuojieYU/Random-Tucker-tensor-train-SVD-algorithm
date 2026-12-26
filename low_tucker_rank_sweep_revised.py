"""Sweep Tucker and TT ranks for noisy low-rank Tucker tensors.

The experiment compares deterministic and randomized T3 methods under
multiple noise levels and records runtime, reconstruction error, and
fallback statistics.
"""

from __future__ import annotations

import csv
import gc
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dense_t3svd_fixed  import (
    dense_t3svd_deterministic,
    dense_t3svd_randomized,
)
from reconstruct_t3 import reconstruct_t3


@dataclass(frozen=True)
class MethodSpec:
    name: str
    kind: str
    p: int = 0
    q: int = 0
    mode: str = "hybrid"


METHODS = (
    MethodSpec("det", "det", mode="det"),
    MethodSpec("hybrid_rsvd_p5_q0", "rand", p=5, q=0, mode="hybrid"),
    MethodSpec("hybrid_rsvd_p10_q1", "rand", p=10, q=1, mode="hybrid"),
    MethodSpec("forced_rsvd_p5_q0", "rand", p=5, q=0, mode="forced"),
    MethodSpec("forced_rsvd_p10_q1", "rand", p=10, q=1, mode="forced"),
)


# ---------------------------------------------------------------------------
# 数据构造
# ---------------------------------------------------------------------------


def mode_product(T: np.ndarray, M: np.ndarray, mode: int) -> np.ndarray:
    """计算 Y = T ×_mode M。"""
    T = np.asarray(T)
    M = np.asarray(M)
    if T.ndim == 0:
        raise ValueError("T 必须至少为一阶张量。")
    if mode < 0 or mode >= T.ndim:
        raise ValueError(f"mode={mode} 超出范围。")
    if M.ndim != 2 or M.shape[1] != T.shape[mode]:
        raise ValueError(
            f"M.shape={M.shape} 与 T.shape[{mode}]={T.shape[mode]} 不匹配。"
        )

    order = [mode] + [i for i in range(T.ndim) if i != mode]
    T_perm = np.transpose(T, order)
    T_mat = T_perm.reshape(T.shape[mode], -1)
    Y_mat = M @ T_mat
    new_shape = [M.shape[0]] + [T.shape[i] for i in range(T.ndim) if i != mode]
    Y_perm = Y_mat.reshape(new_shape)

    inverse = [0] * T.ndim
    for new_axis, old_axis in enumerate(order):
        inverse[old_axis] = new_axis
    return np.transpose(Y_perm, inverse)


def construct_tucker_tensor(
    N: int,
    true_tucker_rank: int,
    seed: int,
    noise_level: float = 0.0,
) -> np.ndarray:
    """构造固定真实 Tucker 秩的四阶张量。"""
    if N <= 0 or true_tucker_rank <= 0:
        raise ValueError("N 和 true_tucker_rank 必须为正整数。")
    if true_tucker_rank > N:
        raise ValueError("true_tucker_rank 不能大于 N。")
    if noise_level < 0:
        raise ValueError("noise_level 必须非负。")

    rng = np.random.default_rng(seed)
    d = 4
    r = true_tucker_rank
    core = rng.standard_normal((r,) * d)

    factors = []
    for _ in range(d):
        A = rng.standard_normal((N, r))
        Q, _ = np.linalg.qr(A, mode="reduced")
        factors.append(Q)

    T = core
    for mode, factor in enumerate(factors):
        T = mode_product(T, factor, mode)

    if noise_level > 0:
        noise = rng.standard_normal(T.shape)
        scale = max(np.linalg.norm(T.ravel()), 1e-30)
        noise *= noise_level * scale / max(np.linalg.norm(noise.ravel()), 1e-30)
        T = T + noise

    return np.asarray(T)


# ---------------------------------------------------------------------------
# 秩配置
# ---------------------------------------------------------------------------


def tt_upper_bounds(tucker_ranks: Sequence[int]) -> tuple[int, ...]:
    """返回 Tucker 核心各 TT 内部秩的理论上界。"""
    n = tuple(int(v) for v in tucker_ranks)
    if len(n) < 2 or any(v <= 0 for v in n):
        raise ValueError("tucker_ranks 必须包含至少两个正整数。")
    return tuple(
        min(int(np.prod(n[:i])), int(np.prod(n[i:])))
        for i in range(1, len(n))
    )


def tt_ranks_from_ratio(
    tucker_ranks: Sequence[int],
    alpha: float = 0.6,
    middle_alpha: float = 0.36,
) -> tuple[int, ...]:
    """按照各 TT 理论上界比例生成合法 TT 秩。"""
    if alpha <= 0 or middle_alpha <= 0:
        raise ValueError("秩比例必须为正数。")
    bounds = tt_upper_bounds(tucker_ranks)
    if len(bounds) == 3:
        ratios = (alpha, middle_alpha, alpha)
    else:
        ratios = tuple(alpha for _ in bounds)
    return tuple(max(1, min(bound, int(round(ratio * bound))))
                   for bound, ratio in zip(bounds, ratios))


def make_tucker_sweep_configs(
    values: Iterable[int],
    alpha: float = 0.6,
    middle_alpha: float = 0.36,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    configs = []
    for value in values:
        n = (int(value),) * 4
        configs.append((n, tt_ranks_from_ratio(n, alpha, middle_alpha)))
    return configs


def make_tt_sweep_configs(
    tucker_rank: int = 10,
) -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    n = (int(tucker_rank),) * 4
    bounds = tt_upper_bounds(n)
    requested = (
        (2, 4, 2),
        (4, 16, 4),
        (6, 36, 6),
        (8, 64, 8),
        (10, 100, 10),
    )
    configs = []
    for ranks in requested:
        clipped = tuple(min(int(r), bound) for r, bound in zip(ranks, bounds))
        configs.append((n, clipped))
    return configs


def tt_parameter_count(
    tensor_shape: Sequence[int],
    tucker_ranks: Sequence[int],
    tt_ranks: Sequence[int],
) -> int:
    """估算 Tucker 因子与 TT 核心的参数数量。"""
    d = len(tensor_shape)
    n = tuple(int(v) for v in tucker_ranks)
    r = (1,) + tuple(int(v) for v in tt_ranks) + (1,)
    factor_params = sum(int(tensor_shape[i]) * n[i] for i in range(d))
    core_params = sum(r[i] * n[i] * r[i + 1] for i in range(d))
    return factor_params + core_params


# ---------------------------------------------------------------------------
# 单次实验
# ---------------------------------------------------------------------------


def relative_frobenius_error(U, G, T: np.ndarray) -> float:
    T_hat = reconstruct_t3(U, G)
    if T_hat.shape != T.shape:
        raise RuntimeError(
            f"重建形状 {T_hat.shape} 与输入形状 {T.shape} 不一致。"
        )
    denominator = max(float(np.linalg.norm(T.ravel())), 1e-30)
    return float(np.linalg.norm((T - T_hat).ravel()) / denominator)


def count_randomized_steps(stats: list[dict]) -> tuple[int, int, int]:
    total = len(stats)
    fallback = sum(bool(item.get("fallback", False)) for item in stats)
    return total - fallback, fallback, total


def run_one(
    T: np.ndarray,
    tucker_ranks: tuple[int, ...],
    tt_ranks: tuple[int, ...],
    method: MethodSpec,
    repeats: int,
    seed: int,
    reorthogonalize: bool,
    fallback_rank_ratio,
    small_matrix_size: int,
) -> dict:
    times = []
    errors = []
    used = fallback = total = 0
    error_message = ""

    for repeat in range(repeats):
        gc.collect()
        if method.kind == "rand":
            np.random.seed(seed + 1009 * repeat)

        try:
            t0 = time.perf_counter()
            if method.kind == "det":
                U, G, time_info = dense_t3svd_deterministic(
                    T, tucker_ranks, tt_ranks, return_time=True
                )
                stats = []
                elapsed = float(time_info["total"])
            else:
                U, G, time_info, diagnostics = dense_t3svd_randomized(
                    T,
                    tucker_ranks,
                    tt_ranks,
                    p=method.p,
                    q=method.q,
                    return_time=True,
                    return_diagnostics=True,
                    reorthogonalize=reorthogonalize,
                    on_fallback="ignore",
                    fallback_rank_ratio=(
                        None if method.mode == "forced" else fallback_rank_ratio
                    ),
                    small_matrix_size=(
                        0 if method.mode == "forced" else small_matrix_size
                    ),
                )
                stats = diagnostics.get("randomized_fallbacks", [])
                elapsed = float(time_info["total"])

            # time_info 是算法内部时间；t0 只作为异常情况下的兜底。
            if not np.isfinite(elapsed) or elapsed < 0:
                elapsed = time.perf_counter() - t0
            error = relative_frobenius_error(U, G, T)
            times.append(elapsed)
            errors.append(error)

            used_i, fallback_i, total_i = count_randomized_steps(stats)
            used += used_i
            fallback += fallback_i
            total += total_i
            del U, G
        except Exception as exc:  # 保留失败配置，方便定位问题
            error_message = f"{type(exc).__name__}: {exc}"
            break

    if times:
        median_time = float(np.median(times))
        median_error = float(np.median(errors))
        q25, q75 = np.percentile(times, [25, 75]) if len(times) > 1 else (times[0], times[0])
        result_status = "ok"
    else:
        median_time = median_error = float("nan")
        q25 = q75 = float("nan")
        result_status = "failed"

    return {
        "method": method.name,
        "mode": method.mode,
        "p": method.p,
        "q": method.q,
        "repeats": len(times),
        "cpu_time_median": median_time,
        "cpu_time_q25": float(q25),
        "cpu_time_q75": float(q75),
        "frobenius_error_median": median_error,
        "randomized_used": used,
        "randomized_fallback": fallback,
        "randomized_total": total,
        "randomized_used_fraction": (
            float(used / total) if total else float("nan")
        ),
        "status": result_status,
        "error_message": error_message,
    }


# ---------------------------------------------------------------------------
# 扫描与保存
# ---------------------------------------------------------------------------


def plot_sweep_results(rows: list[dict], output_dir: str) -> None:
    """绘制 Tucker 秩和 TT 秩扫描的时间、误差及随机化比例。"""
    if not rows:
        return

    noise_values = sorted({float(row["noise_level"]) for row in rows})
    noise_text = ", ".join(f"noise={value:g}" for value in noise_values)

    def finite_rows(group: str, method: str):
        return [
            row for row in rows
            if row["experiment"] == group
            and row["method"] == method
            and row["status"] == "ok"
            and np.isfinite(row["cpu_time_median"])
            and np.isfinite(row["frobenius_error_median"])
        ]

    colors = {
        "det": "#2ca02c",
        "hybrid_rsvd_p5_q0": "#1f77b4",
        "hybrid_rsvd_p10_q1": "#d62728",
        "forced_rsvd_p5_q0": "#9467bd",
        "forced_rsvd_p10_q1": "#8c564b",
    }
    labels = {
        "det": "det SVD",
        "hybrid_rsvd_p5_q0": "hybrid rSVD (p=5,q=0)",
        "hybrid_rsvd_p10_q1": "hybrid rSVD (p=10,q=1)",
        "forced_rsvd_p5_q0": "forced rSVD (p=5,q=0)",
        "forced_rsvd_p10_q1": "forced rSVD (p=10,q=1)",
    }

    # Tucker 秩扫描：横轴使用 Tucker 秩 n。
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for method in colors:
        data = finite_rows("tucker_rank_sweep", method)
        if not data:
            continue
        x = [json.loads(row["tucker_ranks"])[0] for row in data]
        axes[0].plot(x, [row["cpu_time_median"] for row in data], "o-", label=labels[method], color=colors[method])
        axes[1].plot(x, [row["frobenius_error_median"] for row in data], "o-", label=labels[method], color=colors[method])
        if method != "det":
            axes[2].plot(x, [row["randomized_used_fraction"] for row in data], "o-", label=labels[method], color=colors[method])
    axes[0].set_title("Tucker 秩对 CPU time 的影响")
    axes[0].set_xlabel("Tucker rank n")
    axes[0].set_ylabel("CPU time (s)")
    axes[1].set_title("Tucker 秩对近似误差的影响")
    axes[1].set_xlabel("Tucker rank n")
    axes[1].set_ylabel("Relative Frobenius error")
    axes[1].set_yscale("log")
    axes[2].set_title("Tucker 秩扫描中的随机化比例")
    axes[2].set_xlabel("Tucker rank n")
    axes[2].set_ylabel("Randomized steps fraction")
    axes[2].set_ylim(-0.05, 1.05)
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    fig.suptitle(f"Tucker rank sweep ({noise_text})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "tucker_rank_sweep.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)

    # TT 秩扫描：横轴使用 TT 表示的参数量，避免把三个 TT 秩压成一个不具意义的平均值。
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
    for method in colors:
        data = finite_rows("tt_rank_sweep", method)
        if not data:
            continue
        x = [row["tt_parameter_count"] for row in data]
        axes[0].plot(x, [row["cpu_time_median"] for row in data], "o-", label=labels[method], color=colors[method])
        axes[1].plot(x, [row["frobenius_error_median"] for row in data], "o-", label=labels[method], color=colors[method])
        if method != "det":
            axes[2].plot(x, [row["randomized_used_fraction"] for row in data], "o-", label=labels[method], color=colors[method])
    axes[0].set_title("TT 秩对 CPU time 的影响")
    axes[0].set_xlabel("TT/Tucker representation parameter count")
    axes[0].set_ylabel("CPU time (s)")
    axes[1].set_title("TT 秩对近似误差的影响")
    axes[1].set_xlabel("TT/Tucker representation parameter count")
    axes[1].set_ylabel("Relative Frobenius error")
    axes[1].set_yscale("log")
    axes[2].set_title("TT 秩扫描中的随机化比例")
    axes[2].set_xlabel("TT/Tucker representation parameter count")
    axes[2].set_ylabel("Randomized steps fraction")
    axes[2].set_ylim(-0.05, 1.05)
    for ax in axes:
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    fig.suptitle(f"TT rank sweep ({noise_text})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "tt_rank_sweep.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)

    # 额外绘制误差-时间 Pareto 图，直观展示速度与精度折中。
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    for group, ax, title in [
        ("tucker_rank_sweep", axes[0], "Tucker rank sweep"),
        ("tt_rank_sweep", axes[1], "TT rank sweep"),
    ]:
        for method in colors:
            data = finite_rows(group, method)
            if not data:
                continue
            ax.plot(
                [row["cpu_time_median"] for row in data],
                [row["frobenius_error_median"] for row in data],
                "o-",
                label=labels[method],
                color=colors[method],
            )
        ax.set_title(title)
        ax.set_xlabel("CPU time (s)")
        ax.set_ylabel("Relative Frobenius error")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3, linestyle="--")
        ax.legend(fontsize=8)
    fig.suptitle(f"CPU time–accuracy trade-off ({noise_text})", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "time_error_tradeoff.png"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def run_sweep(
    N: int = 100,
    true_tucker_rank: int = 10,
    seed: int = 2026,
    repeats: int = 10,
    noise_level: float = 0.0,
    tucker_values: Sequence[int] = (2, 4, 6, 8, 10),
    tt_tucker_rank: int = 10,
    output_dir: str = "tucker_low_rank_sweep_results",
    reorthogonalize: bool = True,
    fallback_rank_ratio="auto",
    small_matrix_size: int = 16,
) -> list[dict]:
    if repeats <= 0:
        raise ValueError("repeats 必须为正整数。")
    if not (0 <= noise_level):
        raise ValueError("noise_level 必须非负。")

    os.makedirs(output_dir, exist_ok=True)
    T = construct_tucker_tensor(N, true_tucker_rank, seed, noise_level)
    tensor_shape = tuple(int(v) for v in T.shape)

    all_rows = []
    experiment_groups = {
        "tucker_rank_sweep": make_tucker_sweep_configs(tucker_values),
        "tt_rank_sweep": make_tt_sweep_configs(tt_tucker_rank),
    }

    for group, configs in experiment_groups.items():
        for config_index, (n, r) in enumerate(configs):
            params = tt_parameter_count(tensor_shape, n, r)
            print(f"[{group}] {config_index + 1}/{len(configs)} n={n}, r={r}")
            for method in METHODS:
                row = run_one(
                    T,
                    n,
                    r,
                    method,
                    repeats,
                    seed + config_index,
                    reorthogonalize,
                    fallback_rank_ratio,
                    small_matrix_size,
                )
                row.update(
                    {
                        "experiment": group,
                        "config_index": config_index,
                        "N": N,
                        "true_tucker_rank": true_tucker_rank,
                        "noise_level": noise_level,
                        "tucker_ranks": json.dumps(list(n)),
                        "tt_ranks": json.dumps(list(r)),
                        "tt_parameter_count": params,
                        "seed": seed,
                        "reorthogonalize": bool(reorthogonalize),
                        "fallback_rank_ratio": (
                            "disabled" if method.mode == "forced"
                            else "auto" if fallback_rank_ratio == "auto"
                            else "disabled" if fallback_rank_ratio is None
                            else float(fallback_rank_ratio)
                        ),
                        "small_matrix_size": (
                            0 if method.mode == "forced" else small_matrix_size
                        ),
                    }
                )
                all_rows.append(row)

    csv_path = os.path.join(output_dir, "rank_sweep_results.csv")
    fieldnames = list(all_rows[0].keys()) if all_rows else []
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    np.savez(
        os.path.join(output_dir, "rank_sweep_metadata.npz"),
        N=N,
        true_tucker_rank=true_tucker_rank,
        seed=seed,
        repeats=repeats,
        noise_level=noise_level,
        tucker_values=np.asarray(tuple(tucker_values), dtype=int),
        tt_tucker_rank=tt_tucker_rank,
        reorthogonalize=bool(reorthogonalize),
        small_matrix_size=small_matrix_size,
        fallback_rank_ratio=(
            fallback_rank_ratio if fallback_rank_ratio is not None else "disabled"
        ),
    )

    plot_sweep_results(all_rows, output_dir)
    print(f"图表保存到: {os.path.abspath(output_dir)}")
    return all_rows


def plot_noise_comparison(rows: list[dict], output_dir: str) -> None:
    """按噪声水平绘制跨数据集的时间和误差对比图。"""
    if not rows:
        return

    os.makedirs(output_dir, exist_ok=True)
    colors = {
        "det": "#2ca02c",
        "hybrid_rsvd_p5_q0": "#1f77b4",
        "hybrid_rsvd_p10_q1": "#d62728",
        "forced_rsvd_p5_q0": "#9467bd",
        "forced_rsvd_p10_q1": "#8c564b",
    }
    labels = {
        "det": "det",
        "hybrid_rsvd_p5_q0": "hybrid p=5,q=0",
        "hybrid_rsvd_p10_q1": "hybrid p=10,q=1",
        "forced_rsvd_p5_q0": "forced p=5,q=0",
        "forced_rsvd_p10_q1": "forced p=10,q=1",
    }
    noise_levels = sorted({float(row["noise_level"]) for row in rows})

    for group, x_key, xlabel, filename, title in (
        (
            "tucker_rank_sweep",
            "tucker_ranks",
            "Tucker rank n",
            "noise_comparison_tucker.png",
            "Noise comparison: Tucker rank sweep",
        ),
        (
            "tt_rank_sweep",
            "tt_parameter_count",
            "TT/Tucker parameter count",
            "noise_comparison_tt.png",
            "Noise comparison: TT rank sweep",
        ),
    ):
        fig, axes = plt.subplots(2, len(noise_levels), figsize=(6 * len(noise_levels), 9), squeeze=False)
        for col, noise in enumerate(noise_levels):
            subset = [
                row for row in rows
                if row["experiment"] == group
                and float(row["noise_level"]) == noise
                and row["status"] == "ok"
                and np.isfinite(row["cpu_time_median"])
                and np.isfinite(row["frobenius_error_median"])
            ]
            for method in colors:
                data = [row for row in subset if row["method"] == method]
                if not data:
                    continue
                data.sort(key=lambda row: row["config_index"])
                if x_key == "tucker_ranks":
                    x = [json.loads(row[x_key])[0] for row in data]
                else:
                    x = [row[x_key] for row in data]
                axes[0, col].plot(
                    x, [row["cpu_time_median"] for row in data], "o-",
                    color=colors[method], label=labels[method]
                )
                axes[1, col].plot(
                    x, [row["frobenius_error_median"] for row in data], "o-",
                    color=colors[method], label=labels[method]
                )
            axes[0, col].set_title(f"noise={noise:g}")
            axes[0, col].set_xlabel(xlabel)
            axes[0, col].set_ylabel("CPU time (s)")
            axes[1, col].set_xlabel(xlabel)
            axes[1, col].set_ylabel("Relative Frobenius error")
            axes[1, col].set_yscale("log")
            for row_index in range(2):
                axes[row_index, col].grid(True, alpha=0.3, linestyle="--")
                axes[row_index, col].legend(fontsize=7)
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, filename), dpi=250, bbox_inches="tight")
        plt.close(fig)


def plot_combined_noise_rank_comparison(rows: list[dict], output_dir: str) -> None:
    """Create separate paper figures for TT-rank and Tucker-rank effects.

    Each figure has two rows: runtime and relative error. Columns
    correspond to the tested noise levels. Keeping the two rank
    studies separate makes the figures easier to read in the paper.
    """
    if not rows:
        return

    os.makedirs(output_dir, exist_ok=True)
    colors = {
        "det": "#2ca02c",
        "hybrid_rsvd_p5_q0": "#1f77b4",
        "hybrid_rsvd_p10_q1": "#d62728",
        "forced_rsvd_p5_q0": "#9467bd",
        "forced_rsvd_p10_q1": "#8c564b",
    }
    labels = {
        "det": "det",
        "hybrid_rsvd_p5_q0": "hybrid (5,0)",
        "hybrid_rsvd_p10_q1": "hybrid (10,1)",
        "forced_rsvd_p5_q0": "forced (5,0)",
        "forced_rsvd_p10_q1": "forced (10,1)",
    }
    methods = tuple(colors)
    noise_levels = sorted({float(row["noise_level"]) for row in rows})
    def draw(group, x_key, x_label, filename, title, ylabel_prefix):
        fig, axes = plt.subplots(
            2, len(noise_levels),
            figsize=(6 * len(noise_levels), 8),
            squeeze=False,
        )
        for col, noise in enumerate(noise_levels):
            subset = [
                row for row in rows
                if row["experiment"] == group
                and float(row["noise_level"]) == noise
                and row["status"] == "ok"
                and np.isfinite(row["cpu_time_median"])
                and np.isfinite(row["frobenius_error_median"])
            ]
            for method in methods:
                data = sorted(
                    [row for row in subset if row["method"] == method],
                    key=lambda row: row["config_index"],
                )
                if not data:
                    continue
                if x_key == "tucker_ranks":
                    x = [json.loads(row[x_key])[0] for row in data]
                else:
                    x = [row[x_key] for row in data]
                axes[0, col].plot(
                    x, [row["cpu_time_median"] for row in data], "o-",
                    color=colors[method], label=labels[method],
                )
                axes[1, col].plot(
                    x, [row["frobenius_error_median"] for row in data], "o-",
                    color=colors[method], label=labels[method],
                )
            axes[0, col].set_title(f"noise={noise:g}")
            axes[0, col].set_xlabel(x_label)
            axes[0, col].set_ylabel(f"{ylabel_prefix}: CPU time (s)")
            axes[1, col].set_xlabel(x_label)
            axes[1, col].set_ylabel(f"{ylabel_prefix}: relative error")
            axes[1, col].set_yscale("log")
            for row_index in (0, 1):
                axes[row_index, col].grid(True, alpha=0.3, linestyle="--")
                axes[row_index, col].legend(fontsize=6)
        fig.suptitle(title, fontsize=15)
        fig.tight_layout()
        path = os.path.join(output_dir, filename)
        fig.savefig(path, dpi=250, bbox_inches="tight")
        plt.close(fig)
        print(f"综合噪声-秩图保存到: {path}")

    draw(
        "tt_rank_sweep",
        "tt_parameter_count",
        "TT/Tucker parameter count",
        "noise_tt_rank_comparison.png",
        "Noise effects on TT-rank sweep",
        "TT rank",
    )
    draw(
        "tucker_rank_sweep",
        "tucker_ranks",
        "Tucker rank n",
        "noise_tucker_rank_comparison.png",
        "Noise effects on Tucker-rank sweep",
        "Tucker rank",
    )


def plot_noise_method_overlay(rows: list[dict], output_dir: str) -> None:
    """在同一坐标轴中叠加比较所有噪声水平和所有分解方法。"""
    if not rows:
        return

    os.makedirs(output_dir, exist_ok=True)
    colors = {
        "det": "#2ca02c",
        "hybrid_rsvd_p5_q0": "#1f77b4",
        "hybrid_rsvd_p10_q1": "#d62728",
        "forced_rsvd_p5_q0": "#9467bd",
        "forced_rsvd_p10_q1": "#8c564b",
    }
    labels = {
        "det": "det SVD",
        "hybrid_rsvd_p5_q0": "hybrid rSVD (p=5,q=0)",
        "hybrid_rsvd_p10_q1": "hybrid rSVD (p=10,q=1)",
        "forced_rsvd_p5_q0": "forced rSVD (p=5,q=0)",
        "forced_rsvd_p10_q1": "forced rSVD (p=10,q=1)",
    }
    methods = tuple(colors)
    noise_levels = sorted({float(row["noise_level"]) for row in rows})
    line_styles = ("-", "--", ":", "-.")

    def valid_data(group: str, method: str, noise: float) -> list[dict]:
        data = [
            row for row in rows
            if row["experiment"] == group
            and row["method"] == method
            and float(row["noise_level"]) == noise
            and row["status"] == "ok"
            and np.isfinite(row["cpu_time_median"])
            and np.isfinite(row["frobenius_error_median"])
        ]
        return sorted(data, key=lambda row: row["config_index"])

    for group, x_key, xlabel, filename, title in (
        (
            "tucker_rank_sweep",
            "tucker_ranks",
            "Tucker rank n",
            "noise_method_comparison_tucker.png",
            "All noise levels and methods: Tucker rank sweep",
        ),
        (
            "tt_rank_sweep",
            "tt_parameter_count",
            "TT/Tucker parameter count",
            "noise_method_comparison_tt.png",
            "All noise levels and methods: TT rank sweep",
        ),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(18, 6))
        for noise_index, noise in enumerate(noise_levels):
            linestyle = line_styles[noise_index % len(line_styles)]
            for method in methods:
                data = valid_data(group, method, noise)
                if not data:
                    continue
                if x_key == "tucker_ranks":
                    x = [json.loads(row[x_key])[0] for row in data]
                else:
                    x = [row[x_key] for row in data]
                label = f"{labels[method]}, noise={noise:g}"
                axes[0].plot(
                    x,
                    [row["cpu_time_median"] for row in data],
                    "o-",
                    color=colors[method],
                    linestyle=linestyle,
                    label=label,
                )
                axes[1].plot(
                    x,
                    [row["frobenius_error_median"] for row in data],
                    "o-",
                    color=colors[method],
                    linestyle=linestyle,
                    label=label,
                )

        axes[0].set_title("CPU runtime")
        axes[0].set_xlabel(xlabel)
        axes[0].set_ylabel("CPU time (s)")
        axes[1].set_title("Relative Frobenius error")
        axes[1].set_xlabel(xlabel)
        axes[1].set_ylabel("Frobenius relative error")
        axes[1].set_yscale("log")
        for axis in axes:
            axis.grid(True, alpha=0.3, linestyle="--")
            axis.legend(fontsize=7, ncol=1)
        fig.suptitle(title, fontsize=14, fontweight="bold")
        fig.tight_layout()
        fig.savefig(
            os.path.join(output_dir, filename),
            dpi=250,
            bbox_inches="tight",
        )
        plt.close(fig)
        print(f"噪声-方法汇总图保存到: {os.path.join(output_dir, filename)}")


def run_comparison_suite(
    N: int = 100,
    true_tucker_rank: int = 10,
    seed: int = 2026,
    repeats: int = 10,
    noise_levels: Sequence[float] = (0.0, 1e-3, 1e-2),
    tucker_values: Sequence[int] = (2, 4, 6, 8, 10),
    tt_tucker_rank: int = 10,
    output_dir: str = "tucker_low_rank_comparison_suite",
    reorthogonalize: bool = True,
    fallback_rank_ratio="auto",
    small_matrix_size: int = 16,
) -> list[dict]:
    """运行无噪声/带噪声、hybrid/forced 的完整比较套件。"""
    noise_levels = tuple(float(value) for value in noise_levels)
    if not noise_levels or any(value < 0 for value in noise_levels):
        raise ValueError("noise_levels 必须包含至少一个非负数。")
    if len(set(noise_levels)) != len(noise_levels):
        raise ValueError("noise_levels 不能包含重复值。")

    bytes_input = 8 * (N ** 4)
    gib_input = bytes_input / (1024 ** 3)
    print(
        f"输入张量约占 {gib_input:.2f} GiB（仅输入，不含中间矩阵和 SVD 工作区）。"
    )
    if gib_input >= 6:
        print("警告：当前 N 的 Dense 张量实验可能需要超过输入张量大小数倍的内存。")

    os.makedirs(output_dir, exist_ok=True)
    combined_rows = []
    for noise_level in noise_levels:
        tag = "noise_0" if noise_level == 0 else f"noise_{noise_level:g}".replace(".", "p")
        case_dir = os.path.join(output_dir, tag)
        print("\\n" + "=" * 80)
        print(f"运行噪声水平 noise_level={noise_level:g}")
        print("=" * 80)
        rows = run_sweep(
            N=N,
            true_tucker_rank=true_tucker_rank,
            seed=seed,
            repeats=repeats,
            noise_level=noise_level,
            tucker_values=tucker_values,
            tt_tucker_rank=tt_tucker_rank,
            output_dir=case_dir,
            reorthogonalize=reorthogonalize,
            fallback_rank_ratio=fallback_rank_ratio,
            small_matrix_size=small_matrix_size,
        )
        combined_rows.extend(rows)

    csv_path = os.path.join(output_dir, "combined_rank_sweep_results.csv")
    if combined_rows:
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(combined_rows[0].keys()))
            writer.writeheader()
            writer.writerows(combined_rows)

    np.savez(
        os.path.join(output_dir, "combined_rank_sweep_metadata.npz"),
        N=N,
        true_tucker_rank=true_tucker_rank,
        seed=seed,
        repeats=repeats,
        noise_levels=np.asarray(noise_levels, dtype=float),
        tucker_values=np.asarray(tuple(tucker_values), dtype=int),
        tt_tucker_rank=tt_tucker_rank,
        reorthogonalize=bool(reorthogonalize),
        small_matrix_size=small_matrix_size,
        fallback_rank_ratio=(
            fallback_rank_ratio if fallback_rank_ratio is not None else "disabled"
        ),
    )
    plot_noise_comparison(combined_rows, output_dir)
    plot_combined_noise_rank_comparison(combined_rows, output_dir)
    plot_noise_method_overlay(combined_rows, output_dir)
    print(f"汇总结果保存到: {os.path.abspath(output_dir)}")
    return combined_rows


if __name__ == "__main__":
    run_comparison_suite(
        N=100,
        true_tucker_rank=10,
        seed=2026,
        repeats=10,
        noise_levels=(0.0, 1e-3, 1e-2),
        tucker_values=(2, 4, 6, 8, 10),
        tt_tucker_rank=10,
        output_dir="tucker_low_rank_comparison_suite",
        reorthogonalize=True,
        fallback_rank_ratio="auto",
        small_matrix_size=16,
    )
