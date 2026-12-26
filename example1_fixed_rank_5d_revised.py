
from __future__ import annotations

import csv
import gc
import os
import sys
import time
import warnings

import matplotlib
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = True
plt.rcParams["font.size"] = 11

from dense_t3svd_fixed import (
    dense_t3svd_deterministic,
    dense_t3svd_randomized,
)
from reconstruct_t3 import reconstruct_t3
from randomized_tensor_decompositions import (
    pstt,
    randomized_tt_svd,
    tt_svd,
    tt_reconstruct,
    tucker_then_tt_svd,
    tucker_tt_reconstruct,
)


# ============================================================
# 固定秩生成函数（与 Example 3一致）
# ============================================================

def fixed_ranks_for_size(k, N, M, tucker_rank, tt_rank):
    """
    为当前张量规模生成固定的 Tucker 秩和 TT 秩。

    不做任何自适应调整，直接使用用户给定的值，
    并做基本的合法性检查（不超过物理维度）。
    """

    dims = (N,) * k + (M,)
    d = len(dims)

    # Tucker 秩不能超过对应模式维度
    n = tuple(
        max(1, min(int(tucker_rank), int(dim)))
        for dim in dims
    )

    # TT 秩不能超过相邻维度的组合上界
    # r_i <= min(prod(dims[:i+1]), prod(dims[i+1:]))
    r_list = []
    for i in range(d - 1):
        left = int(np.prod(dims[: i + 1]))
        right = int(np.prod(dims[i + 1 :]))
        r_i = max(1, min(int(tt_rank), left, right))
        r_list.append(r_i)
    r = tuple(r_list)

    return n, r


def t3_parameter_count(shape, tucker_ranks, tt_ranks):
    """Return the storage size of a T3 representation."""
    dims = tuple(int(x) for x in shape)
    n = tuple(int(x) for x in tucker_ranks)
    r = tuple(int(x) for x in tt_ranks)
    if len(dims) != len(n) or len(r) != len(dims) - 1:
        raise ValueError("incompatible T3 dimensions/ranks")
    factor_count = sum(dim * rank for dim, rank in zip(dims, n))
    core_count = sum(
        (1 if i == 0 else r[i - 1]) * n[i]
        * (1 if i == len(dims) - 1 else r[i])
        for i in range(len(dims))
    )
    return int(factor_count + core_count)


def tt_parameter_count(shape, tt_ranks):
    """Return the storage size of a TT representation."""
    dims = tuple(int(x) for x in shape)
    r = tuple(int(x) for x in tt_ranks)
    if len(r) != len(dims) - 1:
        raise ValueError("incompatible TT dimensions/ranks")
    return int(sum(
        (1 if i == 0 else r[i - 1]) * dims[i]
        * (1 if i == len(dims) - 1 else r[i])
        for i in range(len(dims))
    ))


def tucker_tt_parameter_count(shape, tucker_ranks, tt_ranks):
    """Return the storage size of the Tucker-TT representation."""
    dims = tuple(int(x) for x in shape)
    n = tuple(int(x) for x in tucker_ranks)
    return int(sum(dim * rank for dim, rank in zip(dims, n))
               + tt_parameter_count(n, tt_ranks))


def choose_budget_matched_tt_rank(shape, tucker_ranks, t3_tt_ranks):
    """Choose one uniform pure-TT rank closest to the T3 storage budget.

    The comparison is performed after applying the physical-dimension caps
    through ``fixed_ranks_for_size``.  This is intentionally recomputed for
    every N because the same rank does not imply the same parameter budget
    as the tensor dimension changes.
    """
    dims = tuple(int(x) for x in shape)
    if len(dims) < 2:
        raise ValueError("shape must describe a tensor of order at least two")
    target = t3_parameter_count(dims, tucker_ranks, t3_tt_ranks)
    max_rank = min(dims)
    candidates = []
    for rank in range(1, max_rank + 1):
        candidate_ranks = tuple(
            max(1, min(rank, int(np.prod(dims[:i + 1])),
                       int(np.prod(dims[i + 1:]))))
            for i in range(len(dims) - 1)
        )
        count = tt_parameter_count(dims, candidate_ranks)
        candidates.append((abs(count - target), rank, count, candidate_ranks))
    _, rank, count, candidate_ranks = min(candidates, key=lambda item: (item[0], item[1]))
    return {
        "rank": int(rank),
        "ranks": tuple(int(x) for x in candidate_ranks),
        "t3_parameters": int(target),
        "tt_parameters": int(count),
        "relative_gap": float((count - target) / target) if target else np.nan,
    }


def estimate_tensor_memory_gb(N, dtype=np.float64):
    """Rough memory estimate for a dense N^5 tensor."""

    num_elements = int(N) ** 5
    return num_elements * np.dtype(dtype).itemsize / 1024**3


def generate_example3_tensor(kind="A", N=20, dtype=np.float64):
    """Generate the Example 3 smooth tensor A or B on an N^5 grid."""

    kind = kind.upper().strip()
    if N < 2:
        raise ValueError("N must be at least 2 for Example 3 smooth tensors.")

    grid = np.arange(1, N + 1, dtype=dtype)
    i1, i2, i3, i4, i5 = np.meshgrid(
        grid, grid, grid, grid, grid, indexing="ij", sparse=True
    )

    if kind == "A":
        denom = dtype(N - 1)
        x1 = (i1 - 1) / denom
        x2 = (i2 - 1) / denom
        x3 = (i3 - 1) / denom
        x4 = (i4 - 1) / denom
        x5 = (i5 - 1) / denom
        radius_sq = x1 * x1
        radius_sq = radius_sq + x2 * x2
        radius_sq = radius_sq + x3 * x3
        radius_sq = radius_sq + x4 * x4
        radius_sq = radius_sq + x5 * x5
        T = np.sin(np.sqrt(radius_sq))
    elif kind == "B":
        numerator = dtype(N - 1)
        T = numerator / (dtype(N) + i1 + i2 + i3 + i4 + i5)
    else:
        raise ValueError("kind must be 'A' or 'B'.")

    return np.asarray(T, dtype=dtype)


# ============================================================
# 分解与误差（修正版模块 + 本地实现）
# ============================================================

def decompose(
    T,
    n,
    r,
    method="det",
    p=5,
    q=0,
    reorthogonalize=True,
    on_fallback="ignore",
    fallback_rank_ratio="auto",
    small_matrix_size=128,
):
    """
    执行 detT3-SVD 或 T3-rSVD（修正版）。

    返回
    ----
    U, G : 分解结果
    elapsed : 分解 CPU 时间（不含重建）
    stats : randomized_svd 逐步走向记录列表
            （确定性方法为空列表），
            每条 {stage, matrix_shape, k, l, max_rank, fallback}
    """

    t0 = time.perf_counter()

    if method == "det":

        U, G, time_info = dense_t3svd_deterministic(
            T,
            n,
            r,
            return_time=True,
            verbose=False,
        )
        stats = []

    elif method == "rand":

        U, G, time_info, diagnostics = dense_t3svd_randomized(
            T,
            n,
            r,
            p=p,
            q=q,
            return_time=True,
            return_diagnostics=True,
            reorthogonalize=reorthogonalize,
            on_fallback=on_fallback,
            fallback_rank_ratio=fallback_rank_ratio,
            small_matrix_size=small_matrix_size,
            verbose=False,
        )
        stats = diagnostics.get("randomized_fallbacks", [])

    else:
        raise ValueError(f"Unknown method: {method}")

    elapsed = time_info.get("total", time.perf_counter() - t0)

    return U, G, elapsed, stats


def frobenius_error(U, G, T):
    """Relative Frobenius reconstruction error ||T - T_hat||_F / ||T||_F."""

    T_hat = reconstruct_t3(U, G, verbose=False)

    if T_hat.shape != T.shape:
        raise RuntimeError(
            f"reconstruction shape {T_hat.shape} != tensor shape {T.shape}"
        )

    numerator = np.linalg.norm((T - T_hat).ravel())
    denominator = max(np.linalg.norm(T.ravel()), 1e-30)

    return numerator / denominator


def direct_frobenius_error(T_hat, T):
    """Relative Frobenius error for a directly reconstructed tensor."""
    denominator = max(np.linalg.norm(np.asarray(T).ravel()), 1e-30)
    return float(np.linalg.norm((np.asarray(T) - np.asarray(T_hat)).ravel()) / denominator)


def summarize_samples(values):
    """Return robust summary statistics for repeated measurements."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "median": np.nan, "mean": np.nan, "std": 0.0,
            "q25": np.nan, "q75": np.nan,
        }
    q25, q75 = np.percentile(values, [25, 75])
    return {
        "median": float(np.median(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "q25": float(q25),
        "q75": float(q75),
    }


def run_tt_baseline_comparisons(
    T, tucker_ranks, tt_ranks, p=10, q=1, repeats=10, random_seed=2026,
    warmup_runs=1, tucker_tt_ranks=None,
):
    """Run TT baselines and the Tucker-TT baseline."""
    if tucker_tt_ranks is None:
        tucker_tt_ranks = tt_ranks
    methods = (
        ("TT-SVD", "det"),
        (f"randTT-SVD (p={p},q={q})", "rand"),
        (f"PSTT (p={p},q={q})" if q else f"PSTT (p={p})", "pstt"),
        ("Tucker-TT", "tucker_tt"),
    )
    rows = []
    for method_id, (name, method) in enumerate(methods):
        times = []
        errors = []

        def run_once(seed):
            if method == "det":
                cores = tt_svd(T, tt_ranks)
                T_hat = tt_reconstruct(cores)
            elif method == "pstt":
                cores = pstt(T, tt_ranks, p=p, q=q, seed=seed)
                T_hat = tt_reconstruct(cores)
            elif method == "tucker_tt":
                factors, cores = tucker_then_tt_svd(
                    T, tucker_ranks, tucker_tt_ranks
                )
                T_hat = tucker_tt_reconstruct(factors, cores)
            else:
                cores = randomized_tt_svd(
                    T, tt_ranks, p=p, q=q, seed=seed,
                    fallback_rank_ratio=None, small_matrix_size=0,
                )
                T_hat = tt_reconstruct(cores)
            return T_hat, cores

        # Warm up BLAS/LAPACK and allocator before measuring small timings.
        for warmup in range(max(0, int(warmup_runs))):
            try:
                warm_hat, warm_cores = run_once(
                    int(random_seed) + 900000 + method_id * 100 + warmup
                )
                del warm_hat, warm_cores
                gc.collect()
            except Exception:
                pass

        for rep in range(int(repeats)):
            seed = int(random_seed) + 700000 + 1000 * method_id + rep
            try:
                t0 = time.perf_counter()
                T_hat, cores = run_once(seed)
                elapsed = time.perf_counter() - t0
                times.append(float(elapsed))
                errors.append(direct_frobenius_error(T_hat, T))
                del T_hat
                del cores
                gc.collect()
            except Exception as exc:
                print(f"ERROR: {name}, repeat {rep + 1}/{repeats} failed: {exc}")

        t_summary = summarize_samples(times)
        e_summary = summarize_samples(errors)
        rows.append({
            "name": name,
            "p": int(p) if method == "rand" else None,
            "q": int(q) if method in {"rand", "pstt"} and q else None,
            "time": t_summary["median"],
            "time_mean": t_summary["mean"],
            "time_std": t_summary["std"],
            "time_q25": t_summary["q25"],
            "time_q75": t_summary["q75"],
            "frobenius_error": e_summary["mean"],
            "frobenius_error_std": e_summary["std"],
            "frobenius_error_q25": e_summary["q25"],
            "frobenius_error_q75": e_summary["q75"],
            "n_random_steps": 0,
            "n_fallback": 0,
            "randomized_fraction": 1.0 if method == "rand" else 0.0,
            "repeats": int(len(times)),
            "forced_randomized": bool(method == "rand"),
            "rank_vector": tuple(
                tucker_tt_ranks if method == "tucker_tt" else tt_ranks
            ),
        })
        print(
            f">>> {name}: CPU time (median) = {rows[-1]['time']:.6f} s; "
            f"Relative Frobenius Error = {rows[-1]['frobenius_error']:.6e}"
        )
    return rows


def summarize_fallback_stats(stats):
    """返回 (实际真随机化步数, 总步数)。"""

    total = len(stats)
    used = sum(1 for s in stats if not s.get("fallback", False))
    return used, total


# ============================================================
# 单个规模实验
# ============================================================

def run_single_size_experiment(
    kind,
    N,
    tucker_rank,
    tt_rank,
    p,
    q,
    p2,
    q2,
    dtype=np.float64,
    random_seed=2026,
    reorthogonalize=True,
    on_fallback="ignore",
    fallback_rank_ratio="auto",
    small_matrix_size=128,
    comparison_specs=None,
    repeats=10,
    comparison_force_randomized=True,
    tt_baseline_rank=8,
    tt_p=10,
    tt_q=1,
    warmup_runs=1,
    primary_fallback_ratios=None,
):
    """Run one tensor size for one Example 3 tensor with fixed ranks.

    论文版统计策略
    ------------
    * 每个方法重复 ``repeats`` 次；
    * CPU 时间以中位数作为主值，同时记录均值和标准差；
    * 重构误差记录均值和标准差；
    * randomized 方法每次使用不同 seed；
    * p/q 参数敏感性实验默认关闭 deterministic fallback，保证比较的
      确实是 randomized SVD 参数本身，而不是 fallback 策略。
    """

    kind = kind.upper().strip()
    repeats = max(1, int(repeats))

    print()
    print("=" * 78)
    print(f"Tensor {kind} | N={N}")
    print(f"shape = {(N, N, N, N, N)}")
    print("=" * 78)

    T = generate_example3_tensor(kind=kind, N=N, dtype=dtype)
    k = 4
    M = N

    n, r = fixed_ranks_for_size(
        k=k,
        N=N,
        M=M,
        tucker_rank=tucker_rank,
        tt_rank=tt_rank,
    )

    shape = (N, N, N, N, N)
    budget_match = None
    if isinstance(tt_baseline_rank, str) and tt_baseline_rank.lower() in {
        "budget", "auto", "matched"
    }:
        budget_match = choose_budget_matched_tt_rank(shape, n, r)
        effective_tt_baseline_rank = budget_match["rank"]
    else:
        effective_tt_baseline_rank = int(tt_baseline_rank)

    print()
    print(f"Fixed Tucker ranks n = {n}")
    print(f"Fixed TT ranks r = {(1,) + r + (1,)}")
    if budget_match is not None:
        print(
            "Budget-matched pure TT rank = "
            f"{budget_match['rank']} "
            f"(T3={budget_match['t3_parameters']} params, "
            f"TT={budget_match['tt_parameters']} params, "
            f"gap={budget_match['relative_gap']:+.2%})"
        )
    else:
        print(f"Pure TT baseline rank = {effective_tt_baseline_rank}")
    print(f"Repeated runs per configuration = {repeats}")

    rows = []
    methods = [
        ("detT3-SVD", "det", 0, 0, False),
        (f"T3-rSVD (p={p},q={q})", "rand", p, q, False),
        (f"T3-rSVD (p={p2},q={q2})", "rand", p2, q2, False),
    ]
    comparison_specs = comparison_specs or []
    methods.extend(
        (
            f"T3-rSVD (p={pp},q={qq}) [comparison]",
            "rand",
            pp,
            qq,
            True,
        )
        for pp, qq in comparison_specs
    )

    comparison_rows = []

    for index, (name, method, pp, qq, is_comparison) in enumerate(methods):
        print()
        print(f">>> {name}")

        time_vals = []
        err_vals = []
        used_fracs = []
        step_counts = []
        fallback_counts = []

        # 参数敏感性比较默认强制 randomized SVD，避免 deterministic fallback
        # 使不同 p/q 的曲线人为重合。
        if is_comparison and comparison_force_randomized:
            local_ratio = None
            local_small = 0
        elif index in (1, 2) and primary_fallback_ratios is not None:
            local_ratio = primary_fallback_ratios[index - 1]
            local_small = small_matrix_size
        else:
            local_ratio = fallback_rank_ratio
            local_small = small_matrix_size

        def run_t3_once(rep):
            if method == "rand":
                np.random.seed(
                    int(random_seed)
                    + 100000 * int(pp)
                    + 1000 * int(qq)
                    + 100 * int(N)
                    + int(rep)
                )
            U, G, _, stats = decompose(
                T, n, r, method=method, p=pp, q=qq,
                reorthogonalize=reorthogonalize,
                on_fallback=on_fallback,
                fallback_rank_ratio=local_ratio,
                small_matrix_size=local_small,
            )
            ef = frobenius_error(U, G, T)
            return ef, stats, U, G

        for warmup in range(max(0, int(warmup_runs))):
            try:
                warm_ef, warm_stats, warm_U, warm_G = run_t3_once(
                    -1 - warmup
                )
                del warm_ef, warm_stats, warm_U, warm_G
                gc.collect()
            except Exception:
                pass

        for rep in range(repeats):
            try:
                wall_start = time.perf_counter()
                ef, stats, U, G = run_t3_once(rep)
                wall_elapsed = time.perf_counter() - wall_start

                # Use the same end-to-end convention as t3_compare.py:
                # decomposition plus reconstruction, excluding only logging.
                time_vals.append(float(wall_elapsed))
                err_vals.append(float(ef))

                if method == "rand":
                    used, total = summarize_fallback_stats(stats)
                    step_counts.append(total)
                    fallback_counts.append(total - used)
                    used_fracs.append(used / total if total else np.nan)

                del U, G
                gc.collect()

            except Exception as e:
                print(f"ERROR: {name}, repeat {rep + 1}/{repeats} failed")
                print(f"错误信息: {e}")
                import traceback
                traceback.print_exc()
                time_vals.append(np.nan)
                err_vals.append(np.nan)
                if method == "rand":
                    step_counts.append(0)
                    fallback_counts.append(0)
                    used_fracs.append(np.nan)

        t_summary = summarize_samples(time_vals)
        e_summary = summarize_samples(err_vals)

        row = {
            "name": name,
            "p": int(pp) if method == "rand" else None,
            "q": int(qq) if method == "rand" else None,
            "time": t_summary["median"],
            "time_mean": t_summary["mean"],
            "time_std": t_summary["std"],
            "time_q25": t_summary["q25"],
            "time_q75": t_summary["q75"],
            "frobenius_error": e_summary["mean"],
            "frobenius_error_std": e_summary["std"],
            "frobenius_error_q25": e_summary["q25"],
            "frobenius_error_q75": e_summary["q75"],
            "n_random_steps": int(round(np.nanmean(step_counts))) if step_counts else 0,
            "n_fallback": int(round(np.nanmean(fallback_counts))) if fallback_counts else 0,
            "randomized_fraction": float(np.nanmean(used_fracs)) if used_fracs and np.any(np.isfinite(used_fracs)) else np.nan,
            "repeats": repeats,
            "forced_randomized": bool(is_comparison and comparison_force_randomized),
        }

        print(
            f"CPU time (median) = {row['time']:.6f} s "
            f"[mean={row['time_mean']:.6f}, std={row['time_std']:.3e}]"
        )
        print(
            f"Relative Frobenius Error = {row['frobenius_error']:.6e} "
            f"± {row['frobenius_error_std']:.3e}"
        )
        if method == "rand":
            if np.isfinite(row["randomized_fraction"]):
                print(
                    "Mean fraction of truly randomized SVD steps = "
                    f"{row['randomized_fraction']:.3f}"
                )
            if row["forced_randomized"]:
                print("Parameter-comparison mode: deterministic fallback disabled")

        rows.append(row)
        if is_comparison:
            comparison_rows.append(row)

    _, tt_compare_r = fixed_ranks_for_size(
        k=k,
        N=N,
        M=M,
        tucker_rank=tucker_rank,
        tt_rank=effective_tt_baseline_rank,
    )
    tt_rows = run_tt_baseline_comparisons(
        T, n, tt_compare_r, p=tt_p, q=tt_q, repeats=repeats,
        random_seed=random_seed + 100 * int(N), warmup_runs=warmup_runs,
        tucker_tt_ranks=r,
    )

    del T
    gc.collect()

    return {
        "kind": kind,
        "N": N,
        "shape": (N, N, N, N, N),
        "num_elements": int(N**5),
        "tucker_ranks": n,
        "tt_ranks": r,
        "tt_baseline_ranks": tt_compare_r,
        "tucker_tt_ranks": r,
        "tt_baseline_rank_scalar": int(effective_tt_baseline_rank),
        "t3_parameter_count": t3_parameter_count(shape, n, r),
        "tt_parameter_count": tt_parameter_count(shape, tt_compare_r),
        "parameter_match": budget_match,
        "rows": rows,
        "tt_rows": tt_rows,
        "comparison_rows": comparison_rows,
    }


# ============================================================
# 汇总表与绘图
# ============================================================

def print_summary_table(kind, results, p, q, p2, q2):
    """Print a compact summary table (含真随机化步数统计)."""

    if not results:
        print(f"No valid results for tensor {kind}.")
        return

    print()
    print("=" * 154)
    print(
        f"Tensor {kind}: CPU time, relative Frobenius error, "
        f"and randomized steps actually used"
    )
    print("=" * 154)
    print(
        f"{'N':>4} {'Elements':>14} "
        f"{'Det Time':>12} {f'rSVD1(p={p},q={q})':>16} {f'rSVD2(p={p2},q={q2})':>16} "
        f"{'Det Err':>14} {f'rSVD1 Err':>14} {f'rSVD2 Err':>14} "
        f"{'rSVD1 Used':>11} {'rSVD2 Used':>11}"
    )
    print("-" * 154)

    for result in results:
        rows = result["rows"]
        det = rows[0]
        rand1 = rows[1]
        rand2 = rows[2]

        def used_str(row):
            total = int(row.get("n_random_steps", 0))
            if total == 0:
                return "-"
            used = total - int(row.get("n_fallback", 0))
            return f"{used}/{total}"

        print(
            f"{result['N']:>4} {result['num_elements']:>14,} "
            f"{det['time']:>12.6f} {rand1['time']:>16.6f} {rand2['time']:>16.6f} "
            f"{det['frobenius_error']:>14.6e} {rand1['frobenius_error']:>14.6e} {rand2['frobenius_error']:>14.6e} "
            f"{used_str(rand1):>11} {used_str(rand2):>11}"
        )




def relative_error_increment(error, baseline):
    """Signed (E_random-E_det)/E_det; NaN for invalid/zero baseline."""
    e = np.asarray(error, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    return np.divide(e - b, b, out=np.full(np.broadcast_shapes(e.shape, b.shape), np.nan),
                     where=np.isfinite(e) & np.isfinite(b) & (b != 0))


def add_scaling_error_inset(ax, Ns, errors, names):
    """Inset shows the actual signed relative increments at N=30,35,40."""
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    target = np.isin(Ns, [30, 35, 40])
    if not np.any(target):
        return
    ins = inset_axes(ax, width="53%", height="43%", loc="lower right", borderpad=1.35)
    base = np.asarray(errors[names[0]], dtype=np.float64)[target]
    for name, marker in zip(names[1:], ("s", "^")):
        delta = relative_error_increment(np.asarray(errors[name], dtype=np.float64)[target], base)
        ins.plot(Ns[target], delta, marker=marker, linewidth=1.2, markersize=3.5,
                 label=name.replace("T3-rSVD ", ""))
    ins.axhline(0, color="gray", linestyle="--", linewidth=.8)
    ins.set_title(r"$(E_{rSVD}-E_{det})/E_{det}$", fontsize=8)
    ins.set_xticks(Ns[target])
    ins.tick_params(labelsize=7)
    ins.ticklabel_format(axis="y", style="sci", scilimits=(-2, 2))
    ins.grid(True, alpha=.2)
    ins.legend(fontsize=6, loc="best")


def add_sweep_increment_inset(ax, results, specs):
    """Add a compact N=25 table and point it to the corresponding error node."""
    result = next((r for r in results if int(r["N"]) == 25), None)
    if result is None:
        return
    base = result["rows"][0]["frobenius_error"]
    by_spec = {(int(r["p"]), int(r["q"])): r for r in result.get("comparison_rows", [])}
    vals = [float(relative_error_increment(by_spec[k]["frobenius_error"], base))
            if k in by_spec else np.nan for k in specs]

    varying = "q" if len(set(p for p, _ in specs)) == 1 else "p"
    headers = [varying, r"$(E_{rSVD}-E_{det})/E_{det}$"]
    cell_text = []
    for (p_value, q_value), value in zip(specs, vals):
        parameter = q_value if varying == "q" else p_value
        cell_text.append([
            str(parameter),
            f"{value:.2e}" if np.isfinite(value) else "N/A",
        ])

    # Select a blank area from several candidates using the plotted error
    # curves. This keeps the table from covering the data for both tensor C
    # and tensor D, whose error curves occupy different parts of the panel.
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    log_ymin, log_ymax = np.log10(ylim[0]), np.log10(ylim[1])
    curve_points = []
    for p_value, q_value in specs:
        series = []
        for current in results:
            current_row = next(
                (
                    row for row in current.get("comparison_rows", [])
                    if int(row.get("p", -1)) == int(p_value)
                    and int(row.get("q", -1)) == int(q_value)
                ),
                None,
            )
            if current_row is not None:
                error = float(current_row.get("frobenius_error", np.nan))
                if np.isfinite(error) and error > 0:
                    series.append((float(current["N"]), error))
        series.sort()
        for (x0, y0), (x1, y1) in zip(series[:-1], series[1:]):
            for fraction in np.linspace(0.0, 1.0, 31):
                x_value = x0 + fraction * (x1 - x0)
                log_y = np.log10(y0) + fraction * (np.log10(y1) - np.log10(y0))
                curve_points.append(
                    (
                        (x_value - xlim[0]) / (xlim[1] - xlim[0]),
                        (log_y - log_ymin) / (log_ymax - log_ymin),
                    )
                )

    table_height = min(0.31, 0.09 + 0.045 * (len(cell_text) + 1))
    table_width = 0.50
    candidates = [
        (0.46, 0.50, table_width, table_height),
        (0.04, 0.95 - table_height, table_width, table_height),
        (0.25, 0.95 - table_height, table_width, table_height),
        (0.46, 0.95 - table_height, table_width, table_height),
        (0.04, 0.50, table_width, table_height),
        (0.25, 0.50, table_width, table_height),
        (0.46, 0.50, table_width, table_height),
        (0.04, 0.05, table_width, table_height),
        (0.25, 0.05, table_width, table_height),
        (0.46, 0.05, table_width, table_height),
    ]

    def box_score(box):
        x0, y0, width, height = box
        x1, y1 = x0 + width, y0 + height
        margin = 0.018
        covered = sum(
            x0 - margin <= x <= x1 + margin
            and y0 - margin <= y <= y1 + margin
            for x, y in curve_points
        )
        return covered

    table_bbox = min(candidates, key=box_score)

    # The table is a table artist rather than a second axes, so it does not
    # add another coordinate system or obscure the measured curves.
    table = ax.table(
        cellText=cell_text,
        colLabels=headers,
        cellLoc="center",
        colLoc="center",
        bbox=table_bbox,
        zorder=8,
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#606060")
        cell.set_linewidth(0.6)
        cell.set_facecolor("white")
        cell.set_alpha(0.94)
        if row == 0:
            cell.set_text_props(weight="bold")

    ax.text(
        table_bbox[0] + table_bbox[2] / 2,
        table_bbox[1] + table_bbox[3] + 0.012,
        "I=25 node zoom",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", alpha=0.9,
                  edgecolor="#606060"),
        zorder=9,
    )

    # Point to the cluster of N=25 error values represented by the table.
    target_rows = [by_spec[k] for k in specs if k in by_spec]
    target_errors = np.asarray(
        [row["frobenius_error"] for row in target_rows], dtype=float
    )
    target_errors = target_errors[np.isfinite(target_errors)]
    if target_errors.size:
        target_y = float(np.median(target_errors))
        target_x = (25.0 - xlim[0]) / (xlim[1] - xlim[0])
        target_y_axes = (
            np.log10(target_y) - log_ymin
        ) / (log_ymax - log_ymin)
        x0, y0, width, height = table_bbox
        x1, y1 = x0 + width, y0 + height
        if target_y_axes < y0:
            arrow_start = (np.clip(target_x, x0, x1), y0)
        elif target_y_axes > y1:
            arrow_start = (np.clip(target_x, x0, x1), y1)
        elif target_x < x0:
            arrow_start = (x0, np.clip(target_y_axes, y0, y1))
        else:
            arrow_start = (x1, np.clip(target_y_axes, y0, y1))

        ax.annotate(
            "",
            xy=(25, target_y),
            xycoords="data",
            xytext=arrow_start,
            textcoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>",
                color="#444444",
                linewidth=1.0,
                shrinkA=4,
                shrinkB=3,
                connectionstyle="arc3,rad=0.12",
            ),
            zorder=10,
        )
        ax.text(
            arrow_start[0],
            arrow_start[1] - 0.025 if target_y_axes < y0 else arrow_start[1] + 0.018,
            "I=25 node",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=7,
            color="#444444",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.85,
                      edgecolor="none"),
            zorder=10,
        )


def save_n40_precision_table(kind, results, output_dir):
    """Full float64 precision for all N=40 methods, including comparison runs."""
    result = next((r for r in results if int(r["N"]) == 40), None)
    if result is None:
        print(f"Tensor {kind}: N=40 unavailable; precision table skipped.")
        return
    baseline = float(result["rows"][0]["frobenius_error"])
    path = os.path.join(output_dir, f"tensor_{kind.lower()}_N40_precision_v3.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "method", "p", "q", "forced_randomized", "error_mean",
                         "error_std", "absolute_increment", "relative_increment", "comparison_note"])
        for row in result["rows"]:
            err = float(row["frobenius_error"])
            delta = err - baseline
            rel = float(relative_error_increment(err, baseline))
            note = ("nonfinite" if not np.isfinite(rel) else
                    "identical at stored float64 precision" if delta == 0 else
                    "difference near float64 resolution" if abs(delta) <= 16 * np.finfo(np.float64).eps * max(abs(err), abs(baseline)) else "")
            writer.writerow([40, row["name"], row.get("p"), row.get("q"),
                             row.get("forced_randomized", False),
                             f"{err:.16e}", f"{row['frobenius_error_std']:.16e}",
                             f"{delta:.16e}", f"{rel:.16e}", note])
    print(f"Saved: {path}")

def plot_size_scaling(kind, results, output_dir, p, q, p2, q2):
    """论文主图：CPU、Frobenius error、speedup 和 randomized-step usage。"""

    if not results:
        return

    os.makedirs(output_dir, exist_ok=True)

    names = [
        "detT3-SVD",
        f"T3-rSVD (p={p},q={q})",
        f"T3-rSVD (p={p2},q={q2})",
    ]

    Ns = np.array([row["N"] for row in results], dtype=float)
    times = {name: [] for name in names}
    time_stds = {name: [] for name in names}
    errors = {name: [] for name in names}
    error_stds = {name: [] for name in names}
    used_frac = {names[1]: [], names[2]: []}

    for result in results:
        for row in result["rows"][:3]:
            times[row["name"]].append(row["time"])
            time_stds[row["name"]].append(row.get("time_std", 0.0))
            errors[row["name"]].append(row["frobenius_error"])
            error_stds[row["name"]].append(row.get("frobenius_error_std", 0.0))

        for name in used_frac:
            row = result["rows"][names.index(name)]
            used_frac[name].append(row.get("randomized_fraction", np.nan))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Tensor {kind}: fixed-rank size scaling")

    # CPU time
    scaling_colors = ["#0072B2", "#D55E00", "#009E73"]
    for name, color in zip(names, scaling_colors):
        axes[0, 0].errorbar(
            Ns, times[name], yerr=time_stds[name], marker="o", linewidth=2,
            capsize=3, label=name, color=color,
        )
    axes[0, 0].set_xlabel("N")
    axes[0, 0].set_ylabel("CPU time (s)")
    axes[0, 0].set_title("CPU Runtime")
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend(fontsize=8)

    # Error (log scale)
    for name, color in zip(names, scaling_colors):
        y = np.asarray(errors[name], dtype=float)
        yerr = np.asarray(error_stds[name], dtype=float)
        axes[0, 1].errorbar(
            Ns, y, yerr=yerr, marker="o", linewidth=2,
            capsize=3, label=name, color=color,
        )
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xlabel("N")
    axes[0, 1].set_ylabel("Relative Frobenius error")
    axes[0, 1].set_title("Approximation Error")
    axes[0, 1].grid(True, which="both", alpha=0.3)
    axes[0, 1].legend(fontsize=8, loc="upper left")
    add_scaling_error_inset(axes[0, 1], Ns, errors, names)

    # Speedup
    det_time = np.asarray(times[names[0]], dtype=float)
    for name, color in zip(names[1:], scaling_colors[1:]):
        rand_time = np.asarray(times[name], dtype=float)
        speedup = np.divide(
            det_time,
            rand_time,
            out=np.full_like(det_time, np.nan),
            where=np.isfinite(det_time) & np.isfinite(rand_time) & (rand_time > 0),
        )
        axes[1, 0].plot(Ns, speedup, marker="s", linewidth=2, label=name, color=color)
    axes[1, 0].axhline(1.0, linestyle="--", linewidth=1.5, label="Speedup = 1")
    axes[1, 0].set_xlabel("N")
    axes[1, 0].set_ylabel(r"Speedup $T_{det}/T_{rand}$")
    axes[1, 0].set_title("Speedup")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend(fontsize=8)

    # True randomized usage
    for name, color in zip(used_frac, scaling_colors[1:]):
        axes[1, 1].plot(Ns, used_frac[name], marker="s", linewidth=2, label=name, color=color)
    axes[1, 1].set_xlabel("N")
    axes[1, 1].set_ylabel("Fraction of randomized SVD steps")
    axes[1, 1].set_ylim(-0.05, 1.05)
    axes[1, 1].set_title("Actual Randomized-SVD Usage")
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    out_path = os.path.join(output_dir, f"tensor_{kind.lower()}_scaling_v3.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_parameter_comparisons(kind, results, output_dir):
    """Plot the requested q-sweep and p-sweep comparisons versus N."""

    if not results:
        return

    os.makedirs(output_dir, exist_ok=True)
    Ns = np.array([result["N"] for result in results], dtype=float)

    def collect(specs):
        values = {spec: {"time": [], "time_std": [], "error": [], "error_std": []} for spec in specs}
        for result in results:
            rows = {
                (int(row["p"]), int(row["q"])): row
                for row in result.get("comparison_rows", [])
            }
            for spec in specs:
                row = rows.get(spec, {})
                values[spec]["time"].append(row.get("time", np.nan))
                values[spec]["time_std"].append(row.get("time_std", 0.0))
                values[spec]["error"].append(row.get("frobenius_error", np.nan))
                values[spec]["error_std"].append(row.get("frobenius_error_std", 0.0))
        return values

    def make_plot(specs, title, filename):
        values = collect(specs)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        fig.suptitle(f"Tensor {kind}: {title}")

        for p_value, q_value in specs:
            label = f"p={p_value}, q={q_value}"
            axes[0].errorbar(
                Ns, values[(p_value, q_value)]["error"],
                yerr=values[(p_value, q_value)]["error_std"],
                marker="o", linewidth=2, capsize=3, label=label,
            )
            axes[1].errorbar(
                Ns, values[(p_value, q_value)]["time"],
                yerr=values[(p_value, q_value)]["time_std"],
                marker="o", linewidth=2, capsize=3, label=label,
            )

        axes[0].set_xlabel("N")
        axes[0].set_ylabel("Relative Frobenius error")
        axes[0].set_title("Approximation Error")
        axes[0].set_yscale("log")
        axes[1].set_xlabel("N")
        axes[1].set_ylabel("CPU time (s)")
        axes[1].set_title("CPU Runtime")
        for axis in axes:
            axis.grid(True, alpha=0.3)
            axis.legend(fontsize=9)

        plt.tight_layout()
        out_path = os.path.join(output_dir, filename)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved: {out_path}")

    make_plot(
        [(5, 0), (5, 1), (5, 2), (5, 3)],
        "p=5: power iteration q comparison",
        f"tensor_{kind.lower()}_q_comparison.png",
    )
    make_plot(
        [(5, 1), (10, 1), (15, 1)],
        "q=1: oversampling p comparison",
        f"tensor_{kind.lower()}_p_comparison.png",
    )


def plot_parameter_comparison_combined(kind, results, output_dir):
    """Save one 2x2 parameter-sensitivity figure for tensor A or B.

    The top row contains the q-sweep and the bottom row contains the
    p-sweep.  For each sweep, the left panel reports approximation error
    and the right panel reports CPU time.
    """
    if not results:
        return

    os.makedirs(output_dir, exist_ok=True)
    Ns = np.array([result["N"] for result in results], dtype=float)
    q_specs = [(5, 0), (5, 1), (5, 2), (5, 3)]
    p_specs = [(5, 1), (10, 1), (15, 1)]

    def collect(specs):
        values = {
            spec: {"time": [], "time_std": [], "error": [], "error_std": []}
            for spec in specs
        }
        for result in results:
            rows = {
                (int(row["p"]), int(row["q"])): row
                for row in result.get("comparison_rows", [])
            }
            for spec in specs:
                row = rows.get(spec, {})
                values[spec]["time"].append(row.get("time", np.nan))
                values[spec]["time_std"].append(row.get("time_std", 0.0))
                values[spec]["error"].append(row.get("frobenius_error", np.nan))
                values[spec]["error_std"].append(
                    row.get("frobenius_error_std", 0.0)
                )
        return values

    def draw_sweep(ax_error, ax_time, specs, values, sweep_name):
        for p_value, q_value in specs:
            label = f"p={p_value}, q={q_value}"
            ax_error.errorbar(
                Ns,
                values[(p_value, q_value)]["error"],
                yerr=values[(p_value, q_value)]["error_std"],
                marker="o",
                linewidth=1.8,
                capsize=3,
                label=label,
            )
            ax_time.errorbar(
                Ns,
                values[(p_value, q_value)]["time"],
                yerr=values[(p_value, q_value)]["time_std"],
                marker="o",
                linewidth=1.8,
                capsize=3,
                label=label,
            )

        ax_error.set_title(f"{sweep_name}-sweep: approximation error")
        ax_error.set_xlabel("Mode size $I$")
        ax_error.set_ylabel("Relative Frobenius error")
        ax_error.set_yscale("log")

        ax_time.set_title(f"{sweep_name}-sweep: CPU runtime")
        ax_time.set_xlabel("Mode size $I$")
        ax_time.set_ylabel("CPU time (s)")

        for axis in (ax_error, ax_time):
            axis.grid(True, alpha=0.3)
            axis.legend(fontsize=8)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), squeeze=False)
    fig.suptitle(
        f"Tensor {kind}: randomized SVD parameter sensitivity",
        fontsize=15,
    )

    q_values = collect(q_specs)
    draw_sweep(axes[0, 0], axes[0, 1], q_specs, q_values, "q")
    add_sweep_increment_inset(axes[0, 0], results, q_specs)

    p_values = collect(p_specs)
    draw_sweep(axes[1, 0], axes[1, 1], p_specs, p_values, "p")
    add_sweep_increment_inset(axes[1, 0], results, p_specs)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path = os.path.join(
        output_dir,
        f"tensor_{kind.lower()}_pq_combined.png",
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_combined_smooth_scaling(results_by_kind, output_dir, p, q, p2, q2,
                                 tt_p=10, tt_q=1):
    """Create the original unified 2x2 scaling figure without tables."""
    if not all(results_by_kind.get(kind) for kind in ("A", "B")):
        return

    base_names = [
        "detT3-SVD",
        f"T3-rSVD (p={p},q={q})",
        f"T3-rSVD (p={p2},q={q2})",
    ]
    tt_names = [
        "TT-SVD",
        f"randTT-SVD (p={tt_p},q={tt_q})",
        f"PSTT (p={tt_p},q={tt_q})" if tt_q else f"PSTT (p={tt_p})",
        "Tucker-TT",
    ]
    names = base_names + tt_names
    colors = [
        "#0072B2", "#D55E00", "#009E73",
        "#CC79A7", "#E69F00", "#56B4E9", "#9467BD",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 7.5), squeeze=False)

    for col, kind in enumerate(("A", "B")):
        results = results_by_kind[kind]
        Ns = np.asarray([item["N"] for item in results], dtype=float)
        times = {name: [] for name in names}
        time_std = {name: [] for name in names}
        errors = {name: [] for name in names}
        error_std = {name: [] for name in names}

        for item in results:
            for row in item["rows"][:3]:
                name = row["name"]
                times[name].append(row["time"])
                time_std[name].append(row.get("time_std", 0.0))
                errors[name].append(row["frobenius_error"])
                error_std[name].append(row.get("frobenius_error_std", 0.0))
            for row in item.get("tt_rows", []):
                name = row["name"]
                times[name].append(row["time"])
                time_std[name].append(row.get("time_std", 0.0))
                errors[name].append(row["frobenius_error"])
                error_std[name].append(row.get("frobenius_error_std", 0.0))
        for name, color in zip(names, colors):
            linestyle = "--" if name in tt_names else "-"
            axes[0, col].errorbar(
                Ns, times[name], yerr=time_std[name], marker="o",
                capsize=3, linewidth=1.8, label=name, color=color,
                linestyle=linestyle,
            )
            axes[1, col].errorbar(
                Ns, errors[name], yerr=error_std[name], marker="o",
                capsize=3, linewidth=1.8, label=name, color=color,
                linestyle=linestyle,
            )

        axes[0, col].set_title(f"Tensor {kind}: CPU time")
        axes[1, col].set_title(f"Tensor {kind}: relative Frobenius error")
        axes[0, col].set_xlabel("N")
        axes[1, col].set_xlabel("N")
        axes[0, col].set_ylabel("CPU time (s)")
        axes[1, col].set_ylabel("Relative error")
        axes[1, col].set_yscale("log")
        for row in (0, 1):
            axes[row, col].grid(True, which="both", alpha=0.3)
            axes[row, col].legend(fontsize=7, loc="upper left")

    fig.suptitle("Smooth tensors: T3, TT, and Tucker-TT comparison", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = os.path.join(output_dir, "smooth_tensors_combined_scaling.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def add_combined_scaling_table_panel(ax, title, Ns, errors, names, p, q, p2, q2):
    """Draw the N=25 comparison table in a dedicated blank panel."""
    ax.set_title(title, fontsize=10, pad=10)
    target_indices = np.flatnonzero(np.isclose(Ns, 25))
    if target_indices.size == 0:
        ax.text(0.5, 0.5, "N=25 unavailable", ha="center", va="center")
        return
    index = int(target_indices[0])
    baseline = float(np.asarray(errors[names[0]], dtype=float)[index])
    rows = []
    for name in names[1:]:
        value = relative_error_increment(
            float(np.asarray(errors[name], dtype=float)[index]), baseline
        )
        rows.append([name, f"{value:.2e}"])
    table = ax.table(
        cellText=rows,
        colLabels=["Method", r"$(E-E_{det})/E_{det}$"],
        cellLoc="center", colLoc="center",
        bbox=[0.0, 0.28, 1.0, 0.62],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for cell in table.get_celld().values():
        cell.set_linewidth(0.7)
        cell.set_edgecolor("#777777")
    ax.text(
        0.02, 0.20,
        "Negative value: lower error than detT3-SVD.\n"
        "Dashed rows are TT-format reference methods.",
        transform=ax.transAxes, ha="left", va="top", fontsize=8,
    )


def add_combined_scaling_table(ax, Ns, errors, names, p, q, p2, q2):
    """Add an N=25 error-increment table and an arrow to the N=25 node."""
    target_indices = np.flatnonzero(np.isclose(Ns, 25))
    if target_indices.size == 0:
        return

    index = int(target_indices[0])
    baseline = float(np.asarray(errors[names[0]], dtype=float)[index])
    values = []
    for name in names[1:]:
        value = relative_error_increment(
            float(np.asarray(errors[name], dtype=float)[index]),
            baseline,
        )
        values.append(value)

    rows = [
        [f"({p},{q})", f"{values[0]:.2e}"],
        [f"({p2},{q2})", f"{values[1]:.2e}"],
    ]
    table = ax.table(
        cellText=rows,
        colLabels=["$(p,q)$", "$(E_{rSVD}-E_{det})/E_{det}$"],
        cellLoc="center",
        colLoc="center",
        bbox=[0.43, 0.60, 0.54, 0.27],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    for cell in table.get_celld().values():
        cell.set_linewidth(0.7)
        cell.set_edgecolor("#777777")

    ax.text(
        0.70,
        0.57,
        "I=25 node zoom",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#777777"),
    )

    target_y = float(np.asarray(errors[names[-1]], dtype=float)[index])
    ax.annotate(
        "",
        xy=(25, target_y),
        xycoords="data",
        xytext=(0.70, 0.56),
        textcoords=ax.transAxes,
        arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.1),
    )


def plot_tt_baseline_comparison(results_by_kind, output_dir, p, q, p2, q2):
    """Plot TT baselines separately from the primary T3 comparison.

    Solid lines denote T3 methods and dashed lines denote TT methods.  The
    figure is a cross-format reference, not an equal-parameter-budget claim.
    """
    if not all(results_by_kind.get(kind) for kind in ("A", "B")):
        return

    t3_names = [
        "detT3-SVD",
        f"T3-rSVD (p={p},q={q})",
        f"T3-rSVD (p={p2},q={q2})",
    ]
    tt_names = [
        "TT-SVD", "randTT-SVD (p=10,q=1)", "PSTT (p=10,q=1)",
        "Tucker-TT",
    ]
    names = t3_names + tt_names
    colors = [
        "#0072B2", "#D55E00", "#009E73",
        "#CC79A7", "#E69F00", "#56B4E9", "#9467BD",
    ]
    styles = ["-", "-", "-", "--", "--", "--", "-."]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), squeeze=False)

    for col, kind in enumerate(("A", "B")):
        results = results_by_kind[kind]
        Ns = np.asarray([item["N"] for item in results], dtype=float)
        series = {
            name: {"time": [], "time_std": [], "error": [], "error_std": []}
            for name in names
        }
        for item in results:
            for row in item["rows"][:3]:
                name = row["name"]
                series[name]["time"].append(row["time"])
                series[name]["time_std"].append(row.get("time_std", 0.0))
                series[name]["error"].append(row["frobenius_error"])
                series[name]["error_std"].append(row.get("frobenius_error_std", 0.0))
            for row in item.get("tt_rows", []):
                name = row["name"]
                series[name]["time"].append(row["time"])
                series[name]["time_std"].append(row.get("time_std", 0.0))
                series[name]["error"].append(row["frobenius_error"])
                series[name]["error_std"].append(row.get("frobenius_error_std", 0.0))

        for name, color, linestyle in zip(names, colors, styles):
            axes[0, col].errorbar(
                Ns, series[name]["time"], yerr=series[name]["time_std"],
                marker="o", linewidth=1.8, capsize=3, label=name,
                color=color, linestyle=linestyle,
            )
            axes[1, col].errorbar(
                Ns, series[name]["error"], yerr=series[name]["error_std"],
                marker="o", linewidth=1.8, capsize=3, label=name,
                color=color, linestyle=linestyle,
            )

        axes[0, col].set_title(f"Tensor {kind}: CPU time")
        axes[1, col].set_title(f"Tensor {kind}: relative Frobenius error")
        axes[0, col].set_xlabel("N")
        axes[1, col].set_xlabel("N")
        axes[0, col].set_ylabel("CPU time (s)")
        axes[1, col].set_ylabel("Relative error")
        axes[1, col].set_yscale("log")
        for row in (0, 1):
            axes[row, col].grid(True, which="both", alpha=0.3)
            axes[row, col].legend(fontsize=7, loc="upper left")

    fig.suptitle("Smooth tensors: T3 methods and TT baselines")
    fig.text(
        0.5, 0.005,
        "Solid = T3 representation; dashed = TT representation. "
        "Runtime is a cross-format reference, not an equal-parameter-budget claim.",
        ha="center", va="bottom", fontsize=9, color="#555555",
    )
    fig.tight_layout(rect=(0, 0.025, 1, 0.98))
    out_path = os.path.join(output_dir, "smooth_tensors_tt_baseline_comparison.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_combined_parameter_comparison(results_by_kind, output_dir):
    """Create one compact 2x2 p/q parameter figure for C and D."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), squeeze=False)
    specs = [
        ([(5, 0), (5, 1), (5, 2), (5, 3)], "q", 0, 0),
        ([(5, 1), (10, 1), (15, 1)], "p", 0, 1),
        ([(5, 0), (5, 1), (5, 2), (5, 3)], "q", 1, 0),
        ([(5, 1), (10, 1), (15, 1)], "p", 1, 1),
    ]
    for specs_list, varying, row, col in specs:
        kind = "A" if row == 0 else "B"
        results = results_by_kind.get(kind, [])
        if not results:
            continue
        Ns = np.asarray([item["N"] for item in results], dtype=float)
        for p_value, q_value in specs_list:
            values = []
            for item in results:
                candidates = {
                    (int(x.get("p")), int(x.get("q"))): x
                    for x in item.get("comparison_rows", [])
                }
                x = candidates.get((p_value, q_value))
                values.append(np.nan if x is None else x["frobenius_error"])
            label = f"{varying}={q_value if varying == 'q' else p_value}"
            axes[row, col].semilogy(Ns, values, marker="o", label=label)
        axes[row, col].set_title(f"Tensor {kind}: varying {varying}")
        axes[row, col].set_xlabel("N")
        axes[row, col].set_ylabel("Relative Frobenius error")
        axes[row, col].grid(True, which="both", alpha=0.3)
        axes[row, col].legend(fontsize=8)
    fig.suptitle("Randomized SVD parameter sensitivity")
    fig.tight_layout()
    out_path = os.path.join(output_dir, "smooth_tensors_pq_combined.png")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


def save_environment_table(output_dir):
    """Write a compact LaTeX environment table for the manuscript."""
    path = os.path.join(output_dir, "experimental_environment.tex")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[H]\n\\centering\n")
        f.write("\\caption{Experimental environment and main settings.}\n")
        f.write("\\begin{tabular}{ll}\\hline\n")
        f.write("CPU & AMD Athlon Silver 3050U, 2.30 GHz \\\\\n")
        f.write("Memory & 8 GB \\\\\n")
        f.write("Implementation & Python, NumPy, SciPy \\\\\n")
        f.write("Precision & float64 for smooth tensors; float32 input for random tensors \\\\\n")
        f.write("Repeats & 10 per configuration \\\\\n")
        f.write("Randomized T3 settings & (p,q)=(5,0), (10,1) \\\\\n")
        f.write("TT baselines & rank 8; randTT-SVD uses (p,q)=(10,1), PSTT uses p=10 \\\\\n")
        f.write("\\hline\\end{tabular}\n\\end{table}\n")
    print(f"Saved: {path}")
# ============================================================
# 主实验
# ============================================================

def run_experiment(
    size_list=None,
    tensor_kinds=("A", "B"),
    tucker_rank=8,
    tt_rank=8,
    p=5,
    q=0,
    p2=10,
    q2=1,
    dtype=np.float64,
    random_seed=2026,
    max_memory_gb=8.0,
    output_dir="example3_smooth_tensor_results_5d",
    reorthogonalize=True,
    on_fallback="ignore",
    fallback_rank_ratio="auto",
    small_matrix_size=128,
    repeats=10,
    comparison_force_randomized=True,
    tt_baseline_rank="budget",
    tt_p=10,
    tt_q=1,
):
    """Run the Example 3 size sweep for tensors C and D with fixed ranks."""

    if size_list is None:
        size_list = list(range(10, 46, 5))

    # Extra runs used only for the requested parameter-comparison figures.
    comparison_specs = [
        (5, 0), (5, 1), (5, 2), (5, 3),
        (10, 1), (15, 1),
    ]

    os.makedirs(output_dir, exist_ok=True)

    print()
    print("=" * 80)
    print("Example 3 smooth tensors: detT3-SVD vs T3-rSVD (修正版)")
    print("Fixed Tucker and TT ranks (no rank continuation)")
    print("=" * 80)
    print()
    print("Experiment settings:")
    print(f"module = dense_t3svd_fixed (修正版)")
    print(f"N = {size_list}")
    print(f"tensor kinds = {list(tensor_kinds)}")
    print(f"Fixed Tucker rank = {tucker_rank}")
    print(f"Fixed TT rank = {tt_rank}")
    print(f"rSVD 1: p={p}, q={q}")
    print(f"rSVD 2: p={p2}, q={q2}")
    print(f"reorthogonalize = {reorthogonalize} "
          f"(False 复现原始裸幂迭代)")
    print(f"on_fallback = {on_fallback}")
    print(f"fallback_rank_ratio = {fallback_rank_ratio}")
    print(f"small_matrix_size = {small_matrix_size}")
    print(f"repeats = {repeats}")
    print(f"comparison_force_randomized = {comparison_force_randomized}")
    if fallback_rank_ratio == "auto":
        print("auto ratio: q=0 -> 1.5; q>=1 -> 2.0 (engineering defaults)")
    print(f"dtype = {dtype.__name__}")
    print(f"random_seed = {random_seed}")
    print(f"max_memory_gb = {max_memory_gb}")
    print()

    results_by_kind = {}

    for kind in tensor_kinds:
        kind = kind.upper().strip()
        print()
        print("#" * 80)
        print(f"Tensor {kind}")
        print("#" * 80)

        valid_size_list = []
        for N in size_list:
            mem_gb = estimate_tensor_memory_gb(N, dtype=dtype)
            if mem_gb <= max_memory_gb:
                valid_size_list.append(N)
            else:
                print(
                    f"Skip N={N}: estimated dense tensor memory {mem_gb:.2f} GB "
                    f"> max_memory_gb={max_memory_gb}"
                )

        kind_results = []
        for idx, N in enumerate(valid_size_list):
            print()
            print(
                f"################ Experiment {idx + 1}/{len(valid_size_list)} "
                f"for tensor {kind} ################"
            )
            result = run_single_size_experiment(
                kind=kind,
                N=N,
                tucker_rank=tucker_rank,
                tt_rank=tt_rank,
                p=p,
                q=q,
                p2=p2,
                q2=q2,
                dtype=dtype,
                random_seed=random_seed,
                reorthogonalize=reorthogonalize,
                on_fallback=on_fallback,
                fallback_rank_ratio=fallback_rank_ratio,
                small_matrix_size=small_matrix_size,
                comparison_specs=comparison_specs,
                repeats=repeats,
                comparison_force_randomized=comparison_force_randomized,
                tt_baseline_rank=tt_baseline_rank,
            )
            kind_results.append(result)

        results_by_kind[kind] = kind_results

        print_summary_table(kind, kind_results, p, q, p2, q2)

        # 保存论文友好的 CSV 汇总表（主方法）
        csv_path = os.path.join(output_dir, f"tensor_{kind.lower()}_summary_v3.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "N", "method", "p", "q", "cpu_median_s", "cpu_mean_s", "cpu_std_s",
                "frob_error_mean", "frob_error_std", "speedup", "randomized_fraction"
            ])
            for result in kind_results:
                det_time = result["rows"][0]["time"]
                for row in result["rows"][:3]:
                    speedup = (det_time / row["time"]) if np.isfinite(row["time"]) and row["time"] > 0 else np.nan
                    writer.writerow([
                        result["N"], row["name"], row.get("p"), row.get("q"),
                        row.get("time"), row.get("time_mean"), row.get("time_std"),
                        f"{row.get('frobenius_error'):.16e}", f"{row.get('frobenius_error_std'):.16e}",
                        speedup, row.get("randomized_fraction")
                    ])
        print(f"Saved: {csv_path}")

        tt_csv_path = os.path.join(
            output_dir, f"tensor_{kind.lower()}_tt_baselines.csv"
        )
        with open(tt_csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                "N", "method", "p", "q", "cpu_median_s", "cpu_mean_s", "cpu_std_s",
                "frob_error_mean", "frob_error_std", "randomized_fraction",
            ])
            for result in kind_results:
                for row in result.get("tt_rows", []):
                    writer.writerow([
                        result["N"], row["name"], row.get("p"), row.get("q"),
                        row.get("time"), row.get("time_mean"), row.get("time_std"),
                        f"{row.get('frobenius_error'):.16e}",
                        f"{row.get('frobenius_error_std'):.16e}",
                        row.get("randomized_fraction"),
                    ])
        print(f"Saved: {tt_csv_path}")

        plot_size_scaling(kind, kind_results, output_dir, p, q, p2, q2)
        plot_parameter_comparisons(kind, kind_results, output_dir)
        plot_parameter_comparison_combined(kind, kind_results, output_dir)
        save_n40_precision_table(kind, kind_results, output_dir)

        if kind_results:
            np.savez(
                os.path.join(
                    output_dir, f"tensor_{kind.lower()}_results_v3.npz"
                ),
                Ns=np.array([r["N"] for r in kind_results], dtype=int),
                det_time=np.array([r["rows"][0]["time"] for r in kind_results], dtype=float),
                rand1_time=np.array([r["rows"][1]["time"] for r in kind_results], dtype=float),
                rand2_time=np.array([r["rows"][2]["time"] for r in kind_results], dtype=float),
                det_error=np.array([r["rows"][0]["frobenius_error"] for r in kind_results], dtype=float),
                rand1_error=np.array([r["rows"][1]["frobenius_error"] for r in kind_results], dtype=float),
                rand2_error=np.array([r["rows"][2]["frobenius_error"] for r in kind_results], dtype=float),
                det_time_std=np.array([r["rows"][0].get("time_std", 0.0) for r in kind_results], dtype=float),
                rand1_time_std=np.array([r["rows"][1].get("time_std", 0.0) for r in kind_results], dtype=float),
                rand2_time_std=np.array([r["rows"][2].get("time_std", 0.0) for r in kind_results], dtype=float),
                det_error_std=np.array([r["rows"][0].get("frobenius_error_std", 0.0) for r in kind_results], dtype=float),
                rand1_error_std=np.array([r["rows"][1].get("frobenius_error_std", 0.0) for r in kind_results], dtype=float),
                rand2_error_std=np.array([r["rows"][2].get("frobenius_error_std", 0.0) for r in kind_results], dtype=float),
                rand1_speedup=np.array([r["rows"][0]["time"] / r["rows"][1]["time"] if r["rows"][1]["time"] > 0 else np.nan for r in kind_results], dtype=float),
                rand2_speedup=np.array([r["rows"][0]["time"] / r["rows"][2]["time"] if r["rows"][2]["time"] > 0 else np.nan for r in kind_results], dtype=float),
                rand1_used=np.array(
                    [
                        r["rows"][1].get("n_random_steps", 0)
                        - r["rows"][1].get("n_fallback", 0)
                        for r in kind_results
                    ],
                    dtype=int,
                ),
                rand2_used=np.array(
                    [
                        r["rows"][2].get("n_random_steps", 0)
                        - r["rows"][2].get("n_fallback", 0)
                        for r in kind_results
                    ],
                    dtype=int,
                ),
                rand1_steps=np.array(
                    [r["rows"][1].get("n_random_steps", 0) for r in kind_results],
                    dtype=int,
                ),
                rand2_steps=np.array(
                    [r["rows"][2].get("n_random_steps", 0) for r in kind_results],
                    dtype=int,
                ),
                tucker_rank=tucker_rank,
                tt_rank=tt_rank,
                reorthogonalize=bool(reorthogonalize),
                small_matrix_size=int(small_matrix_size),
                rand1_effective_ratio=(1.5 if q == 0 else 2.0) if fallback_rank_ratio == "auto" else (np.nan if fallback_rank_ratio is None else float(fallback_rank_ratio)),
                rand2_effective_ratio=(1.5 if q2 == 0 else 2.0) if fallback_rank_ratio == "auto" else (np.nan if fallback_rank_ratio is None else float(fallback_rank_ratio)),
                fallback_rank_ratio=(
                    fallback_rank_ratio
                    if fallback_rank_ratio is not None
                    else "disabled"
                ),
            )

    plot_combined_smooth_scaling(
        results_by_kind, output_dir, p, q, p2, q2, tt_p=tt_p, tt_q=tt_q
    )
    plot_combined_parameter_comparison(results_by_kind, output_dir)
    save_environment_table(output_dir)

    print()
    print("=" * 80)
    print("Done.")
    print(f"Results saved under: {output_dir}")
    print("=" * 80)

    return results_by_kind


if __name__ == "__main__":
    run_experiment(
        size_list=list(range(10, 46, 5)),
        tensor_kinds=("A", "B"),
        # ====================================================
        # 固定 Tucker 秩和 TT 秩（不再自适应）
        # ====================================================
        tucker_rank=8,
        tt_rank=8,
        p=5,
        q=0,
        p2=10,
        q2=1,
        tt_baseline_rank="budget",
        tt_p=10,
        tt_q=1,
        dtype=np.float64,
        random_seed=2026,
        max_memory_gb=8.0,
        output_dir="example3_smooth_tensor_results_5d",
        # ====================================================
        # 修正版新增选项
        # reorthogonalize=False 可复现原始裸幂迭代
        # on_fallback='warn'/'raise' 可显式暴露确定性回退
        # ====================================================
        reorthogonalize=True,
        on_fallback="ignore",
        fallback_rank_ratio="auto",
        small_matrix_size=128,
        repeats=10,
        comparison_force_randomized=True,
    )



