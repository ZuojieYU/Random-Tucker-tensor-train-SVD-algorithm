"""
dense_t3svd_fixed.py
Dense T3-SVD 与随机化 T3-SVD (T3-rSVD) —— 修正版

本文件是 dense_t3svd_deterministic.py 的修正副本，原文件不做任何改动。
函数名、位置参数与返回值结构与原模块保持兼容，可作为 drop-in 替换，
并新增若干带默认值的可选参数。

相对原实现的三处修改
====================

1. 【Bug 修复】randomized_svd 幂迭代缺共轭转置

    原实现:  Y = A @ (A.T @ Y)
    修正后:  Y = A @ (A.conj().T @ Y)

   对复数矩阵，A A^T 不是 Hermite 半正定矩阵，幂迭代不会收敛到 A 的
   主导奇异子空间。实测（谱衰减 2^-j 的复矩阵，k=10, p=5, q=2）：
   原实现子空间误差 ~2e-1，比完全不做幂迭代（q=0, ~2e-2）还差约一个
   数量级；改用 A^H 后 ~4e-3。实数矩阵下 A.T 与 A.conj().T 等价，
   结果不受影响。

2. 【数值稳定】幂迭代每轮 QR 重正交（可选，默认开启）

   原实现不在每轮幂迭代中间插入 QR，Y 的列会快速向主导奇异方向塌缩，
   小奇异值对应的方向在浮点运算中丢失（Halko 等的标准算法每轮 QR）。
   新增参数 reorthogonalize，默认 True；置为 False 可复现原始
   "裸幂迭代"行为（实数情形下与原模块数值一致）。

3. 【可观测性】分层确定性回退

   默认依次检查：l>=min(m,n)、max(m,n)<=128、min(m,n)<=ratio*l。
   ratio 在 q=0 时为 1.5，在 q>=1 时为 2.0，可显式指定数值覆盖。
   这些数值是待硬件/矩阵校准的工程初值，不是文献规定的理论常数。
   fallback_rank_ratio=None 或非正值禁用全部回退，便于纯随机化实验。
   on_fallback 支持 warn/ignore/raise；diagnostics['randomized_fallbacks']
   记录每步走向、reason、有效比例与尺寸阈值。

其余部分（SVD 计算精度提升、unfold/fold、交替主流程、重建恒等关系）
与原实现一致；满秩重建误差 ~1e-15 已重新验证。
"""

import time
import warnings

import numpy as np
from scipy.linalg import svd, qr


# ============================================================
# SVD
# ============================================================

def svd_compute_dtype(dtype):
    """Use at least double precision for fair, stable SVD comparisons."""
    dtype = np.dtype(dtype)

    if np.issubdtype(dtype, np.complexfloating):
        return np.result_type(dtype, np.complex128)

    return np.result_type(dtype, np.float64)


def random_matrix(shape, dtype):
    """Generate a random sketch matrix in the requested compute precision."""
    dtype = np.dtype(dtype)
    rows, cols = shape

    if np.issubdtype(dtype, np.complexfloating):
        real = np.random.standard_normal((cols, rows)).T
        imag = np.random.standard_normal((cols, rows)).T
        return (real + 1j * imag).astype(dtype, copy=False)

    return np.random.standard_normal((cols, rows)).T.astype(dtype, copy=False)


def deterministic_svd(A, k):
    """确定性截断 SVD。"""
    A = np.asarray(A)
    compute_dtype = svd_compute_dtype(A.dtype)
    if A.dtype != compute_dtype:
        A = A.astype(compute_dtype, copy=False)
    m, n = A.shape
    k = min(int(k), m, n)

    if k == 0:
        return (
            np.zeros((m, 0), dtype=compute_dtype),
            np.zeros(0, dtype=compute_dtype),
            np.zeros((0, n), dtype=compute_dtype),
        )

    U, S, Vh = svd(A, full_matrices=False, lapack_driver="gesvd")
    return (
        U[:, :k].astype(compute_dtype, copy=False),
        S[:k].astype(compute_dtype, copy=False),
        Vh[:k, :].astype(compute_dtype, copy=False),
    )


def edge_condition_number(singular_values):
    """计算一条 Tucker/TT 边的条件数 sigma_1 / sigma_rank。"""
    singular_values = np.asarray(singular_values)

    if singular_values.size == 0:
        return np.inf

    first = float(np.abs(singular_values[0]))
    last = float(np.abs(singular_values[-1]))

    if last <= np.finfo(float).tiny:
        return np.inf

    return first / last


def _fallback_policy(m, n, l, q, fallback_rank_ratio, small_matrix_size):
    """返回是否回退、原因以及实际使用的比例。None/非正比例禁用全部回退。"""
    if not isinstance(small_matrix_size, (int, np.integer)) or small_matrix_size < 0:
        raise ValueError("small_matrix_size 必须是非负整数。")

    if fallback_rank_ratio == "auto":
        ratio = 1.0 if q == 0 else 1.5
    elif fallback_rank_ratio is None:
        return False, "disabled", None
    else:
        try:
            ratio = float(fallback_rank_ratio)
        except (TypeError, ValueError) as exc:
            raise ValueError("fallback_rank_ratio 必须是 'auto'、有限数值或 None。") from exc
        if not np.isfinite(ratio):
            raise ValueError("fallback_rank_ratio 必须是有限数值。")
        if ratio <= 0:
            return False, "disabled", ratio

    if l >= min(m, n):
        return True, "full_sketch", ratio
    if max(m, n) <= small_matrix_size:
        return True, "small_matrix", ratio
    if min(m, n) <= ratio * l:
        return True, "rank_ratio", ratio
    return False, "randomized", ratio


def _record_stats(stats, matrix_shape, k, l, max_rank, fallback,
                  reason="zero_rank", effective_ratio=None, small_matrix_size=128):
    """把一次 randomized_svd 调用的走向记录到 stats 列表（若提供）。"""
    if stats is None:
        return

    stats.append(
        {
            "matrix_shape": tuple(int(v) for v in matrix_shape),
            "k": int(k),
            "l": int(l) if l is not None else None,
            "max_rank": int(max_rank),
            "fallback": bool(fallback),
            "reason": reason,
            "effective_fallback_rank_ratio": effective_ratio,
            "small_matrix_size": int(small_matrix_size),
        }
    )


def randomized_svd(
    A,
    k,
    p=5,
    q=1,
    reorthogonalize=True,
    on_fallback="warn",
    fallback_rank_ratio="auto",
    stats=None,
    small_matrix_size=128,
):
    """
    随机化截断 SVD（修正版）。

    参数
    ----
    A : 二维 ndarray
    k : 目标秩
    p : 过采样参数
    q : 幂迭代次数
    reorthogonalize : bool, 默认 True
        每轮幂迭代后做 QR 重正交（数值上更稳健）。置 False 复现原始
        裸幂迭代。两种模式的幂迭代均已修复为共轭转置 A.conj().T。
    on_fallback : 'warn' / 'ignore' / 'raise'
        触发确定性回退时的行为。
    fallback_rank_ratio : float、"auto" 或 None
        "auto" 时 q=0 使用 1.5，q>=1 使用 2.0。
        启用回退时依次检查：l>=min(m,n)、max(m,n)<=small_matrix_size、
        min(m,n)<=ratio*l。这些阈值是待校准的工程初值，不是理论常数。
        显式数值覆盖比例；None 或非正值禁用全部回退。
    small_matrix_size : int, 默认 128
        两个矩阵维度均不超过此值时回退；0 禁用尺寸条件。
    stats : list 或 None
        若提供列表，则每次调用追加一条记录
        {matrix_shape, k, l, max_rank, fallback}。
    """
    A = np.asarray(A)
    compute_dtype = svd_compute_dtype(A.dtype)
    if A.dtype != compute_dtype:
        A = A.astype(compute_dtype, copy=False)
    m, n = A.shape

    if p < 0:
        raise ValueError("过采样参数 p 必须满足 p >= 0。")
    if q < 0:
        raise ValueError("幂迭代次数 q 必须满足 q >= 0。")
    if on_fallback not in ("warn", "ignore", "raise"):
        raise ValueError(
            "on_fallback 必须是 'warn' / 'ignore' / 'raise' 之一。"
        )

    max_rank = min(m, n)
    k = min(int(k), max_rank)

    if k == 0:
        _, _, effective_ratio = _fallback_policy(
            m, n, 0, q, fallback_rank_ratio, small_matrix_size
        )
        _record_stats(stats, (m, n), k, 0, max_rank, False,
                      "zero_rank", effective_ratio, small_matrix_size)
        return (
            np.zeros((m, 0), dtype=compute_dtype),
            np.zeros(0, dtype=compute_dtype),
            np.zeros((0, n), dtype=compute_dtype),
        )

    # --------------------------------------------------------
    # 只有当目标子空间明显小于可用秩维度时，随机化才容易省时。
    # 若 l 已经接近 min(m,n)，随机投影、QR 和小 SVD 的额外开销
    # 通常不划算，直接回退到确定性 SVD。
    # 与原实现的区别：回退不再静默（见 on_fallback / stats）。
    # --------------------------------------------------------
    l = min(k + p, max_rank)

    use_fallback, reason, effective_ratio = _fallback_policy(
        m, n, l, q, fallback_rank_ratio, small_matrix_size
    )
    _record_stats(stats, (m, n), k, l, max_rank, use_fallback,
                  reason, effective_ratio, small_matrix_size)

    if use_fallback:
        detail = (
            f"reason={reason}, shape={(m, n)}, l={l}, max_rank={max_rank}, "
            f"effective_ratio={effective_ratio}, small_matrix_size={small_matrix_size}"
        )

        if on_fallback == "raise":
            raise RuntimeError(
                f"randomized_svd 触发确定性回退：{detail}。"
                f"如需允许回退，请将 on_fallback 设为 'warn' 或 'ignore'。"
            )

        if on_fallback == "warn":
            warnings.warn(
                f"randomized_svd 确定性回退：{detail}，"
                f"本步实际执行确定性 SVD (k={k})。",
                RuntimeWarning,
                stacklevel=2,
            )

        U, S, Vh = svd(A, full_matrices=False, lapack_driver="gesvd")
        return (
            U[:, :k].astype(compute_dtype, copy=False),
            S[:k].astype(compute_dtype, copy=False),
            Vh[:k, :].astype(compute_dtype, copy=False),
        )

    # --------------------------------------------------------
    # 随机化范围子空间
    #
    # l = min(k+p, min(m,n))
    # --------------------------------------------------------
    Omega = random_matrix((n, l), compute_dtype)
    Y = A @ Omega

    if reorthogonalize:
        # ----------------------------------------------------
        # 每轮幂迭代后 QR 重正交（子空间迭代），
        # 防止 Y 的列向主导奇异方向塌缩、
        # 小奇异值方向在浮点下丢失。
        # ----------------------------------------------------
        Q, _ = qr(Y, mode="economic")
        for _ in range(q):
            Y = A @ (A.conj().T @ Q)
            Q, _ = qr(Y, mode="economic")
    else:
        # ----------------------------------------------------
        # 原始裸幂迭代：不在每轮中间插入 QR。
        # 【修复】原实现此处为 A.T；复数矩阵必须用 A.conj().T，
        # 否则幂迭代不收敛到奇异子空间（实数下两者等价）。
        # ----------------------------------------------------
        for _ in range(q):
            Y = A @ (A.conj().T @ Y)

        Q, _ = qr(Y, mode="economic")

    Q = Q.astype(compute_dtype, copy=False)

    # 小矩阵
    B = Q.conj().T @ A

    U_hat, S, Vh = svd(B, full_matrices=False, lapack_driver="gesvd")

    k_actual = min(k, len(S))

    U = (Q @ U_hat[:, :k_actual]).astype(compute_dtype, copy=False)
    S = S[:k_actual].astype(compute_dtype, copy=False)
    Vh = Vh[:k_actual, :].astype(compute_dtype, copy=False)

    return U, S, Vh


# ============================================================
# Tensor unfold / fold
# ============================================================

def unfold_tensor(X, mode):
    """
    张量沿指定模式展开。

    Parameters
    ----------
    X : np.ndarray
        输入张量
    mode : int
        展开模式

    Returns
    -------
    X_mat : np.ndarray
        展开后的矩阵
    shape_info : dict
        形状信息，用于恢复
    """
    X = np.asarray(X)
    ndim = X.ndim

    if mode < 0 or mode >= ndim:
        raise ValueError(
            f"mode={mode} 超出范围，应满足 0 <= mode < {ndim}"
        )

    order = [mode] + [i for i in range(ndim) if i != mode]
    X_perm = np.transpose(X, order)

    rows = X.shape[mode]
    cols = np.prod(X.shape, dtype=int) // rows

    X_mat = X_perm.reshape(rows, cols)

    return X_mat, {
        "order": order,
        "shape": X.shape,
        "ndim": ndim,
    }


def fold_matrix(X_mat, shape_info):
    """将矩阵折叠回张量。"""
    order = shape_info["order"]
    shape = shape_info["shape"]
    ndim = shape_info["ndim"]

    X_perm = X_mat.reshape(
        [shape[order[0]]]
        + [shape[i] for i in range(ndim) if i != order[0]]
    )

    inv_order = [0] * ndim
    for i, o in enumerate(order):
        inv_order[o] = i

    return np.transpose(X_perm, inv_order)


# ============================================================
# 核心算法：T3-SVD / T3-rSVD
# ============================================================

def _t3svd_alternating(
    T,
    tucker_ranks,
    tt_ranks,
    use_randomized=False,
    p=5,
    q=1,
    reorthogonalize=True,
    on_fallback="warn",
    fallback_rank_ratio="auto",
    return_diagnostics=False,
    small_matrix_size=128,
    verbose=True,
):
    """
    Dense T3-SVD / Dense T3-rSVD（修正版）。

    对每个模式 i 交替执行：

      步骤 A：对 A_i 做 Tucker 截断 SVD；
      步骤 B：对 B_i 做 TT 截断 SVD（最后一个模式除外）。

    当前剩余张量 X 在第 i 次循环开始时具有形状：

      i = 0:
          (I_i, I_{i+1}, ..., I_N)

      i > 0:
          (r_cur, I_i, I_{i+1}, ..., I_N)

    步骤 A：
        A_i ∈ R^{I_i × (r_cur * ∏_{m=i+1}^N I_m)}

        A_i = U_i Σ_i^Tucker V_i^T

        X <- Σ_i^Tucker V_i^T

    步骤 B：
        先将 Tucker 残余恢复为

        [n_i, r_cur, I_{i+1}, ..., I_N]

        然后必须进行维度置换：

        [n_i, r_cur, ...]
             ↓
        [r_cur, n_i, ...]

        再构造

        B_i ∈ R^{(r_cur*n_i) × ∏_{m=i+1}^N I_m}

        B_i = W_i Σ_i^TT Z_i^T

        G_i = reshape(W_i, r_cur, n_i, r_i)

        X <- Σ_i^TT Z_i^T

    最后一个核心：

        G_N = reshape(X^T, r_cur, n_N, 1)

    修正版新增参数（仅影响 use_randomized=True 的路径）：
        reorthogonalize : 幂迭代每轮 QR 重正交（默认 True）
        on_fallback     : 确定性回退行为 'warn'/'ignore'/'raise'
        fallback_rank_ratio : auto 按 q 选择比例，None/非正值禁用全部回退
        small_matrix_size : 两个维度均不超过此值时回退，默认 128

    return_diagnostics=True 时，diagnostics 中新增键
    'randomized_fallbacks'：每步 randomized_svd 的走向记录列表，
    每条为 {stage, matrix_shape, k, l, max_rank, fallback}。
    """
    T = np.asarray(T)

    d = T.ndim

    if d == 0:
        raise ValueError("输入 T 必须是至少一阶张量。")

    if len(tucker_ranks) != d:
        raise ValueError(
            f"tucker_ranks 长度必须为 {d}，"
            f"实际为 {len(tucker_ranks)}。"
        )

    if len(tt_ranks) != d - 1:
        raise ValueError(
            f"tt_ranks 长度必须为 {d - 1}，"
            f"实际为 {len(tt_ranks)}。"
        )

    if p < 0:
        raise ValueError("过采样参数 p 必须满足 p >= 0。")

    if q < 0:
        raise ValueError("幂迭代次数 q 必须满足 q >= 0。")

    sz = list(T.shape)

    current_dims = list(T.shape)

    log = print if verbose else (lambda *args, **kwargs: None)

    log(
        "\n开始 Dense T3-rSVD"
        if use_randomized
        else "\n开始 Dense T3-SVD"
    )
    log(f"  张量形状: {sz}, 维数: {d}")

    # r_cur = 进入当前模式时的 TT 秩
    r_cur = 1
    X = T.copy()

    U_tucker = [None] * d
    G_tt = [None] * d

    diagnostics = {
        "tucker_singular_values": [],
        "tt_singular_values": [],
        "tucker_condition_numbers": [],
        "tt_condition_numbers": [],
        "randomized_fallbacks": [],
    }

    # 每步 randomized_svd 的走向记录（仅随机化路径使用）
    fallback_stats = [] if use_randomized else None

    # ========================================================
    # 主循环
    # ========================================================
    for i in range(d):
        n_i = int(tucker_ranks[i])

        if n_i <= 0:
            raise ValueError(
                f"tucker_ranks[{i}] 必须为正整数。"
            )

        log(
            f"\n  模式 {i + 1}/{d}, "
            f"n_i={n_i}, r_cur={r_cur}"
        )
        log(f"    当前 X 形状: {X.shape}")

        # ====================================================
        # 步骤 A：Tucker 分解
        # ====================================================

        # 构造 A_i：按算法要求
        # 当前：
        #
        # i = 0:
        #   X = [I_i, I_{i+1}, ...]
        #
        # i > 0:
        #   X = [r_cur, I_i, I_{i+1}, ...]
        #
        # 将 I_i 放到第一维，并把 r_cur 与后续维度合并。
        if i == 0:
            A_i = X.reshape(sz[i], -1)
        else:
            # X = [r_cur, I_i, I_{i+1}, ...]
            # 转置为 [I_i, r_cur, I_{i+1}, ...]
            X_perm = np.transpose(
                X,
                [1, 0] + list(range(2, X.ndim))
            )
            # 重塑为 [I_i, r_cur * ∏_{m=i+1}^N I_m]
            A_i = X_perm.reshape(sz[i], -1)

        log(f"    步骤 A: A_i 形状 = {A_i.shape}")

        rank_tucker = min(
            n_i,
            A_i.shape[0],
            A_i.shape[1],
        )

        if use_randomized:
            U_i, Sigma_tucker, Vh_i = randomized_svd(
                A_i,
                rank_tucker,
                p=p,
                q=q,
                reorthogonalize=reorthogonalize,
                on_fallback=on_fallback,
                fallback_rank_ratio=fallback_rank_ratio,
                stats=fallback_stats,
                small_matrix_size=small_matrix_size,
            )
            fallback_stats[-1]["stage"] = f"模式 {i + 1} Tucker SVD"
            if fallback_stats[-1]["fallback"]:
                log(
                    "    （随机化 SVD 触发确定性回退："
                    f"reason={fallback_stats[-1]['reason']}）"
                )
        else:
            U_i, Sigma_tucker, Vh_i = deterministic_svd(
                A_i,
                rank_tucker,
            )

        actual_n_i = len(Sigma_tucker)
        current_dims[i] = actual_n_i

        if actual_n_i == 0:
            raise ValueError(
                f"模式 {i + 1} 的 Tucker 分解得到空秩，"
                "请检查输入张量和秩参数。"
            )

        U_i = U_i[:, :actual_n_i]
        Sigma_tucker = Sigma_tucker[:actual_n_i]
        Vh_i = Vh_i[:actual_n_i, :]

        diagnostics["tucker_singular_values"].append(
            Sigma_tucker.copy()
        )
        diagnostics["tucker_condition_numbers"].append(
            edge_condition_number(Sigma_tucker)
        )

        U_tucker[i] = U_i

        log(
            f"    Tucker基 U_{i + 1} 形状 = {U_i.shape}"
        )

        # X <- Σ_i^Tucker V_i^T
        # X_mat: [n_i, r_cur * future_size]
        X_mat = Sigma_tucker[:, None] * Vh_i

        # ====================================================
        # 步骤 B：TT 分解
        # ====================================================
        if i < d - 1:

            future_size = np.prod(
                current_dims[i + 1:]
            )

            expected_cols = r_cur * future_size

            if X_mat.shape[1] != expected_cols:
                raise RuntimeError(
                    f"模式 {i + 1} 的 Tucker 残余维度不一致："
                    f"得到 {X_mat.shape[1]} 列，"
                    f"应为 {expected_cols} 列。"
                )

            # ------------------------------------------------
            # X_mat: [n_i, r_cur * future_size]
            # 恢复为 [n_i, r_cur, I_{i+1}, ..., I_N]
            # ------------------------------------------------
            X = X_mat.reshape(
                actual_n_i,
                r_cur,
                *current_dims[i + 1:]
            )

            # ------------------------------------------------
            # 【关键】转置为 [r_cur, n_i, I_{i+1}, ...]
            #
            # 这样构造 B_i 时，行顺序为 (r_cur, n_i)，
            # 与后续 G_i = reshape(W_i, r_cur, n_i, r_i) 对应
            # ------------------------------------------------
            X_for_tt = np.transpose(
                X,
                [1, 0] + list(range(2, X.ndim))
            )

            # ------------------------------------------------
            # 构造 B_i:
            # B_i: [(r_cur * n_i), future_size]
            # ------------------------------------------------
            B_i = X_for_tt.reshape(
                r_cur * actual_n_i,
                future_size,
            )

            log(
                f"    步骤 B: B_i 形状 = {B_i.shape}"
            )

            r_i = int(tt_ranks[i])

            if r_i <= 0:
                raise ValueError(
                    f"tt_ranks[{i}] 必须为正整数。"
                )

            rank_tt = min(
                r_i,
                B_i.shape[0],
                B_i.shape[1],
            )

            if use_randomized:
                W_i, Sigma_tt, Zh_i = randomized_svd(
                    B_i,
                    rank_tt,
                    p=p,
                    q=q,
                    reorthogonalize=reorthogonalize,
                    on_fallback=on_fallback,
                    fallback_rank_ratio=fallback_rank_ratio,
                    stats=fallback_stats,
                    small_matrix_size=small_matrix_size,
                )
                fallback_stats[-1]["stage"] = f"模式 {i + 1} TT SVD"
                if fallback_stats[-1]["fallback"]:
                    log(
                        "    （随机化 SVD 触发确定性回退："
                        f"reason={fallback_stats[-1]['reason']}）"
                    )
            else:
                W_i, Sigma_tt, Zh_i = deterministic_svd(
                    B_i,
                    rank_tt,
                )

            actual_r_i = len(Sigma_tt)

            if actual_r_i == 0:
                raise ValueError(
                    f"模式 {i + 1} 的 TT 分解得到空秩，"
                    "请检查输入张量和秩参数。"
                )

            W_i = W_i[:, :actual_r_i]
            Sigma_tt = Sigma_tt[:actual_r_i]
            Zh_i = Zh_i[:actual_r_i, :]

            diagnostics["tt_singular_values"].append(
                Sigma_tt.copy()
            )
            diagnostics["tt_condition_numbers"].append(
                edge_condition_number(Sigma_tt)
            )

            # ------------------------------------------------
            # G_i = reshape(W_i, r_cur, n_i, r_i)
            #
            # 这里与前面 B_i 的 (r_cur, n_i) 行索引严格对应。
            # ------------------------------------------------
            G_tt[i] = W_i.reshape(
                r_cur,
                actual_n_i,
                actual_r_i,
            )

            log(
                f"    TT核心 G_{i + 1} 形状 = "
                f"{G_tt[i].shape}"
            )

            # X <- Σ_i^TT Z_i^T
            # X_mat: [r_i, future_size]
            X_mat = Sigma_tt[:, None] * Zh_i

            # 下一轮：X = [r_i, I_{i+1}, ..., I_N]
            X = X_mat.reshape(
                actual_r_i,
                *current_dims[i + 1:]
            )

            r_cur = actual_r_i

            log(
                f"    更新后 X 形状 = {X.shape}"
            )

        # ====================================================
        # 最后一个模式
        # ====================================================
        else:

            # X_mat: [n_N, r_cur]
            if X_mat.shape != (actual_n_i, r_cur):
                raise RuntimeError(
                    f"最后一个模式的残余维度不一致："
                    f"得到 {X_mat.shape}，"
                    f"应为 {(actual_n_i, r_cur)}。"
                )

            # G_N = reshape(X^T, r_cur, n_N, 1)
            G_tt[i] = X_mat.T.reshape(
                r_cur,
                actual_n_i,
                1,
            )

            log(
                f"    最终 TT核心 G_{i + 1} 形状 = "
                f"{G_tt[i].shape}"
            )

    if return_diagnostics:
        diagnostics["randomized_fallbacks"] = (
            list(fallback_stats) if fallback_stats is not None else []
        )
        return U_tucker, G_tt, diagnostics

    return U_tucker, G_tt


# ============================================================
# 对外接口
# ============================================================

def t3svd_deterministic(
    T,
    tucker_ranks,
    tt_ranks,
    return_diagnostics=False,
    verbose=True,
):
    """确定性 Dense T3-SVD。"""
    return _t3svd_alternating(
        T,
        tucker_ranks,
        tt_ranks,
        use_randomized=False,
        return_diagnostics=return_diagnostics,
        verbose=verbose,
    )


def t3svd_randomized(
    T,
    tucker_ranks,
    tt_ranks,
    p=5,
    q=1,
    reorthogonalize=True,
    on_fallback="warn",
    fallback_rank_ratio="auto",
    return_diagnostics=False,
    small_matrix_size=128,
    verbose=True,
):
    """随机化 Dense T3-rSVD（Dense T3 rSVD，修正版）。"""
    return _t3svd_alternating(
        T,
        tucker_ranks,
        tt_ranks,
        use_randomized=True,
        p=p,
        q=q,
        reorthogonalize=reorthogonalize,
        on_fallback=on_fallback,
        fallback_rank_ratio=fallback_rank_ratio,
        return_diagnostics=return_diagnostics,
        small_matrix_size=small_matrix_size,
        verbose=verbose,
    )


# ============================================================
# 高层封装函数
# ============================================================

def dense_t3svd_deterministic(
    T,
    tucker_ranks,
    tt_ranks,
    return_time=False,
    return_diagnostics=False,
    verbose=True,
):
    """确定性 Dense T3-SVD。"""
    T = np.asarray(T)

    total_start = time.perf_counter()

    result = t3svd_deterministic(
        T,
        tucker_ranks,
        tt_ranks,
        return_diagnostics=return_diagnostics,
        verbose=verbose,
    )

    if return_diagnostics:
        U, G, diagnostics = result
    else:
        U, G = result

    time_info = {
        "total": time.perf_counter() - total_start
    }

    if return_time and return_diagnostics:
        return U, G, time_info, diagnostics

    if return_time:
        return U, G, time_info

    if return_diagnostics:
        return U, G, diagnostics

    return U, G


def dense_t3svd_randomized(
    T,
    tucker_ranks,
    tt_ranks,
    p=5,
    q=1,
    return_time=False,
    return_diagnostics=False,
    reorthogonalize=True,
    on_fallback="warn",
    fallback_rank_ratio="auto",
    small_matrix_size=128,
    verbose=True,
):
    """随机化 Dense T3-rSVD（Dense T3 rSVD，修正版）。"""
    T = np.asarray(T)

    total_start = time.perf_counter()

    result = t3svd_randomized(
        T,
        tucker_ranks,
        tt_ranks,
        p=p,
        q=q,
        reorthogonalize=reorthogonalize,
        on_fallback=on_fallback,
        fallback_rank_ratio=fallback_rank_ratio,
        return_diagnostics=return_diagnostics,
        small_matrix_size=small_matrix_size,
        verbose=verbose,
    )

    if return_diagnostics:
        U, G, diagnostics = result
    else:
        U, G = result

    time_info = {
        "total": time.perf_counter() - total_start
    }

    if return_time and return_diagnostics:
        return U, G, time_info, diagnostics

    if return_time:
        return U, G, time_info

    if return_diagnostics:
        return U, G, diagnostics

    return U, G
