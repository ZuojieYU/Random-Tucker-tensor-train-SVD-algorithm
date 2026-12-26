"""
reconstruct_t3.py
从 Dense T3-SVD / Dense T3-rSVD 输出重建张量
"""

import numpy as np


def mode_product(T, M, mode):
    """
    Mode-n product: Y = T ×_mode M

    Parameters
    ----------
    T : np.ndarray
        输入张量
    M : np.ndarray
        因子矩阵，形状为 (new_dim, T.shape[mode])
    mode : int
        操作模式

    Returns
    -------
    Y : np.ndarray
        模式乘积结果
    """
    T = np.asarray(T)
    M = np.asarray(M)

    sz = list(T.shape)
    d = len(sz)

    if mode < 0 or mode >= d:
        raise ValueError(
            f"mode={mode} 超出范围，应满足 0 <= mode < {d}"
        )

    if M.ndim != 2:
        raise ValueError(
            f"M 必须是二维矩阵，当前维数为 {M.ndim}"
        )

    if M.shape[1] != sz[mode]:
        raise ValueError(
            f"M.shape[1]={M.shape[1]} != "
            f"T.shape[{mode}]={sz[mode]}"
        )

    # 将 mode 放到第一维
    order = (
        [mode]
        + list(range(mode))
        + list(range(mode + 1, d))
    )

    T_perm = np.transpose(T, order)
    T_mat = T_perm.reshape(sz[mode], -1)

    # 矩阵乘法
    Y_mat = M @ T_mat

    # 恢复置换后的张量
    new_sz = [
        M.shape[0]
    ] + [
        sz[i] for i in range(d) if i != mode
    ]

    Y_perm = Y_mat.reshape(new_sz)

    # 恢复原来的模式顺序
    inv_order = [0] * d

    for i, o in enumerate(order):
        inv_order[o] = i

    Y = np.transpose(Y_perm, inv_order)

    return Y


def reconstruct_t3(U, G, verbose=True):
    """
    根据 Dense T3-SVD / Dense T3-rSVD 输出重建张量。

    Parameters
    ----------
    U : list of np.ndarray
        Tucker 基矩阵列表。
        U[i] 形状为 (I_i, n_i)。

    G : list of np.ndarray
        TT 核心列表。
        G[i] 形状为 (r_{i-1}, n_i, r_i)，
        其中 r_0 = r_d = 1。

    Returns
    -------
    T_recon : np.ndarray
        重建后的原始张量。
    """
    if len(U) != len(G):
        raise ValueError(
            "Tucker基数量与TT核心数量不一致"
        )

    d = len(G)

    if d == 0:
        raise ValueError(
            "U 和 G 不能为空。"
        )

    # ========================================================
    # Step 1：收缩 TT 核心得到 Tucker 核心
    # ========================================================

    K = np.asarray(G[0])

    if K.ndim != 3:
        raise ValueError(
            f"G[0] 必须是三阶张量，当前形状为 {K.shape}"
        )

    if K.shape[0] != 1:
        raise ValueError(
            "第一个TT核心左边界秩必须为1"
        )

    # (1, n1, r1) -> (n1, r1)
    K = np.squeeze(K, axis=0)

    for i in range(1, d):
        Gi = np.asarray(G[i])

        if Gi.ndim != 3:
            raise ValueError(
                f"G[{i}] 必须是三阶张量，"
                f"当前形状为 {Gi.shape}"
            )

        if K.shape[-1] != Gi.shape[0]:
            raise ValueError(
                f"第{i}个TT秩不匹配："
                f"{K.shape[-1]} != {Gi.shape[0]}"
            )

        # 收缩：
        #
        # K:
        # (..., r_{i-1})
        #
        # Gi:
        # (r_{i-1}, n_i, r_i)
        #
        # 得到：
        #
        # (..., n_i, r_i)
        K = np.tensordot(
            K,
            Gi,
            axes=([-1], [0]),
        )

    if K.shape[-1] != 1:
        raise ValueError(
            "最后TT核心右边界秩必须为1，"
            f"当前为 {K.shape[-1]}"
        )

    # (..., n_d, 1) -> (..., n_d)
    K = np.squeeze(K, axis=-1)

    if verbose:
        print(f"TT核心收缩后的核心张量形状: {K.shape}")

    # ========================================================
    # Step 2：Tucker 模式乘积
    # ========================================================

    T_recon = K.copy()

    for i in range(d):
        if U[i] is None:
            continue

        Ui = np.asarray(U[i])

        if Ui.ndim != 2:
            raise ValueError(
                f"U[{i}] 必须是二维矩阵，"
                f"当前形状为 {Ui.shape}"
            )

        if Ui.shape[1] != T_recon.shape[i]:
            raise ValueError(
                f"U[{i}]={Ui.shape} 与核心维度 "
                f"T_recon.shape[{i}]={T_recon.shape[i]} "
                "不匹配"
            )

        T_recon = mode_product(
            T_recon,
            Ui,
            i,
        )

    return T_recon


def compute_psnr(original, reconstructed):
    """
    计算 PSNR。

    假设图像数据已经归一化到 [0, 1]。
    对任意维度张量，如果形状不同，则在每个维度上
    裁剪到共同大小。
    """
    original = np.asarray(original)
    reconstructed = np.asarray(reconstructed)

    if original.ndim != reconstructed.ndim:
        raise ValueError(
            "original 和 reconstructed 的维数必须一致："
            f"{original.ndim} != {reconstructed.ndim}"
        )

    # 确保形状相同
    if original.shape != reconstructed.shape:

        min_shape = tuple(
            min(a, b)
            for a, b in zip(
                original.shape,
                reconstructed.shape,
            )
        )

        slices = tuple(
            slice(0, size)
            for size in min_shape
        )

        original = original[slices]
        reconstructed = reconstructed[slices]

    mse = np.mean(
        (original - reconstructed) ** 2
    )

    if mse < 1e-12:
        return float("inf")

    max_pixel = 1.0

    psnr = 10 * np.log10(
        max_pixel ** 2 / mse
    )

    return psnr
