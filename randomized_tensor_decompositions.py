"""Randomized TT/Tucker decompositions for target-rank comparisons.

This module is intentionally independent from the existing T3-SVD code.  It
implements the four target-rank algorithms used in the comparison script:

* randomized TT-SVD (right-to-left TT-SVD with randomized SVD at each split),
* randomized truncated HOSVD (R-HOSVD),
* randomized sequentially truncated HOSVD (R-STHOSVD), and
* randomized projection HOOI (RP-HOOI).

All routines return factors/core objects and a reconstruction helper is
provided for each representation.  The numerical kernel is the corrected
``randomized_svd`` from ``dense_t3svd_fixed.py``.  Callers can disable its
fallbacks with ``fallback_rank_ratio=None`` and ``small_matrix_size=0`` when a
strictly randomized comparison is required.
"""

from __future__ import annotations

import sys
from typing import Sequence

import numpy as np

SCRIPT_DIR = __import__("os").path.dirname(__file__)
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from dense_t3svd_fixed import randomized_svd


def _ranks(values: Sequence[int], d: int, shape: Sequence[int]) -> tuple[int, ...]:
    values = tuple(int(v) for v in values)
    if len(values) != d or any(v <= 0 for v in values):
        raise ValueError(f"rank vector must have {d} positive entries")
    return tuple(min(v, int(shape[i])) for i, v in enumerate(values))


def mode_product(tensor: np.ndarray, matrix: np.ndarray, mode: int) -> np.ndarray:
    """Return ``tensor x_mode matrix`` with mode numbering starting at zero."""
    tensor = np.asarray(tensor)
    matrix = np.asarray(matrix)
    if matrix.ndim != 2 or matrix.shape[1] != tensor.shape[mode]:
        raise ValueError("mode-product matrix has incompatible shape")
    order = [mode] + [i for i in range(tensor.ndim) if i != mode]
    permuted = np.transpose(tensor, order)
    result = matrix @ permuted.reshape(tensor.shape[mode], -1)
    new_shape = [matrix.shape[0]] + [tensor.shape[i] for i in range(tensor.ndim) if i != mode]
    result = result.reshape(new_shape)
    inverse = np.argsort(order)
    return np.transpose(result, inverse)


def tucker_reconstruct(core: np.ndarray, factors: Sequence[np.ndarray]) -> np.ndarray:
    result = np.asarray(core)
    for mode, factor in enumerate(factors):
        result = mode_product(result, np.asarray(factor), mode)
    return result


def tucker_hosvd(tensor: np.ndarray, tucker_ranks: Sequence[int]):
    """Deterministic truncated HOSVD used by the Tucker-to-TT baseline."""
    tensor = np.asarray(tensor)
    ranks = _ranks(tucker_ranks, tensor.ndim, tensor.shape)
    factors = []
    for mode, rank in enumerate(ranks):
        unfolding = np.moveaxis(tensor, mode, 0).reshape(tensor.shape[mode], -1)
        u, _, _ = np.linalg.svd(unfolding, full_matrices=False)
        factors.append(u[:, :rank])

    core = tensor
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    return factors, core


def tt_reconstruct(cores: Sequence[np.ndarray]) -> np.ndarray:
    if not cores:
        raise ValueError("cores must not be empty")
    result = np.asarray(cores[0])
    for core in cores[1:]:
        result = np.tensordot(result, np.asarray(core), axes=([-1], [0]))
    if result.shape[0] != 1 or result.shape[-1] != 1:
        raise ValueError("TT boundary ranks must be one")
    return np.squeeze(result, axis=(0, -1))


def tt_svd(tensor: np.ndarray, tt_ranks: Sequence[int]) -> list[np.ndarray]:
    """Deterministic left-to-right TT-SVD with prescribed target ranks."""
    tensor = np.asarray(tensor)
    d = tensor.ndim
    if d < 2:
        raise ValueError("TT-SVD requires an order >= 2 tensor")
    internal = tuple(int(v) for v in tt_ranks)
    if len(internal) != d - 1 or any(v <= 0 for v in internal):
        raise ValueError("tt_ranks must contain d-1 positive entries")

    cores: list[np.ndarray] = []
    current = tensor.copy()
    left_rank = 1
    for mode in range(d - 1):
        mode_size = tensor.shape[mode]
        matrix = current.reshape(left_rank * mode_size, -1)
        u, singular, vh = np.linalg.svd(matrix, full_matrices=False)
        target = min(internal[mode], u.shape[1])
        cores.append(u[:, :target].reshape(left_rank, mode_size, target))
        current = (singular[:target, None] * vh[:target, :]).reshape(
            (target,) + tensor.shape[mode + 1:]
        )
        left_rank = target

    cores.append(current.reshape(left_rank, tensor.shape[-1], 1))
    return cores


def tucker_then_tt_svd(
    tensor: np.ndarray,
    tucker_ranks: Sequence[int],
    tt_ranks: Sequence[int],
):
    """First compute Tucker factors, then TT-SVD the Tucker core."""
    factors, core = tucker_hosvd(tensor, tucker_ranks)
    cores = tt_svd(core, tt_ranks)
    return factors, cores


def tucker_tt_reconstruct(factors: Sequence[np.ndarray], cores: Sequence[np.ndarray]):
    """Reconstruct a tensor from Tucker factors and TT cores of its core."""
    return tucker_reconstruct(tt_reconstruct(cores), factors)


def _rand_svd(a, rank, p, q, rng, reorthogonalize=True,
              fallback_rank_ratio=None, small_matrix_size=0):
    """Run the shared randomized SVD with a local reproducible seed."""
    state = np.random.get_state()
    np.random.seed(int(rng.integers(0, 2**31 - 1)))
    try:
        return randomized_svd(
            a, rank, p=p, q=q, reorthogonalize=reorthogonalize,
            on_fallback="ignore", fallback_rank_ratio=fallback_rank_ratio,
            small_matrix_size=small_matrix_size,
        )
    finally:
        np.random.set_state(state)


def randomized_tt_svd(tensor: np.ndarray, tt_ranks: Sequence[int], p: int = 5,
                      q: int = 1, seed: int | None = None,
                      reorthogonalize: bool = True,
                      fallback_rank_ratio=None, small_matrix_size: int = 0):
    """Target-rank randomized TT-SVD, processed from the last mode leftward.

    At split ``1:j | j+1:d`` the right singular subspace is obtained by
    applying randomized SVD to the transpose of the unfolding.  This is the
    matrix form of the right-to-left randomized TT-SVD construction.
    """
    tensor = np.asarray(tensor)
    d = tensor.ndim
    if d < 2:
        raise ValueError("TT-SVD requires an order >= 2 tensor")
    internal = tuple(int(v) for v in tt_ranks)
    if len(internal) != d - 1 or any(v <= 0 for v in internal):
        raise ValueError("tt_ranks must contain d-1 positive entries")
    ranks = (1,) + internal + (1,)
    rng = np.random.default_rng(seed)
    cores: list[np.ndarray | None] = [None] * d
    current = tensor
    right_rank = 1

    for j in range(d - 1, 0, -1):
        left_shape = current.shape[:j]
        n_j = current.shape[j]
        left_dim = int(np.prod(left_shape))
        right_dim = int(n_j * right_rank)
        matrix = current.reshape(left_dim, right_dim)
        target = min(ranks[j], left_dim, right_dim)
        # SVD(matrix.T): U_t are the right singular vectors of matrix.
        U_t, singular, Vh_t = _rand_svd(
            matrix.T, target, p, q, rng, reorthogonalize,
            fallback_rank_ratio, small_matrix_size,
        )
        left_factor = Vh_t.T * singular[np.newaxis, :]
        core = U_t.T.reshape(target, n_j, right_rank)
        cores[j] = core
        current = left_factor.reshape(*left_shape, target)
        right_rank = target

    cores[0] = current.reshape(1, tensor.shape[0], right_rank)
    return [np.asarray(core) for core in cores]


def pstt(tensor: np.ndarray, tt_ranks: Sequence[int], p: int = 5,
         q: int = 0, seed: int | None = None) -> list[np.ndarray]:
    """PSTT with optional power iterations; q=0 is Algorithm 3.2.

    Each prefix unfolding is sketched independently, followed by a
    column-pivoted QR.  The resulting prefix bases are then assembled into
    TT cores.  The implementation uses the two-pass formulation: the final
    core is obtained from ``Q_{d-1}^T X_{d-1}``.
    """
    if q < 0:
        raise ValueError("q must be nonnegative")
    tensor = np.asarray(tensor)
    d = tensor.ndim
    if d < 2:
        raise ValueError("PSTT requires an order >= 2 tensor")
    ranks = tuple(int(v) for v in tt_ranks)
    if len(ranks) != d - 1 or any(v <= 0 for v in ranks):
        raise ValueError("tt_ranks must contain d-1 positive entries")
    rng = np.random.default_rng(seed)
    bases: list[np.ndarray] = []

    # Q_j approximates the column space of the j-th prefix unfolding.
    for j, rank in enumerate(ranks, start=1):
        left_dim = int(np.prod(tensor.shape[:j]))
        right_dim = int(np.prod(tensor.shape[j:]))
        unfolding = np.transpose(tensor, tuple(range(j)) + tuple(range(j, d))).reshape(left_dim, right_dim)
        sketch_width = min(rank + int(p), right_dim)
        phi = rng.standard_normal((right_dim, sketch_width))
        sketch = unfolding @ phi
        # Match t3_compare.py: reduced, non-pivoted QR.
        q_full, _ = np.linalg.qr(sketch, mode="reduced")
        for _ in range(int(q)):
            v, _ = np.linalg.qr(unfolding.T @ q_full, mode="reduced")
            q_full, _ = np.linalg.qr(unfolding @ v, mode="reduced")
        bases.append(q_full[:, :min(rank, q_full.shape[1])])

    cores: list[np.ndarray] = []
    first_rank = bases[0].shape[1]
    cores.append(bases[0].reshape(1, tensor.shape[0], first_rank))

    for k in range(1, d - 1):
        left_rank = bases[k - 1].shape[1]
        right_rank = bases[k].shape[1]
        prefix_dim = int(np.prod(tensor.shape[:k]))
        q_next = bases[k].reshape(prefix_dim, tensor.shape[k] * right_rank)
        w = bases[k - 1].T @ q_next
        cores.append(w.reshape(left_rank, tensor.shape[k], right_rank))

    last_rank = bases[-1].shape[1]
    final_left_dim = int(np.prod(tensor.shape[:-1]))
    final_unfolding = tensor.reshape(final_left_dim, tensor.shape[-1])
    last = bases[-1].T @ final_unfolding
    cores.append(last.reshape(last_rank, tensor.shape[-1], 1))
    return cores


def randomized_hosvd(tensor: np.ndarray, tucker_ranks: Sequence[int], p: int = 5,
                     q: int = 1, seed: int | None = None,
                     reorthogonalize: bool = True,
                     fallback_rank_ratio=None, small_matrix_size: int = 0):
    """Randomized truncated HOSVD (R-HOSVD)."""
    tensor = np.asarray(tensor)
    ranks = _ranks(tucker_ranks, tensor.ndim, tensor.shape)
    rng = np.random.default_rng(seed)
    factors = []
    for mode, rank in enumerate(ranks):
        order = [mode] + [i for i in range(tensor.ndim) if i != mode]
        unfolding = np.transpose(tensor, order).reshape(tensor.shape[mode], -1)
        u, _, _ = _rand_svd(
            unfolding, rank, p, q, rng, reorthogonalize,
            fallback_rank_ratio, small_matrix_size,
        )
        factors.append(u[:, :rank])
    core = tensor
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    return factors, core


def randomized_sthosvd(tensor: np.ndarray, tucker_ranks: Sequence[int], p: int = 5,
                       q: int = 1, order: Sequence[int] | None = None,
                       seed: int | None = None, reorthogonalize: bool = True,
                       fallback_rank_ratio=None, small_matrix_size: int = 0):
    """Randomized sequentially truncated HOSVD (R-STHOSVD)."""
    tensor = np.asarray(tensor)
    ranks = _ranks(tucker_ranks, tensor.ndim, tensor.shape)
    process_order = tuple(range(tensor.ndim)) if order is None else tuple(order)
    if sorted(process_order) != list(range(tensor.ndim)):
        raise ValueError("order must be a permutation of tensor modes")
    rng = np.random.default_rng(seed)
    core = tensor.copy()
    factors: list[np.ndarray | None] = [None] * tensor.ndim
    for mode in process_order:
        unfolding = np.moveaxis(core, mode, 0).reshape(core.shape[mode], -1)
        u, _, _ = _rand_svd(
            unfolding, ranks[mode], p, q, rng, reorthogonalize,
            fallback_rank_ratio, small_matrix_size,
        )
        factor = u[:, :ranks[mode]]
        factors[mode] = factor
        core = mode_product(core, factor.T, mode)
    return [np.asarray(factor) for factor in factors], core


def randomized_hooI(tensor: np.ndarray, tucker_ranks: Sequence[int], p: int = 5,
                    q: int = 1, max_iter: int = 5, tol: float = 1e-6,
                    seed: int | None = None, reorthogonalize: bool = True,
                    fallback_rank_ratio=None, small_matrix_size: int = 0):
    """Random-projection HOOI (RP-HOOI) with target Tucker ranks."""
    tensor = np.asarray(tensor)
    ranks = _ranks(tucker_ranks, tensor.ndim, tensor.shape)
    rng = np.random.default_rng(seed)
    factors, _ = randomized_hosvd(
        tensor, ranks, p, q, int(rng.integers(0, 2**31 - 1)),
        reorthogonalize, fallback_rank_ratio, small_matrix_size,
    )

    for _ in range(max(1, int(max_iter))):
        previous = [factor.copy() for factor in factors]
        for mode, rank in enumerate(ranks):
            projected = tensor
            for other, factor in enumerate(factors):
                if other != mode:
                    projected = mode_product(projected, factor.T, other)
            unfolding = np.moveaxis(projected, mode, 0).reshape(projected.shape[mode], -1)
            u, _, _ = _rand_svd(
                unfolding, rank, p, q, rng, reorthogonalize,
                fallback_rank_ratio, small_matrix_size,
            )
            factors[mode] = u[:, :rank]
        change = max(
            float(np.linalg.norm(factors[i] @ factors[i].T - previous[i] @ previous[i].T))
            for i in range(tensor.ndim)
        )
        if change <= tol:
            break

    core = tensor
    for mode, factor in enumerate(factors):
        core = mode_product(core, factor.T, mode)
    return factors, core


# Lower-case spelling is easier to discover and avoids confusing the final
# capital ``I`` in HOOI with a lower-case ``l`` in some editors.
randomized_hooi = randomized_hooI


__all__ = [
    "mode_product", "tucker_reconstruct", "tucker_hosvd",
    "tt_reconstruct", "tt_svd", "tucker_then_tt_svd",
    "tucker_tt_reconstruct", "randomized_tt_svd",
    "randomized_hosvd", "randomized_sthosvd",
    "randomized_hooI", "randomized_hooi", "pstt",
]
