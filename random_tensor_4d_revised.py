"""
Section 7.1 Random Tensor experiment (Modified for 4D)
Dense T3-SVD vs Dense T3-rSVD

张量形式：
    T ∈ R^{N × N × N × N}
        共 4 个 N 模式（4维张量）

修改：
    1. 维度从 5 维改为 4 维（去掉 M 维度）
    2. N 从 4 到 80，步长 4
    3. 使用 float32 减少内存
    4. 添加内存优化和垃圾回收
"""

import os
import time
import itertools
import warnings
import math
import gc
import csv

import numpy as np
import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

# ============================================================
# 中文显示和负号设置
# ============================================================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams['axes.unicode_minus'] = True
plt.rcParams['mathtext.default'] = 'regular'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['font.size'] = 11


# ============================================================
# T3-SVD / T3-rSVD
# ============================================================

from dense_t3svd_fixed import (
    dense_t3svd_deterministic,
    dense_t3svd_randomized,
)


# ============================================================
# T3 reconstruction
# ============================================================

from reconstruct_t3 import reconstruct_t3


# ============================================================
# 1. 前 k 个模式对称化
# ============================================================

def symmetrize_first_k_modes(A, k):
    """
    对张量 A 的前 k 个模式进行完全对称化。
    """
    perms = list(itertools.permutations(range(k)))
    out = np.zeros_like(A, dtype=np.float32)
    for perm in perms:
        axes = list(perm) + list(range(k, A.ndim))
        out += np.transpose(A, axes)
    out /= math.factorial(k)
    return out


# ============================================================
# 2. 随机张量生成 (4维)
# ============================================================

def generate_random_tensor_4d(
        N=30,
        seed=2026,
        dtype=np.float32
):
    """
    生成 4 维随机张量 T ∈ R^{N × N × N × N}

    第一步：A ~ N(0,1)
    第二步：对前 4 个模式进行完全对称化
    第三步：使用 C[i,i] = i^{-2} 进行预条件缩放
    """
    k = 4  # 固定为 4 维
    shape = (N,) * k

    rng = np.random.default_rng(seed)

    print()
    print('-' * 70)
    print('生成 4D Random Tensor')
    print(f'N = {N}')
    print(f'shape = {shape}')

    num_elements = np.prod(shape)
    print(f'number of elements = {num_elements:,}')

    memory_gb = num_elements * np.dtype(dtype).itemsize / 1024**3
    print(f'memory requirement ({dtype.__name__}) = {memory_gb:.2f} GB')

    t0 = time.perf_counter()

    # Step 1: A ~ N(0,1)
    A = rng.standard_normal(shape, dtype=dtype)

    # Step 2: 完全对称化
    Asym = symmetrize_first_k_modes(A, k)
    del A
    gc.collect()

    # Step 3: 预条件缩放 C[i,i] = i^{-2}
    w = np.arange(1, N + 1, dtype=dtype) ** (-2.0)
    T = Asym
    for mode in range(k):
        sh = [1] * T.ndim
        sh[mode] = N
        T = T * w.reshape(sh)
    del Asym
    gc.collect()

    generation_time = time.perf_counter() - t0

    print(f'generation time = {generation_time:.6f} s')
    print(f'||T||_F = {np.linalg.norm(T.ravel()):.6e}')
    print(f'min(T) = {T.min():.6e}')
    print(f'max(T) = {T.max():.6e}')

    return T


# ============================================================
# 3. Relative Frobenius Error
# ============================================================

def frobenius_error(U, G, T):
    """Relative Frobenius reconstruction error"""
    T_hat = reconstruct_t3(U, G)
    if T_hat.shape != T.shape:
        raise RuntimeError(
            f'reconstruction shape {T_hat.shape} != tensor shape {T.shape}'
        )
    numerator = np.linalg.norm((T - T_hat).ravel())
    denominator = max(np.linalg.norm(T.ravel()), 1e-30)
    return numerator / denominator


# ============================================================
# 4. Relative Forward Error (4维版本)
# ============================================================

def forward_error_4d(
        U,
        G,
        T,
        nt,
        seed
):
    """
    Forward Error for 4D tensor.
    对随机向量 x ~ N(0,I_N)，计算 y(T) = T(x,x,x,x)
    """
    T_hat = reconstruct_t3(U, G)

    if T_hat.shape != T.shape:
        raise ValueError(f'T.shape={T.shape}, T_hat.shape={T_hat.shape}')

    if T.ndim != 4:
        raise ValueError(f'T 应为 4 阶张量，当前 T.ndim={T.ndim}')

    N = T.shape[0]
    k = 4

    numerator = 0.0
    denominator = 0.0
    rng = np.random.default_rng(seed)

    for sample in range(nt):
        x = rng.standard_normal(N)

        # 原始张量
        a = T
        for _ in range(k):
            a = np.tensordot(x, a, axes=(0, 0))

        # 重建张量
        ahat = T_hat
        for _ in range(k):
            ahat = np.tensordot(x, ahat, axes=(0, 0))

        diff = a - ahat
        numerator += np.dot(diff.ravel(), diff.ravel())
        denominator += np.dot(a.ravel(), a.ravel())

    if denominator <= 0:
        return 0.0
    return np.sqrt(numerator / denominator)


# ============================================================
# 5. T3 分解
# ============================================================

def decompose(
        T,
        n,
        r,
        method='det',
        p=5,
        q=0
):
    """执行 Dense T3-SVD 或 Dense T3-rSVD"""
    t0 = time.perf_counter()

    if method == 'det':
        U, G, time_info = dense_t3svd_deterministic(
            T, n, r, return_time=True
        )
    elif method == 'rand':
        # 与 Example 3 使用同一修正版 randomized SVD 实现。
        # 主实验保留 hybrid/fallback 机制，评价实际算法性能。
        U, G, time_info, diagnostics = dense_t3svd_randomized(
            T, n, r, p=p, q=q,
            return_time=True,
            return_diagnostics=True,
            reorthogonalize=True,
            on_fallback='ignore',
            fallback_rank_ratio='auto',
            small_matrix_size=128,
        )
    else:
        raise ValueError(f'Unknown method: {method}')

    elapsed = time_info.get('total', time.perf_counter() - t0)
    return U, G, elapsed


# ============================================================
# 6. 单个张量规模实验
# ============================================================

def run_single_size_experiment(
        N,
        tucker_rank,
        tt_rank,
        p,
        q,
        p2,
        q2,
        nt,
        seed,
        dtype=np.float32
):
    """对一个具体张量规模进行实验"""

    print()
    print('=' * 78)
    print(f'当前张量规模: N={N}')
    print(f'shape = {(N,) * 4}')
    print('=' * 78)

    # 生成张量
    T = generate_random_tensor_4d(
        N=N,
        seed=seed,
        dtype=dtype
    )

    # Tucker ranks (4个模式)
    n = tuple([min(tucker_rank, N)] * 4)

    # TT ranks (3个内部秩)
    r = tuple([min(tt_rank, N)] * 3)

    print()
    print(f'Tucker ranks n = {n}')
    print(f'TT ranks r = {(1,) + r + (1,)}')

    rows = []
    methods = [
        ('Dense T3-SVD', 'det', 0, 0),
        (f'Dense T3-rSVD (p={p},q={q})', 'rand', p, q),
        (f'Dense T3-rSVD (p={p2},q={q2})', 'rand', p2, q2)
    ]

    for name, method, pp, qq in methods:
        print()
        print(f'>>> {name}')

        try:
            U, G, cpu_time = decompose(T, n, r, method=method, p=pp, q=qq)
            print(f'CPU time = {cpu_time:.6f} s')

            ef = frobenius_error(U, G, T)
            print(f'Relative Frobenius Error = {ef:.6e}')

            ff = forward_error_4d(U, G, T, nt=nt, seed=seed + 1)
            print(f'Relative Forward Error = {ff:.6e}')

            rows.append({
                'name': name,
                'time': cpu_time,
                'frobenius_error': ef,
                'forward_error': ff
            })

            # 释放内存
            del U, G
            gc.collect()

        except Exception as e:
            print(f'ERROR: {name} failed')
            print(f'错误信息: {e}')
            import traceback
            traceback.print_exc()
            rows.append({
                'name': name,
                'time': np.nan,
                'frobenius_error': np.nan,
                'forward_error': np.nan
            })

    # 释放张量
    del T
    gc.collect()

    return {
        'N': N,
        'shape': (N,) * 4,
        'num_elements': np.prod((N,) * 4),
        'rows': rows
    }


# ============================================================
# 7. 主实验程序
# ============================================================

def run_experiment(
        size_list=None,
        tucker_rank=6,
        tt_rank=4,
        p=5,
        q=0,
        p2=10,
        q2=1,
        nt=200,
        seed=2026,
        output_dir='random_tensor_4d_results',
        dtype=np.float32,
        max_memory_gb=8.0
):
    """主实验程序"""

    if size_list is None:
        # 内存受限版本：N=5,10,...,45
        size_list = list(range(5, 46, 5))

    os.makedirs(output_dir, exist_ok=True)

    print()
    print('=' * 80)
    print('4D Random Tensor: Dense T3-SVD vs Dense T3-rSVD')
    print('=' * 80)

    print()
    print('实验设置：')
    print(f'N = {size_list}')
    print(f'Tucker rank = {tucker_rank}')
    print(f'TT rank = {tt_rank}')
    print(f'rSVD 1: p={p}, q={q}')
    print(f'rSVD 2: p={p2}, q={q2}')
    print(f'Forward error samples = {nt}')
    print(f'dtype = {dtype.__name__}')
    print(f'max_memory_gb = {max_memory_gb} GB')

    # 打印内存预估
    print()
    print('=' * 80)
    print('内存预估:')
    print('=' * 80)
    print(f'{"N":>6} {"Shape":>30} {"Elements":>16} {"Memory (GB)":>14} {"Status":>10}')
    print('-' * 80)

    valid_size_list = []
    for N in size_list:
        shape = (N,) * 4
        num_elements = np.prod(shape)
        memory_gb = num_elements * np.dtype(dtype).itemsize / 1024**3
        if memory_gb < max_memory_gb:
            status = '✅ 将运行'
            valid_size_list.append(N)
        else:
            status = f'❌ 跳过 ({memory_gb:.1f}GB > {max_memory_gb}GB)'
        print(f'{N:>6} {str(shape):>30} {num_elements:>16,} {memory_gb:>13.2f} {status:>10}')

    print('=' * 80)
    print(f'将运行 N = {valid_size_list}')
    print('=' * 80)

    all_results = []

    for idx, N in enumerate(valid_size_list):
        print()
        print()
        print(f'################ Experiment {idx + 1}/{len(valid_size_list)} ################')

        result = run_single_size_experiment(
            N=N,
            tucker_rank=tucker_rank,
            tt_rank=tt_rank,
            p=p,
            q=q,
            p2=p2,
            q2=q2,
            nt=nt,
            seed=seed,
            dtype=dtype
        )
        all_results.append(result)

        # 每次实验后强制垃圾回收
        gc.collect()

    # ========================================================
    # 整理实验数据
    # ========================================================

    print()
    print('=' * 80)
    print('所有实验完成')
    print('=' * 80)

    names = [
        'Dense T3-SVD',
        f'Dense T3-rSVD (p={p},q={q})',
        f'Dense T3-rSVD (p={p2},q={q2})'
    ]

    times = {name: [] for name in names}
    frob_errors = {name: [] for name in names}
    forward_errors = {name: [] for name in names}
    tensor_elements = []
    tensor_N = []
    tensor_shapes = []

    for result in all_results:
        tensor_N.append(result['N'])
        tensor_elements.append(result['num_elements'])
        tensor_shapes.append(result['shape'])

        for row in result['rows']:
            name = row['name']
            times[name].append(row['time'])
            frob_errors[name].append(row['frobenius_error'])
            forward_errors[name].append(row['forward_error'])

    tensor_N = np.array(tensor_N, dtype=float)
    tensor_elements = np.array(tensor_elements, dtype=float)

    # ========================================================
    # 打印结果汇总（包含三列误差）
    # ========================================================

    print()
    print('=' * 130)
    print('实验结果汇总')
    print('=' * 130)
    print(f'{"N":>6} {"Elements":>16} {"Det Time":>14} {"rSVD1 Time":>14} {"rSVD2 Time":>14} {"Det Error":>16} {"rSVD1 Error":>16} {"rSVD2 Error":>16}')
    print('-' * 130)

    for i, result in enumerate(all_results):
        rows = result['rows']
        det = rows[0]
        rand1 = rows[1]
        rand2 = rows[2]
        N = result['N']
        elements = result['num_elements']

        print(f'{N:>6} {elements:>16,} {det["time"]:>14.6f} {rand1["time"]:>14.6f} {rand2["time"]:>14.6f} {det["frobenius_error"]:>16.6e} {rand1["frobenius_error"]:>16.6e} {rand2["frobenius_error"]:>16.6e}')

    # ========================================================
    # 输出误差表：CSV + LaTeX
    # ========================================================

    error_csv = os.path.join(output_dir, 'error_table_4d.csv')
    with open(error_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow([
            'N', 'Elements',
            'T3-SVD Frobenius', 'T3-rSVD(5,0) Frobenius', 'T3-rSVD(10,1) Frobenius',
            'T3-SVD Forward', 'T3-rSVD(5,0) Forward', 'T3-rSVD(10,1) Forward'
        ])
        for result in all_results:
            rows = result['rows']
            writer.writerow([
                result['N'], result['num_elements'],
                f"{rows[0]['frobenius_error']:.8e}",
                f"{rows[1]['frobenius_error']:.8e}",
                f"{rows[2]['frobenius_error']:.8e}",
                f"{rows[0]['forward_error']:.8e}",
                f"{rows[1]['forward_error']:.8e}",
                f"{rows[2]['forward_error']:.8e}",
            ])
    print(f'误差 CSV 表保存到：{error_csv}')

    error_tex = os.path.join(output_dir, 'error_table_4d.tex')
    with open(error_tex, 'w', encoding='utf-8') as f:
        f.write('\\begin{table}[H]\n')
        f.write('\\centering\n')
        f.write('\\caption{4D random tensor experiment: relative Frobenius and forward errors.}\n')
        f.write('\\label{tab:random_tensor_errors}\n')
        f.write('\\resizebox{\\textwidth}{!}{%\n')
        f.write('\\begin{tabular}{c|ccc|ccc}\n')
        f.write('\\hline\n')
        f.write('$N$ & \\multicolumn{3}{c|}{Relative Frobenius error} & '
                '\\multicolumn{3}{c}{Relative forward error} \\\\\n')
        f.write(' & T3-SVD & rSVD $(5,0)$ & rSVD $(10,1)$ '
                '& T3-SVD & rSVD $(5,0)$ & rSVD $(10,1)$ \\\\\n')
        f.write('\\hline\n')
        for result in all_results:
            rows = result['rows']
            f.write(
                f"{result['N']} & "
                f"{rows[0]['frobenius_error']:.3e} & {rows[1]['frobenius_error']:.3e} & {rows[2]['frobenius_error']:.3e} & "
                f"{rows[0]['forward_error']:.3e} & {rows[1]['forward_error']:.3e} & {rows[2]['forward_error']:.3e} \\\\\n"
            )
        f.write('\\hline\n')
        f.write('\\end{tabular}%\n')
        f.write('}\n')
        f.write('\\end{table}\n')
    print(f'LaTeX 误差表保存到：{error_tex}')

    # ========================================================
    # 计算 Speedup
    # ========================================================

    speedups_1 = []
    speedups_2 = []

    for i in range(len(all_results)):
        t_det = times[names[0]][i]
        t_rand1 = times[names[1]][i]
        t_rand2 = times[names[2]][i]

        if np.isfinite(t_det) and np.isfinite(t_rand1) and t_rand1 > 0:
            speedups_1.append(t_det / t_rand1)
        else:
            speedups_1.append(np.nan)

        if np.isfinite(t_det) and np.isfinite(t_rand2) and t_rand2 > 0:
            speedups_2.append(t_det / t_rand2)
        else:
            speedups_2.append(np.nan)

    # ========================================================
    # 保存数据
    # ========================================================

    np.savez(
        os.path.join(output_dir, 'size_scaling_results_4d.npz'),
        N=tensor_N,
        tensor_elements=tensor_elements,
        shapes=np.array(tensor_shapes, dtype=object),
        deterministic_time=np.array(times[names[0]]),
        rand1_time=np.array(times[names[1]]),
        rand2_time=np.array(times[names[2]]),
        rand1_speedup=np.array(speedups_1),
        rand2_speedup=np.array(speedups_2),
        deterministic_frobenius_error=np.array(frob_errors[names[0]]),
        rand1_frobenius_error=np.array(frob_errors[names[1]]),
        rand2_frobenius_error=np.array(frob_errors[names[2]]),
        deterministic_forward_error=np.array(forward_errors[names[0]]),
        rand1_forward_error=np.array(forward_errors[names[1]]),
        rand2_forward_error=np.array(forward_errors[names[2]])
    )

    print()
    print(f'实验数据保存到：{output_dir}/size_scaling_results_4d.npz')

    # ========================================================
    # 绘图
    # ========================================================

    plot_cpu_time_vs_size(tensor_N, times, names, output_dir)
    plot_cpu_time_log_vs_size(tensor_N, times, names, output_dir)
    plot_frobenius_error_vs_size(tensor_N, frob_errors, names, output_dir)
    plot_forward_error_vs_size(tensor_N, forward_errors, names, output_dir)
    plot_speedup_vs_size(tensor_N, speedups_1, speedups_2, names, output_dir)

    print()
    print('=' * 80)
    print('全部实验和绘图完成！')
    print('=' * 80)
    print(f'结果目录：{os.path.abspath(output_dir)}')

    return all_results


# ============================================================
# 绘图函数
# ============================================================

def plot_cpu_time_vs_size(tensor_N, times, names, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))
    markers = ['o-', 's-', '^-']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    for i, name in enumerate(names):
        time_vals = np.array(times[name])
        valid_mask = np.isfinite(time_vals)
        if np.any(valid_mask):
            ax.plot(tensor_N[valid_mask], time_vals[valid_mask], markers[i],
                   linewidth=2.5, markersize=8, label=name, color=colors[i])
    ax.set_xlabel('tensor size N', fontsize=13, fontweight='bold')
    ax.set_ylabel('CPU Time (s)', fontsize=13, fontweight='bold')
    ax.set_title('4D Random Tensor: CPU Time vs Tensor Size', fontsize=14, fontweight='bold')
    step = max(1, len(tensor_N) // 10)
    ax.set_xticks(tensor_N[::step])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'cpu_time_vs_tensor_size.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('保存：cpu_time_vs_tensor_size.png')


def plot_cpu_time_log_vs_size(tensor_N, times, names, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))
    markers = ['o-', 's-', '^-']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    for i, name in enumerate(names):
        time_vals = np.array(times[name])
        valid_mask = np.isfinite(time_vals) & (time_vals > 0)
        if np.any(valid_mask):
            ax.semilogy(tensor_N[valid_mask], time_vals[valid_mask], markers[i],
                       linewidth=2.5, markersize=8, label=name, color=colors[i])
    ax.set_xlabel('tensor size N', fontsize=13, fontweight='bold')
    ax.set_ylabel('CPU Time (s, log scale)', fontsize=13, fontweight='bold')
    ax.set_title('4D Random Tensor: CPU Time vs Tensor Size (Log Scale)', fontsize=14, fontweight='bold')
    step = max(1, len(tensor_N) // 10)
    ax.set_xticks(tensor_N[::step])
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'cpu_time_log_vs_tensor_size.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('保存：cpu_time_log_vs_tensor_size.png')


def plot_frobenius_error_vs_size(tensor_N, errors, names, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))
    markers = ['o-', 's-', '^-']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    for i, name in enumerate(names):
        error_vals = np.array(errors[name])
        valid_mask = np.isfinite(error_vals) & (error_vals > 0)
        if np.any(valid_mask):
            ax.semilogy(tensor_N[valid_mask], error_vals[valid_mask], markers[i],
                       linewidth=2.5, markersize=8, label=name, color=colors[i])
    ax.set_xlabel('tensor size N', fontsize=13, fontweight='bold')
    ax.set_ylabel('Relative Frobenius Error', fontsize=13, fontweight='bold')
    ax.set_title('4D Random Tensor: Frobenius Error vs Tensor Size', fontsize=14, fontweight='bold')
    step = max(1, len(tensor_N) // 10)
    ax.set_xticks(tensor_N[::step])
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    from matplotlib.ticker import ScalarFormatter
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-4, 4))
    ax.yaxis.set_major_formatter(formatter)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'frobenius_error_vs_tensor_size.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('保存：frobenius_error_vs_tensor_size.png')


def plot_forward_error_vs_size(tensor_N, errors, names, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))
    markers = ['o-', 's-', '^-']
    colors = ['#2ecc71', '#3498db', '#e74c3c']
    for i, name in enumerate(names):
        error_vals = np.array(errors[name])
        valid_mask = np.isfinite(error_vals) & (error_vals > 0)
        if np.any(valid_mask):
            ax.semilogy(tensor_N[valid_mask], error_vals[valid_mask], markers[i],
                       linewidth=2.5, markersize=8, label=name, color=colors[i])
    ax.set_xlabel('tensor size N', fontsize=13, fontweight='bold')
    ax.set_ylabel('Relative Forward Error', fontsize=13, fontweight='bold')
    ax.set_title('4D Random Tensor: Forward Error vs Tensor Size', fontsize=14, fontweight='bold')
    step = max(1, len(tensor_N) // 10)
    ax.set_xticks(tensor_N[::step])
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3, linestyle='--')
    from matplotlib.ticker import ScalarFormatter
    formatter = ScalarFormatter(useMathText=True)
    formatter.set_scientific(True)
    formatter.set_powerlimits((-4, 4))
    ax.yaxis.set_major_formatter(formatter)
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'forward_error_vs_tensor_size.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('保存：forward_error_vs_tensor_size.png')


def plot_speedup_vs_size(tensor_N, speedup1, speedup2, names, output_dir):
    fig, ax = plt.subplots(figsize=(12, 7))
    valid_mask1 = np.isfinite(speedup1)
    if np.any(valid_mask1):
        ax.plot(tensor_N[valid_mask1], np.array(speedup1)[valid_mask1], 's-',
               linewidth=2.5, markersize=8, label=names[1], color='#3498db')
    valid_mask2 = np.isfinite(speedup2)
    if np.any(valid_mask2):
        ax.plot(tensor_N[valid_mask2], np.array(speedup2)[valid_mask2], '^-',
               linewidth=2.5, markersize=8, label=names[2], color='#e74c3c')
    ax.axhline(y=1.0, linestyle='--', linewidth=2, color='gray', label='Speedup = 1')
    ax.set_xlabel('tensor size N', fontsize=13, fontweight='bold')
    ax.set_ylabel('Speedup (×)', fontsize=13, fontweight='bold')
    ax.set_title('4D Random Tensor: Speedup vs Tensor Size', fontsize=14, fontweight='bold')
    step = max(1, len(tensor_N) // 10)
    ax.set_xticks(tensor_N[::step])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    fig.savefig(os.path.join(output_dir, 'speedup_vs_tensor_size.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)
    print('保存：speedup_vs_tensor_size.png')


# ============================================================
# Main
# ============================================================

if __name__ == '__main__':

    # 4维张量，内存受限版本：N=5,10,...,45，float32
    size_list_4d = list(range(5, 46, 5))

    print("=" * 80)
    print("4D 随机张量实验")
    print(f"N 范围: {size_list_4d[0]} 到 {size_list_4d[-1]}, 步长 5")
    print("数据类型: float32 (内存优化)")
    print("=" * 80)

    run_experiment(
        size_list=size_list_4d,
        tucker_rank=6,
        tt_rank=4,
        p=5,
        q=0,
        p2=10,
        q2=1,
        nt=200,
        seed=2026,
        output_dir='random_tensor_4d_results',
        dtype=np.float32,
        max_memory_gb=8.0
    )