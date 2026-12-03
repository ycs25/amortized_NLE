import os
import argparse
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm
from typing import Tuple, Optional, List

from simulation import DirichletDiffusionSimulator
from utility import sample_uniform_simplex, extract_multi_horizon_pairs


def _simulate_and_extract_job(args: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    单条轨迹模拟与连续多尺度状态对抽取任务:
    1. 在 EM 内部使用细颗粒微元步长 sim_dt 进行稳定数值积分
    2. 从非平衡态初始分布 x_0 ~ Unif(Simplex) 出发
    3. 连续采样步幅倍率 m (支持浮点 log_uniform)，提取跨度 tau = m * base_dt 的状态对
    """
    (
        theta_drift,
        alpha_vec,
        trange,
        sim_dt,
        base_dt,
        implicit,
        min_stride,
        max_stride,
        pairs_per_traj,
        stride_sampling,
        seed
    ) = args

    # 确保多进程下每个 worker 拥有独立的随机流
    if seed is not None:
        np.random.seed(seed)

    # 1. 初始化 SDE 模拟器
    sim = DirichletDiffusionSimulator(
        theta=theta_drift,
        alpha=np.array(alpha_vec, dtype=np.float64)
    )

    # 2. 采样非平衡态初始点 x_0 ~ Dirichlet(1, ..., 1)
    start_x = sample_uniform_simplex(sim.dimension)

    # 3. 内部高精度 EM 数值积分模拟
    X_traj, _, _, _ = sim.simulate(
        trange=trange,
        dt=sim_dt,
        start=start_x,
        implicit=implicit,
        return_triplets=False
    )

    # 4. 从轨迹中连续抽取跨度为 tau = m * base_dt 的多尺度样本对
    x_t, x_next, tau = extract_multi_horizon_pairs(
        X_traj=X_traj,
        dt=sim_dt,
        min_stride=min_stride,
        max_stride=max_stride,
        num_pairs=pairs_per_traj,
        stride_sampling=stride_sampling,
        base_dt=base_dt
    )

    # 5. 组装对应的参数向量 theta = [theta_drift, alpha_1, ..., alpha_d]
    full_theta = np.concatenate([[theta_drift], alpha_vec]).astype(np.float32)
    theta_mat = np.tile(full_theta, (len(tau), 1))

    return x_t, x_next, theta_mat, tau


def generate_sbi_dataset(
    num_trajectories: int = 50000,
    pairs_per_traj: int = 200,
    dimension: int = 3,
    theta_prior: Tuple[float, float] = (0.5, 6.0),
    alpha_prior: Tuple[float, float] = (0.5, 3.0),
    theta_sampling: str = "uniform",
    alpha_sampling: str = "uniform",
    trange: Tuple[float, float] = (0.0, 6.0),
    sim_dt: float = 0.005,
    base_dt: float = 0.01,
    min_stride: float = 1.0,
    max_stride: float = 50.0,
    stride_sampling: str = "log_uniform",
    implicit: float = 0.0,
    save_path: str = "data/dirichlet_sde_sbi.npz",
    max_workers: Optional[int] = None,
    seed: int = 42,
    dtype: type = np.float32
):
    """
    SBI 架构专用多尺度连续数据集生成器:
    - 解绑旧 preproc.py，完全复用 utility.py 核心组件
    - 支持连续浮点步幅倍率 m (如 m in [1.0, 50.0]) 与 log_uniform 采样
    - 默认覆盖 tau in [0.01, 0.50]，使模型直接学习跨尺度转移密度，无需高开销扩散桥
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    rng = np.random.default_rng(seed)

    total_pairs = num_trajectories * pairs_per_traj
    min_tau = min_stride * base_dt
    max_tau = max_stride * base_dt

    print("\n" + "=" * 68)
    print("      SBI Amortized NLE: 连续参数 & 连续多跨度 SDE 数据集生成")
    print("=" * 68)
    print(f"过程维度 d                : {dimension}")
    print(f"独立轨迹数 (Trajectories) : {num_trajectories:,}")
    print(f"每条轨迹采样对数 (Pairs)  : {pairs_per_traj}")
    print(f"最终样本总量 (Total Pairs): {total_pairs:,}")
    print("参数先验分布:")
    print(f"  - theta_drift           : [{theta_prior[0]}, {theta_prior[1]}] ({theta_sampling})")
    print(f"  - alpha (每维)          : [{alpha_prior[0]}, {alpha_prior[1]}] ({alpha_sampling})")
    print("时间尺度与连续步幅机制:")
    print(f"  - EM 内部积分步长 (sim_dt): {sim_dt}")
    print(f"  - 参考基准步长 (base_dt)  : {base_dt}")
    print(f"  - 轨迹总时长 (T)          : {trange[1] - trange[0]}")
    print(f"  - 连续步幅倍率 m 范围     : [{min_stride}, {max_stride}] (float)")
    print(f"  - 观测时间跨度 tau        : [{min_tau:.4f}, {max_tau:.4f}] ({stride_sampling})")
    print(f"保存路径                  : {save_path}")
    print("=" * 68 + "\n")

    # 1. 生成连续参数与独立子种子
    tasks: List[Tuple] = []
    worker_seeds = rng.integers(0, 2**31 - 1, size=num_trajectories)

    for i in range(num_trajectories):
        if theta_sampling == "log_uniform":
            theta_val = float(np.exp(rng.uniform(np.log(theta_prior[0]), np.log(theta_prior[1]))))
        else:
            theta_val = float(rng.uniform(theta_prior[0], theta_prior[1]))

        if alpha_sampling == "log_uniform":
            alpha_vec = np.exp(rng.uniform(np.log(alpha_prior[0]), np.log(alpha_prior[1]), size=dimension))
        else:
            alpha_vec = rng.uniform(alpha_prior[0], alpha_prior[1], size=dimension)

        tasks.append((
            theta_val,
            alpha_vec.tolist(),
            trange,
            sim_dt,
            base_dt,
            implicit,
            min_stride,
            max_stride,
            pairs_per_traj,
            stride_sampling,
            int(worker_seeds[i])
        ))

    # 2. 多进程并行数值积分与样本抽取
    x_t_list, x_next_list, theta_list, tau_list = [], [], [], []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(_simulate_and_extract_job, tasks, chunksize=128),
            total=num_trajectories,
            desc="Simulating & Extracting"
        ))

    # 3. 聚合结果
    for x_t_item, x_next_item, theta_item, tau_item in results:
        x_t_list.append(x_t_item)
        x_next_list.append(x_next_item)
        theta_list.append(theta_item)
        tau_list.append(tau_item)

    X_t = np.concatenate(x_t_list, axis=0).astype(dtype)
    X_next = np.concatenate(x_next_list, axis=0).astype(dtype)
    Theta = np.concatenate(theta_list, axis=0).astype(dtype)
    Tau = np.concatenate(tau_list, axis=0).astype(dtype)
    Log_Tau = np.log(np.maximum(Tau, 1e-8)).astype(dtype)

    # 4. 保存压缩格式（附带完整元数据供 train / benchmark 自动读取）
    np.savez_compressed(
        save_path,
        x_t=X_t,
        x_next=X_next,
        theta=Theta,
        tau=Tau,
        log_tau=Log_Tau,
        dt=np.float32(base_dt),
        sim_dt=np.float32(sim_dt),
        dimension=np.int32(dimension),
        min_stride=np.float32(min_stride),
        max_stride=np.float32(max_stride),
        theta_prior=np.array(theta_prior, dtype=np.float32),
        alpha_prior=np.array(alpha_prior, dtype=np.float32)
    )

    file_size_mb = os.path.getsize(save_path) / (1024 * 1024)
    print("\n" + "=" * 68)
    print("SBI 数据集生成完毕!")
    print(f"x_t 矩阵形状       : {X_t.shape}")
    print(f"x_next 矩阵形状    : {X_next.shape}")
    print(f"theta 矩阵形状     : {Theta.shape}")
    print(f"tau 矩阵形状       : {Tau.shape} (范围: [{np.min(Tau):.4f}, {np.max(Tau):.4f}])")
    print(f"文件大小           : {file_size_mb:.2f} MB")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SBI 多尺度连续步幅 SDE 数据集生成器")
    parser.add_argument("--num_trajectories", type=int, default=50000, help="模拟轨迹总数 (默认: 50000)")
    parser.add_argument("--pairs_per_traj", type=int, default=200, help="每条轨迹抽取的样本对数 (默认: 200, 总计 10M 对)")
    parser.add_argument("--dimension", type=int, default=3, help="Simplex 状态维度 (默认: 3)")
    parser.add_argument("--sim_dt", type=float, default=0.005, help="EM 内部微元积分步长 (默认: 0.005，兼顾高精度与连续步幅对齐)")
    parser.add_argument("--base_dt", type=float, default=0.01, help="参考观测单位步长 (默认: 0.01)")
    parser.add_argument("--t_end", type=float, default=6.0, help="模拟轨迹时长 T (默认: 6.0)")
    parser.add_argument("--min_stride", type=float, default=1.0, help="最小连续步幅倍率 m_min (默认: 1.0 -> tau=0.01)")
    parser.add_argument("--max_stride", type=float, default=50.0, help="最大连续步幅倍率 m_max (默认: 50.0 -> tau=0.50)")
    parser.add_argument("--stride_sampling", type=str, default="log_uniform", choices=["uniform", "log_uniform"], help="跨度抽样分布")
    parser.add_argument("--save_path", type=str, default="data/dirichlet_sde_sbi.npz", help="输出 npz 文件路径")
    parser.add_argument("--max_workers", type=int, default=None, help="并行工作进程数")
    parser.add_argument("--seed", type=int, default=42, help="全局随机种子")

    args = parser.parse_args()

    generate_sbi_dataset(
        num_trajectories=args.num_trajectories,
        pairs_per_traj=args.pairs_per_traj,
        dimension=args.dimension,
        theta_prior=(0.5, 6.0),
        alpha_prior=(0.5, 3.0),
        theta_sampling="uniform",
        alpha_sampling="uniform",
        trange=(0.0, args.t_end),
        sim_dt=args.sim_dt,
        base_dt=args.base_dt,
        min_stride=args.min_stride,
        max_stride=args.max_stride,
        stride_sampling=args.stride_sampling,
        save_path=args.save_path,
        max_workers=args.max_workers,
        seed=args.seed
    )