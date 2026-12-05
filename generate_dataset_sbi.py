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
    Simulate one trajectory and extract continuous multiscale state pairs:
    1. Use the fine-grained sim_dt step in the EM integrator for stable integration.
    2. Start from the non-equilibrium x_0 ~ Uniform(Simplex) distribution.
    3. Continuously sample stride multiplier m (including floating-point log-uniform values)
       and extract pairs with time span tau = m * base_dt.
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

    # Each worker has independent randon flow under multi-process
    if seed is not None:
        np.random.seed(seed)

    # 1. Initialize SDE simulator
    sim = DirichletDiffusionSimulator(
        theta=theta_drift,
        alpha=np.array(alpha_vec, dtype=np.float64)
    )

    # 2. Sample unsteady state initial points x_0 ~ Dirichlet(1, ..., 1)
    start_x = sample_uniform_simplex(sim.dimension)

    # 3. High accuracy numerical integration with EM simulator
    X_traj, _, _, _ = sim.simulate(
        trange=trange,
        dt=sim_dt,
        start=start_x,
        implicit=implicit,
        return_triplets=False
    )

    # 4. Draw sample pairs with continous time span tau = m * base_dt from trajectory
    x_t, x_next, tau = extract_multi_horizon_pairs(
        X_traj=X_traj,
        dt=sim_dt,
        min_stride=min_stride,
        max_stride=max_stride,
        num_pairs=pairs_per_traj,
        stride_sampling=stride_sampling,
        base_dt=base_dt
    )

    # 5. Assemble paramter vector: theta = [theta_drift, alpha_1, ..., alpha_d]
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
    Generate a continuous multiscale dataset for the SBI architecture:
    - Decoupled from preproc.py and built entirely from utility.py components.
    - Supports continuous floating-point stride multipliers m (for example, [1.0, 50.0])
      and log-uniform sampling.
    - Covers tau in [0.01, 0.50] by default so the model learns cross-scale transition
      densities directly without an expensive diffusion bridge.
    """
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    rng = np.random.default_rng(seed)

    total_pairs = num_trajectories * pairs_per_traj
    min_tau = min_stride * base_dt
    max_tau = max_stride * base_dt

    print("\n" + "=" * 68)
    print("      SBI Amortized NLE: Continuous Parameters and Multiscale SDE Dataset Generation")
    print("=" * 68)
    print(f"Process dimension d          : {dimension}")
    print(f"Independent trajectories     : {num_trajectories:,}")
    print(f"Pairs per trajectory         : {pairs_per_traj}")
    print(f"Total pairs                  : {total_pairs:,}")
    print("Parameter priors:")
    print(f"  - theta_drift              : [{theta_prior[0]}, {theta_prior[1]}] ({theta_sampling})")
    print(f"  - alpha (per dimension)    : [{alpha_prior[0]}, {alpha_prior[1]}] ({alpha_sampling})")
    print("Time scales and continuous strides:")
    print(f"  - EM integration step sim_dt: {sim_dt}")
    print(f"  - Reference step base_dt   : {base_dt}")
    print(f"  - Trajectory duration T    : {trange[1] - trange[0]}")
    print(f"  - Continuous stride range m: [{min_stride}, {max_stride}] (float)")
    print(f"  - Observation span tau     : [{min_tau:.4f}, {max_tau:.4f}] ({stride_sampling})")
    print(f"Save path                    : {save_path}")
    print("=" * 68 + "\n")

    # 1. Generate continuous parameters and random seeds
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

    # 2. Multi-process simulation & extraction
    x_t_list, x_next_list, theta_list, tau_list = [], [], [], []

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(_simulate_and_extract_job, tasks, chunksize=128),
            total=num_trajectories,
            desc="Simulating & Extracting"
        ))

    # 3. Aggregate the results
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

    # 4. Save in compressed format with metadata for the training and benchmark pipelines.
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
    print("SBI dataset generated successfully!")
    print(f"x_t shape          : {X_t.shape}")
    print(f"x_next shape       : {X_next.shape}")
    print(f"theta shape        : {Theta.shape}")
    print(f"tau shape          : {Tau.shape} (range: [{np.min(Tau):.4f}, {np.max(Tau):.4f}])")
    print(f"File size          : {file_size_mb:.2f} MB")
    print("=" * 68 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate an SBI multiscale continuous-stride SDE dataset")
    parser.add_argument("--num_trajectories", type=int, default=50000, help="Total number of simulated trajectories (default: 50000)")
    parser.add_argument("--pairs_per_traj", type=int, default=200, help="Number of pairs sampled per trajectory (default: 200, 10M pairs total)")
    parser.add_argument("--dimension", type=int, default=3, help="Simplex state dimension (default: 3)")
    parser.add_argument("--sim_dt", type=float, default=0.005, help="EM integration step size (default: 0.005)")
    parser.add_argument("--base_dt", type=float, default=0.01, help="Reference observation step size (default: 0.01)")
    parser.add_argument("--t_end", type=float, default=6.0, help="Trajectory duration T (default: 6.0)")
    parser.add_argument("--min_stride", type=float, default=1.0, help="Minimum continuous stride multiplier m_min (default: 1.0 -> tau=0.01)")
    parser.add_argument("--max_stride", type=float, default=50.0, help="Maximum continuous stride multiplier m_max (default: 50.0 -> tau=0.50)")
    parser.add_argument("--stride_sampling", type=str, default="log_uniform", choices=["uniform", "log_uniform"], help="Stride sampling distribution")
    parser.add_argument("--save_path", type=str, default="data/dirichlet_sde_sbi.npz", help="Output NPZ file path")
    parser.add_argument("--max_workers", type=int, default=None, help="Number of parallel worker processes")
    parser.add_argument("--seed", type=int, default=42, help="Global random seed")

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