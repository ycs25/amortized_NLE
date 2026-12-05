import os
import json
import time
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from typing import List, Dict, Tuple, Union, Optional, Any
import numpy as np
from tqdm import tqdm
import torch

from simulation import DirichletDiffusionSimulator
from utility import pack_observations, sample_uniform_simplex
from inference import BayesianSDEInferencer


def prepare_transition_pairs(
    X_traj: np.ndarray,
    stride: int = 1,
    dt: float = 0.01,
    sample_mode: str = "subsampled",
    timestamps: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray, Union[float, np.ndarray]]:
    """
    Extract (x_t, x_next, tau) state-transition pairs from a continuous simulation trajectory.
    """
    if timestamps is not None:
        x_t = X_traj[:-1].astype(np.float32)
        x_next = X_traj[1:].astype(np.float32)
        tau_vec = np.maximum(timestamps[1:] - timestamps[:-1], 1e-6).astype(np.float32)
        return x_t, x_next, tau_vec

    tau_val = float(stride * dt)

    if sample_mode == "subsampled":
        sub_traj = X_traj[::stride]
        x_t = sub_traj[:-1].astype(np.float32)
        x_next = sub_traj[1:].astype(np.float32)
    elif sample_mode == "sliding":
        x_t = X_traj[:-stride].astype(np.float32)
        x_next = X_traj[stride:].astype(np.float32)
    elif sample_mode == "strided_window":
        step = max(1, stride // 4)
        x_t = X_traj[:-stride:step].astype(np.float32)
        x_next = X_traj[stride::step].astype(np.float32)
    else:
        raise ValueError(f"Unsupported sampling mode: {sample_mode}")

    return x_t, x_next, tau_val


def build_fixed_pairs_for_trial(
    theta_true: float,
    alpha_true: np.ndarray,
    stride: int,
    dt: float,
    target_pairs: int,
    base_traj_len: float,
    sample_mode: str = "subsampled"
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Fixed sample-count mode (fixed_pairs):
    Ensure exactly target_pairs transition pairs for every stride m, isolating accuracy from
    sample shrinkage at large tau.
    """
    dimension = len(alpha_true)
    tau_val = float(stride * dt)
    segment_len = max(base_traj_len, 10.0 * tau_val)

    xt_acc, xnext_acc = [], []
    collected = 0
    sim = DirichletDiffusionSimulator(theta=theta_true, alpha=alpha_true)

    while collected < target_pairs:
        start_x = sample_uniform_simplex(dimension)
        X_seg, _, _, _ = sim.simulate(trange=(0.0, segment_len), dt=dt, start=start_x)
        xt_seg, xnext_seg, _ = prepare_transition_pairs(
            X_traj=X_seg,
            stride=stride,
            dt=dt,
            sample_mode=sample_mode
        )
        if len(xt_seg) == 0:
            segment_len *= 2.0
            continue
        xt_acc.append(xt_seg)
        xnext_acc.append(xnext_seg)
        collected += len(xt_seg)

    x_t = np.concatenate(xt_acc, axis=0)[:target_pairs]
    x_next = np.concatenate(xnext_acc, axis=0)[:target_pairs]
    return x_t, x_next, tau_val


def extract_irregular_trajectory_pairs(
    X_traj: np.ndarray,
    dt: float,
    tau_min: float = 0.01,
    tau_max: float = 0.50,
    max_pairs: Optional[int] = None,
    rng: Optional[np.random.Generator] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract a non-overlapping observation sequence with irregular random intervals
    tau ~ LogUniform(tau_min, tau_max).
    """
    if rng is None:
        rng = np.random.default_rng()

    L = X_traj.shape[0]
    min_step = max(1, int(np.round(tau_min / dt)))
    max_step = max(min_step + 1, int(np.round(tau_max / dt)))

    indices = [0]
    while True:
        if max_pairs is not None and (len(indices) - 1) >= max_pairs:
            break
        step = int(np.round(np.exp(rng.uniform(np.log(min_step), np.log(max_step)))))
        step = int(np.clip(step, min_step, max_step))
        nxt = indices[-1] + step
        if nxt >= L:
            break
        indices.append(nxt)

    idx_arr = np.array(indices, dtype=np.int64)
    x_t = X_traj[idx_arr[:-1]].astype(np.float32)
    x_next = X_traj[idx_arr[1:]].astype(np.float32)
    tau_vec = ((idx_arr[1:] - idx_arr[:-1]) * dt).astype(np.float32)
    return x_t, x_next, tau_vec


# ================= Multiprocess worker global cache (avoid repeatedly loading the model) =================
_WORKER_INFERENCER: Optional[BayesianSDEInferencer] = None


def _init_worker(model_path: str, eval_chunk_size: int, num_gpus: int):
    """
    Process-pool initializer: assign worker indices in round-robin order to available GPUs (cuda:0, cuda:1, ...).
    """
    global _WORKER_INFERENCER
    # Limit each subprocess to one PyTorch/OpenMP thread to avoid CPU-core contention.
    torch.set_num_threads(1)

    if num_gpus > 0:
        identity = mp.current_process()._identity
        worker_rank = (identity[0] - 1) if identity else 0
        device = f"cuda:{worker_rank % num_gpus}"
    else:
        device = "cpu"

    _WORKER_INFERENCER = BayesianSDEInferencer.from_checkpoint(
        checkpoint_path=model_path,
        eval_chunk_size=eval_chunk_size,
        device=device
    )


def _eval_single_trial_worker(task: Tuple) -> Dict[str, Any]:
    """
    Parallel inference subtask for one trajectory (supports multi-core CPU and multi-GPU execution).
    """
    (
        idx,
        x_t,
        x_next,
        tau_input,
        true_vec,
        eval_map,
        num_posterior_samples,
        mcmc_chains,
        mcmc_warmup,
        mcmc_thin,
        credibility_level,
        seed
    ) = task

    torch.manual_seed(seed + idx)
    np.random.seed((seed + idx) % (2**31 - 1))

    inferencer = _WORKER_INFERENCER
    packed_obs = pack_observations(x_t, x_next, tau_input, device=inferencer.device)

    map_est = None
    if eval_map:
        map_est = inferencer.point_estimate(
            packed_obs,
            mode="MAP",
            num_restarts=4,
            candidate_pool_size=256,
            max_iter=80
        )

    post_samples = inferencer.sample_posterior(
        packed_x_o=packed_obs,
        num_samples=num_posterior_samples,
        method="slice_np_vectorized",
        num_chains=mcmc_chains,
        warmup_steps=mcmc_warmup,
        thin=mcmc_thin,
        num_candidate_samples=1024
    )
    summary = inferencer.summarize_posterior(post_samples, credibility_level=credibility_level)
    hits = (true_vec >= summary["hpd_low"]) & (true_vec <= summary["hpd_high"])

    return {
        "idx": idx,
        "pair_count": len(x_t),
        "map_est": map_est,
        "post_mean": summary["mean"],
        "post_std": summary["std"],
        "hpd_low": summary["hpd_low"],
        "hpd_high": summary["hpd_high"],
        "hits": hits,
        "post_samples": post_samples.detach().cpu().numpy().astype(np.float32),
    }


def save_segment_result(
    output_dir: str,
    tag: str,
    res: Dict[str, Any],
    true_mat_all: np.ndarray,
    config_meta: Dict[str, Any]
):
    """
    Save complete statistics and raw samples for one stride or segment to .npz and .json files,
    preventing loss when a cloud run times out.
    """
    os.makedirs(output_dir, exist_ok=True)
    npz_path = os.path.join(output_dir, f"segment_{tag}.npz")
    json_path = os.path.join(output_dir, f"segment_{tag}_summary.json")

    npz_payload = {
        "true_params": true_mat_all,
        "post_means": res["raw_post_means"],
        "post_stds": res["raw_post_stds"],
        "hpd_lows": res["raw_hpd_lows"],
        "hpd_highs": res["raw_hpd_highs"],
        "coverage_hits": res["raw_hits"],
        "post_samples": res["raw_post_samples"],  # (num_trials, num_samples, 1+d)
        "rmse_mean": res["rmse_mean"],
        "bias_mean": res["bias_mean"],
        "avg_post_std": res["avg_post_std"],
        "avg_hpd_width": res["avg_hpd_width"],
        "empirical_coverage": res["empirical_coverage"],
    }
    if res["raw_map_ests"] is not None:
        npz_payload["map_ests"] = res["raw_map_ests"]

    np.savez_compressed(npz_path, **npz_payload)

    summary_json = {
        "tag": tag,
        "tau": float(res["tau"]),
        "avg_pairs": float(res["avg_pairs"]),
        "valid_count": int(res["valid_count"]),
        "wall_clock_sec": float(res["wall_clock_sec"]),
        "sec_per_traj_effective": float(res["sec_per_traj"]),
        "mean_map_re": float(res["mean_map_re"]),
        "mean_post_re": float(res["mean_post_re"]),
        "median_post_re": float(res["median_post_re"]),
        "q25_post_re": float(res["q25_post_re"]),
        "q75_post_re": float(res["q75_post_re"]),
        "rmse_mean": res["rmse_mean"].tolist(),
        "bias_mean": res["bias_mean"].tolist(),
        "avg_post_std": res["avg_post_std"].tolist(),
        "avg_hpd_width": res["avg_hpd_width"].tolist(),
        "empirical_coverage": res["empirical_coverage"].tolist(),
        "config": config_meta,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    print(f"  [Saved] Segment results written to: {npz_path} & {json_path}")


def run_cloud_sbi_benchmark(
    model_path: str,
    num_trials: int = 30,
    test_mode: str = "same_param",
    budget_mode: str = "fixed_pairs",
    target_pairs: int = 100,
    sample_mode: str = "subsampled",
    eval_strides: List[int] = [1, 2, 5, 10, 15, 30, 50],
    eval_irregular: bool = False,
    trajectory_length: float = 10.0,
    dt: float = 0.01,
    num_posterior_samples: int = 1000,
    mcmc_chains: int = 48,
    mcmc_warmup: int = 100,
    mcmc_thin: int = 2,
    credibility_level: float = 0.90,
    eval_map: bool = True,
    num_workers: int = 4,
    eval_chunk_size: int = 32768,
    seed: int = 2026,
    output_dir: str = "cloud_results"
):
    os.makedirs(output_dir, exist_ok=True)
    rng = np.random.default_rng(seed)

    # First read metadata in the main process, release GPU memory, and let each worker bind a device.
    tmp_inf = BayesianSDEInferencer.from_checkpoint(checkpoint_path=model_path, device="cpu")
    dimension = tmp_inf.dimension
    metadata = tmp_inf.metadata
    predict_scaled_residual = tmp_inf.predict_scaled_residual
    del tmp_inf

    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    eff_workers = max(1, min(num_workers, num_trials))

    eval_strides = sorted(list(set(eval_strides)))
    taus = [m * dt for m in eval_strides]
    trained_tau_max = float(metadata.get("tau_max", max(taus)))

    budget_desc = (
        f"fixed_pairs (exactly N_obs = {target_pairs} pairs per stride)"
        if budget_mode == "fixed_pairs"
        else f"fixed_horizon (fixed total duration T = {trajectory_length}, N_obs = T/tau)"
    )

    print("\n" + "=" * 104)
    print(f"      SBI cloud multiprocess/multi-GPU segment benchmark (trajectories: {num_trials}, parameter mode: {test_mode})")
    print(f"      Compute allocation: {eff_workers} parallel processes | {num_gpus} GPU(s) detected")
    print(f"      Variable-control protocol: {budget_desc}")
    print(f"      Training span: tau in [{metadata.get('tau_min', 0.01):.4f}, {trained_tau_max:.4f}] | scaled residual: {predict_scaled_residual}")
    print(f"      MCMC configuration: {num_posterior_samples} samples ({mcmc_chains} chains, warmup={mcmc_warmup}, thin={mcmc_thin})")
    print(f"      Current batch strides m: {eval_strides} -> tau = {[round(t, 4) for t in taus]}")
    print(f"      Segment results directory: {os.path.abspath(output_dir)}")
    print("=" * 104)

    # 1. Pre-generate true parameters and base trajectories for every trial for reproducible seeds across batches.
    true_params_list = []
    base_trajectories = []

    base_theta = 1.0
    base_alpha = np.array([1.2, 0.8, 1.5], dtype=np.float64)
    if dimension != 3:
        base_alpha = np.linspace(0.8, 1.5, dimension)

    theta_bounds = metadata.get("theta_prior", (0.5, 6.0))
    alpha_bounds = metadata.get("alpha_prior", (0.5, 3.0))

    for _ in range(num_trials):
        if test_mode == "same_param":
            theta_true = base_theta
            alpha_true = base_alpha.copy()
        else:
            th_lo = theta_bounds[0] + 0.1 * (theta_bounds[1] - theta_bounds[0])
            th_hi = theta_bounds[1] - 0.1 * (theta_bounds[1] - theta_bounds[0])
            al_lo = alpha_bounds[0] + 0.1 * (alpha_bounds[1] - alpha_bounds[0])
            al_hi = alpha_bounds[1] - 0.1 * (alpha_bounds[1] - alpha_bounds[0])
            theta_true = float(rng.uniform(th_lo, th_hi))
            alpha_true = rng.uniform(al_lo, al_hi, size=dimension)

        full_true = np.concatenate([[theta_true], alpha_true])
        true_params_list.append(full_true)

        if budget_mode == "fixed_horizon":
            sim = DirichletDiffusionSimulator(theta=theta_true, alpha=alpha_true)
            start_x = sample_uniform_simplex(dimension)
            X_test, _, _, _ = sim.simulate(trange=(0.0, trajectory_length), dt=dt, start=start_x)
            base_trajectories.append(X_test)

    true_mat_all = np.array(true_params_list)
    config_meta = {
        "num_trials": num_trials,
        "test_mode": test_mode,
        "budget_mode": budget_mode,
        "target_pairs": target_pairs,
        "sample_mode": sample_mode,
        "dt": dt,
        "num_posterior_samples": num_posterior_samples,
        "mcmc_chains": mcmc_chains,
        "mcmc_warmup": mcmc_warmup,
        "mcmc_thin": mcmc_thin,
        "credibility_level": credibility_level,
        "eval_map": eval_map,
        "seed": seed,
    }

    ctx = mp.get_context("spawn")

    def _evaluate_condition_parallel(
        obs_pairs_list: List[Tuple[np.ndarray, np.ndarray, Union[float, np.ndarray]]],
        desc_label: str,
        tau_record: float
    ) -> Dict[str, Any]:
        tasks = [
            (
                idx,
                x_t,
                x_next,
                tau_input,
                true_mat_all[idx],
                eval_map,
                num_posterior_samples,
                mcmc_chains,
                mcmc_warmup,
                mcmc_thin,
                credibility_level,
                seed
            )
            for idx, (x_t, x_next, tau_input) in enumerate(obs_pairs_list)
        ]

        t0 = time.perf_counter()
        worker_outputs = [None] * num_trials

        with ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=ctx,
            initializer=_init_worker,
            initargs=(model_path, eval_chunk_size, num_gpus)
        ) as executor:
            for out in tqdm(
                executor.map(_eval_single_trial_worker, tasks),
                total=len(tasks),
                desc=desc_label
            ):
                worker_outputs[out["idx"]] = out

        wall_clock_sec = time.perf_counter() - t0
        elapsed_per_traj = wall_clock_sec / max(num_trials, 1)

        pair_counts = [o["pair_count"] for o in worker_outputs]
        post_mean_mat = np.array([o["post_mean"] for o in worker_outputs])
        post_std_mat = np.array([o["post_std"] for o in worker_outputs])
        hpd_low_mat = np.array([o["hpd_low"] for o in worker_outputs])
        hpd_high_mat = np.array([o["hpd_high"] for o in worker_outputs])
        hpd_width_mat = hpd_high_mat - hpd_low_mat
        hits_mat = np.array([o["hits"] for o in worker_outputs], dtype=bool)
        samples_tensor = np.stack([o["post_samples"] for o in worker_outputs], axis=0)

        valid_mask = ~np.isnan(post_mean_mat).any(axis=1) & ~np.isinf(post_mean_mat).any(axis=1)
        true_valid = true_mat_all[valid_mask]
        mean_valid = post_mean_mat[valid_mask]

        rel_err_mean = np.linalg.norm(mean_valid - true_valid, axis=1) / np.linalg.norm(true_valid, axis=1)
        rmse_mean = np.sqrt(np.mean((mean_valid - true_valid) ** 2, axis=0))
        bias_mean = np.mean(mean_valid - true_valid, axis=0)

        if eval_map:
            map_mat = np.array([o["map_est"] for o in worker_outputs])
            map_valid = map_mat[valid_mask]
            rel_err_map = np.linalg.norm(map_valid - true_valid, axis=1) / np.linalg.norm(true_valid, axis=1)
            mean_map_re = float(np.mean(rel_err_map))
        else:
            map_mat = None
            mean_map_re = float("nan")

        return {
            "tau": tau_record,
            "avg_pairs": float(np.mean(pair_counts)),
            "valid_count": int(np.sum(valid_mask)),
            "wall_clock_sec": wall_clock_sec,
            "sec_per_traj": elapsed_per_traj,
            "mean_map_re": mean_map_re,
            "mean_post_re": float(np.mean(rel_err_mean)),
            "median_post_re": float(np.median(rel_err_mean)),
            "q25_post_re": float(np.percentile(rel_err_mean, 25)),
            "q75_post_re": float(np.percentile(rel_err_mean, 75)),
            "rmse_mean": rmse_mean,
            "bias_mean": bias_mean,
            "avg_post_std": np.mean(post_std_mat[valid_mask], axis=0),
            "avg_hpd_width": np.mean(hpd_width_mat[valid_mask], axis=0),
            "empirical_coverage": np.mean(hits_mat[valid_mask], axis=0),
            # Raw per-trajectory data for saving.
            "raw_map_ests": map_mat,
            "raw_post_means": post_mean_mat,
            "raw_post_stds": post_std_mat,
            "raw_hpd_lows": hpd_low_mat,
            "raw_hpd_highs": hpd_high_mat,
            "raw_hits": hits_mat,
            "raw_post_samples": samples_tensor,
        }

    results_by_stride: Dict[int, Dict[str, Any]] = {}

    # 2. Run parallel inference for each stride and save segment results immediately.
    for stride in eval_strides:
        tau_val = stride * dt
        if budget_mode == "fixed_pairs":
            pairs_batch = [
                build_fixed_pairs_for_trial(
                    theta_true=float(true_mat_all[i, 0]),
                    alpha_true=true_mat_all[i, 1:],
                    stride=stride,
                    dt=dt,
                    target_pairs=target_pairs,
                    base_traj_len=trajectory_length,
                    sample_mode=sample_mode
                )
                for i in range(num_trials)
            ]
        else:
            pairs_batch = [
                prepare_transition_pairs(X_test, stride=stride, dt=dt, sample_mode=sample_mode)
                for X_test in base_trajectories
            ]

        res = _evaluate_condition_parallel(
            pairs_batch,
            desc_label=f"Cloud Bayesian (m={stride}, tau={tau_val:.2f})",
            tau_record=tau_val
        )
        results_by_stride[stride] = res
        save_segment_result(
            output_dir=output_dir,
            tag=f"{test_mode}_{budget_mode}_m{stride}",
            res=res,
            true_mat_all=true_mat_all,
            config_meta={**config_meta, "stride": stride, "tau": tau_val}
        )

    # Optional: segment evaluation for irregular-random-interval observation trajectories.
    irregular_res = None
    if eval_irregular:
        irreg_pairs_batch = []
        mean_tau_irreg = float(np.sqrt(min(taus) * max(taus)))
        for i in range(num_trials):
            if budget_mode == "fixed_pairs":
                sim = DirichletDiffusionSimulator(
                    theta=float(true_mat_all[i, 0]),
                    alpha=true_mat_all[i, 1:]
                )
                start_x = sample_uniform_simplex(dimension)
                req_len = max(trajectory_length, target_pairs * mean_tau_irreg * 1.5)
                X_irreg, _, _, _ = sim.simulate(trange=(0.0, req_len), dt=dt, start=start_x)
                irreg_pairs_batch.append(
                    extract_irregular_trajectory_pairs(
                        X_irreg, dt=dt, tau_min=min(taus), tau_max=max(taus), max_pairs=target_pairs, rng=rng
                    )
                )
            else:
                irreg_pairs_batch.append(
                    extract_irregular_trajectory_pairs(
                        base_trajectories[i], dt=dt, tau_min=min(taus), tau_max=max(taus), rng=rng
                    )
                )
        irregular_res = _evaluate_condition_parallel(
            irreg_pairs_batch,
            desc_label="Cloud Bayesian (Irregular tau)",
            tau_record=mean_tau_irreg
        )
        save_segment_result(
            output_dir=output_dir,
            tag=f"{test_mode}_{budget_mode}_irregular",
            res=irregular_res,
            true_mat_all=true_mat_all,
            config_meta={**config_meta, "stride": "irregular", "tau_range": [min(taus), max(taus)]}
        )

    # 3. Print the current segment summary table (without drawing a combined figure).
    cov_pct = int(round(credibility_level * 100))
    print("\n" + "=" * 112)
    print(f"Current segment summary [{budget_mode}] | effective amortized time includes {eff_workers}-process parallelism")
    print("-" * 112)
    h1 = (
        f"{'Stride/mode':<11} | {'Span tau':<11} | {'Sample N':<6} | {'MAP MRE':<9} | "
        f"{'Posterior mean MRE':<11} | {'theta RMSE':<10} | {'alpha RMSE':<10} | {f'{cov_pct}% coverage':<10} | {'Sec/traj'}"
    )
    print(h1)
    print("-" * 112)
    for m in eval_strides:
        r = results_by_stride[m]
        map_str = f"{r['mean_map_re']:<9.2%}" if eval_map else f"{'N/A':<9}"
        print(
            f"m={m:<9d} | {r['tau']:<11.3f} | {int(round(r['avg_pairs'])):<6d} | {map_str} | "
            f"{r['mean_post_re']:<11.2%} | {r['rmse_mean'][0]:<10.4f} | "
            f"{np.mean(r['rmse_mean'][1:]):<10.4f} | {np.mean(r['empirical_coverage']):<10.1%} | {r['sec_per_traj']:.2f}s"
        )
    if irregular_res is not None:
        map_str = f"{irregular_res['mean_map_re']:<9.2%}" if eval_map else f"{'N/A':<9}"
        tau_span_str = f"[{min(taus):.2f},{max(taus):.2f}]"
        print("-" * 112)
        print(
            f"{'Irregular':<11} | {tau_span_str:<11} | {int(round(irregular_res['avg_pairs'])):<6d} | {map_str} | "
            f"{irregular_res['mean_post_re']:<11.2%} | {irregular_res['rmse_mean'][0]:<10.4f} | "
            f"{np.mean(irregular_res['rmse_mean'][1:]):<10.4f} | {np.mean(irregular_res['empirical_coverage']):<10.1%} | {irregular_res['sec_per_traj']:.2f}s"
        )
    print("=" * 112 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cloud multiprocess/multi-GPU segment benchmark for full-Bayes multiscale inference")
    parser.add_argument("--model_path", type=str, default="best_sbi_surrogate.pt", help="Path to the trained sbi surrogate model")
    parser.add_argument("--trials", type=int, default=30, help="Number of independent evaluation trajectories (default: 30)")
    parser.add_argument("--mode", type=str, default="same_param", choices=["same_param", "random_param"], help="Parameter evaluation mode")
    parser.add_argument(
        "--budget_mode",
        type=str,
        default="fixed_pairs",
        choices=["fixed_pairs", "fixed_horizon"],
        help="Variable-control mode: fixed_pairs or fixed_horizon"
    )
    parser.add_argument("--target_pairs", type=int, default=100, help="Fixed pair count per stride in fixed_pairs mode (default: 100)")
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="subsampled",
        choices=["subsampled", "sliding", "strided_window"],
        help="Trajectory-pair sampling strategy (default: subsampled)"
    )
    parser.add_argument(
        "--strides",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10],
        help="Strides to test in this segment (for example: --strides 1 2 5 10 or --strides 15 30 50)"
    )
    parser.add_argument("--eval_irregular", action="store_true", help="Also evaluate irregular-random-interval trajectories (disabled by default)")
    parser.add_argument("--traj_len", type=float, default=10.0, help="Base trajectory duration T (default: 10.0)")
    parser.add_argument("--dt", type=float, default=0.01, help="Reference time step size (default: 0.01)")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of MCMC posterior samples per trajectory (default: 1000)")
    parser.add_argument("--mcmc_chains", type=int, default=48, help="Number of parallel MCMC chains (48 recommended for cloud)")
    parser.add_argument("--mcmc_warmup", type=int, default=100, help="Number of MCMC warmup steps (100 recommended for cloud)")
    parser.add_argument("--mcmc_thin", type=int, default=2, help="MCMC thinning interval (default: 2)")
    parser.add_argument("--skip_map", action="store_true", help="Skip L-BFGS MAP estimation to improve speed")
    parser.add_argument("--num_workers", type=int, default=4, help="Number of parallel processes (4 recommended for a 4-core Kaggle CPU)")
    parser.add_argument("--eval_chunk_size", type=int, default=32768, help="Maximum GPU forward chunk size")
    parser.add_argument("--seed", type=int, default=2026, help="Test-set random seed")
    parser.add_argument("--output_dir", type=str, default="cloud_results", help="Segment-result output directory")

    args = parser.parse_args()

    run_cloud_sbi_benchmark(
        model_path=args.model_path,
        num_trials=args.trials,
        test_mode=args.mode,
        budget_mode=args.budget_mode,
        target_pairs=args.target_pairs,
        sample_mode=args.sample_mode,
        eval_strides=args.strides,
        eval_irregular=args.eval_irregular,
        trajectory_length=args.traj_len,
        dt=args.dt,
        num_posterior_samples=args.num_samples,
        mcmc_chains=args.mcmc_chains,
        mcmc_warmup=args.mcmc_warmup,
        mcmc_thin=args.mcmc_thin,
        credibility_level=0.90,
        eval_map=not args.skip_map,
        num_workers=args.num_workers,
        eval_chunk_size=args.eval_chunk_size,
        seed=args.seed,
        output_dir=args.output_dir
    )
