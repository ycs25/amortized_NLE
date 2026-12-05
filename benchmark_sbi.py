import os
import time
import argparse
from typing import List, Dict, Tuple, Union, Optional
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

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
    If a base trajectory (base_traj_len) cannot yield target_pairs pairs, generate several
    independent non-equilibrium trajectories and combine them, preserving consistent sample
    counts and relaxation-signal proportions.
    """
    dimension = len(alpha_true)
    tau_val = float(stride * dt)
    # Ensure each segment can hold at least 10 pairs for the stride and is no shorter than base_traj_len.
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


def run_sbi_multi_stride_benchmark(
    inferencer: BayesianSDEInferencer,
    num_trials: int = 30,
    test_mode: str = "same_param",          # "same_param" or "random_param"
    budget_mode: str = "fixed_pairs",       # "fixed_pairs" controls sample count; "fixed_horizon" fixes total duration T
    target_pairs: int = 100,                # Fixed pair count per stride in fixed_pairs mode
    sample_mode: str = "subsampled",        # "subsampled" is strongly recommended for full-Bayes UQ
    eval_strides: List[int] = [1, 2, 5, 10, 15, 30, 50],
    eval_irregular: bool = True,
    trajectory_length: float = 10.0,
    dt: float = 0.01,
    num_posterior_samples: int = 1000,
    mcmc_chains: int = 16,
    mcmc_warmup: int = 150,
    mcmc_thin: int = 2,
    credibility_level: float = 0.90,
    eval_map: bool = True,
    seed: int = 2026,
    save_plot_path: str = "img/benchmark_sbi_multi_stride.png"
):
    os.makedirs(os.path.dirname(os.path.abspath(save_plot_path)), exist_ok=True)
    rng = np.random.default_rng(seed)

    eval_strides = sorted(list(set(eval_strides)))
    taus = [m * dt for m in eval_strides]
    trained_tau_max = float(inferencer.metadata.get("tau_max", max(taus)))

    budget_desc = (
        f"fixed_pairs (exactly N_obs = {target_pairs} pairs per stride)"
        if budget_mode == "fixed_pairs"
        else f"fixed_horizon (fixed total duration T = {trajectory_length}, N_obs = T/tau)"
    )

    print("\n" + "=" * 102)
    print(f"      SBI full-Bayes multiscale benchmark (trajectories: {num_trials}, parameter mode: {test_mode})")
    print(f"      Variable-control protocol: {budget_desc}")
    print(f"      Training span: tau in [{inferencer.metadata.get('tau_min', 0.01):.4f}, {trained_tau_max:.4f}] | scaled residual: {inferencer.predict_scaled_residual}")
    print(f"      Trajectory sampling: {sample_mode} | MCMC samples: {num_posterior_samples} ({mcmc_chains} chains, warmup={mcmc_warmup}, thin={mcmc_thin})")
    print(f"      Evaluation strides m: {eval_strides}")
    print(f"      Corresponding spans tau: {[round(t, 4) for t in taus]}")
    print("=" * 102)

    if sample_mode != "subsampled":
        print("[Warning] The current sample_mode is not 'subsampled'; overlapping windows violate conditional independence and may narrow posterior intervals and reduce coverage.\n")

    dimension = inferencer.dimension
    names = ["theta_drift"] + [f"alpha_{i+1}" for i in range(dimension)]

    # 1. Pre-generate the true parameters and base trajectories for each trial.
    true_params_list = []
    base_trajectories = []

    base_theta = 2.5
    base_alpha = np.array([1.2, 0.8, 1.5], dtype=np.float64)
    if dimension != 3:
        base_alpha = np.linspace(0.8, 1.5, dimension)

    theta_bounds = inferencer.metadata.get("theta_prior", (0.5, 6.0))
    alpha_bounds = inferencer.metadata.get("alpha_prior", (0.5, 3.0))

    for _ in tqdm(range(num_trials), desc="Preparing Base Trials"):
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

        # fixed_horizon requires pre-generated base trajectories; fixed_pairs generates equal-size pair sets per stride.
        if budget_mode == "fixed_horizon":
            sim = DirichletDiffusionSimulator(theta=theta_true, alpha=alpha_true)
            start_x = sample_uniform_simplex(dimension)
            X_test, _, _, _ = sim.simulate(trange=(0.0, trajectory_length), dt=dt, start=start_x)
            base_trajectories.append(X_test)

    true_mat_all = np.array(true_params_list)  # (N, 1+d)
    results_by_stride: Dict[int, Dict] = {}

    def _evaluate_condition_batch(
        obs_pairs_list: List[Tuple[np.ndarray, np.ndarray, Union[float, np.ndarray]]],
        desc_label: str
    ) -> Dict:
        map_list = []
        post_mean_list = []
        post_std_list = []
        hpd_width_list = []
        coverage_hits_list = []
        pair_counts = [len(item[0]) for item in obs_pairs_list]

        t0 = time.perf_counter()
        for idx, (x_t, x_next, tau_input) in enumerate(tqdm(obs_pairs_list, desc=desc_label, leave=False)):
            packed_obs = pack_observations(x_t, x_next, tau_input, device=inferencer.device)

            if eval_map:
                map_est = inferencer.point_estimate(
                    packed_obs,
                    mode="MAP",
                    num_restarts=4,
                    candidate_pool_size=256,
                    max_iter=80
                )
                map_list.append(map_est)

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

            true_vec = true_mat_all[idx]
            hits = (true_vec >= summary["hpd_low"]) & (true_vec <= summary["hpd_high"])

            post_mean_list.append(summary["mean"])
            post_std_list.append(summary["std"])
            hpd_width_list.append(summary["hpd_high"] - summary["hpd_low"])
            coverage_hits_list.append(hits)

        elapsed_per_traj = (time.perf_counter() - t0) / max(num_trials, 1)

        post_mean_mat = np.array(post_mean_list)
        post_std_mat = np.array(post_std_list)
        hpd_width_mat = np.array(hpd_width_list)
        hits_mat = np.array(coverage_hits_list, dtype=bool)

        valid_mask = ~np.isnan(post_mean_mat).any(axis=1) & ~np.isinf(post_mean_mat).any(axis=1)
        true_valid = true_mat_all[valid_mask]
        mean_valid = post_mean_mat[valid_mask]

        rel_err_mean = np.linalg.norm(mean_valid - true_valid, axis=1) / np.linalg.norm(true_valid, axis=1)
        rmse_mean = np.sqrt(np.mean((mean_valid - true_valid) ** 2, axis=0))
        bias_mean = np.mean(mean_valid - true_valid, axis=0)

        if eval_map:
            map_mat = np.array(map_list)[valid_mask]
            rel_err_map = np.linalg.norm(map_mat - true_valid, axis=1) / np.linalg.norm(true_valid, axis=1)
            mean_map_re = float(np.mean(rel_err_map))
        else:
            mean_map_re = float("nan")

        return {
            "avg_pairs": float(np.mean(pair_counts)),
            "valid_count": int(np.sum(valid_mask)),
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
        }

    # 2. Run direct-Markov MAP and full-Bayes MCMC inference for each stride.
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

        res = _evaluate_condition_batch(pairs_batch, f"Direct Bayesian (m={stride}, tau={tau_val:.2f})")
        res["tau"] = tau_val
        results_by_stride[stride] = res

    # Optional: evaluate irregularly sampled observation trajectories.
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
        irregular_res = _evaluate_condition_batch(irreg_pairs_batch, "Direct Bayesian (Irregular tau)")

    # 3. Print Table 1: point-estimate and posterior-mean accuracy comparison.
    print("\n" + "=" * 108)
    print(f"Table 1: Multiscale direct-Markov accuracy evaluation [{budget_mode}] (MAP vs. full-Bayes posterior mean)")
    print("-" * 108)
    h1 = (
        f"{'Stride/mode':<11} | {'Span tau':<11} | {'Sample N':<7} | {'MAP MRE':<9} | "
        f"{'Posterior mean MRE':<11} | {'Median RE':<8} | {'theta RMSE':<10} | {'Mean alpha RMSE':<11} | {'Sec/traj'}"
    )
    print(h1)
    print("-" * 108)
    for m in eval_strides:
        r = results_by_stride[m]
        map_str = f"{r['mean_map_re']:<9.2%}" if eval_map else f"{'N/A':<9}"
        print(
            f"m={m:<9d} | {r['tau']:<11.3f} | {int(round(r['avg_pairs'])):<7d} | {map_str} | "
            f"{r['mean_post_re']:<11.2%} | {r['median_post_re']:<8.2%} | "
            f"{r['rmse_mean'][0]:<10.4f} | {np.mean(r['rmse_mean'][1:]):<11.4f} | {r['sec_per_traj']:.2f}s"
        )
    if irregular_res is not None:
        map_str = f"{irregular_res['mean_map_re']:<9.2%}" if eval_map else f"{'N/A':<9}"
        tau_span_str = f"[{min(taus):.2f},{max(taus):.2f}]"
        print("-" * 108)
        print(
            f"{'Irregular':<11} | {tau_span_str:<11} | {int(round(irregular_res['avg_pairs'])):<7d} | {map_str} | "
            f"{irregular_res['mean_post_re']:<11.2%} | {irregular_res['median_post_re']:<8.2%} | "
            f"{irregular_res['rmse_mean'][0]:<10.4f} | {np.mean(irregular_res['rmse_mean'][1:]):<11.4f} | {irregular_res['sec_per_traj']:.2f}s"
        )
    print("=" * 108)

    # 4. Print Table 2: full-Bayes uncertainty quantification and 90% HPD coverage diagnostics.
    cov_pct = int(round(credibility_level * 100))
    print("\n" + "=" * 108)
    print(f"Table 2: Full-Bayes uncertainty quantification and empirical {cov_pct}% HPD coverage (target: {credibility_level:.1%})")
    print("-" * 108)
    h2 = (
        f"{'Stride/mode':<11} | {'Span tau':<11} | {'Sample N':<7} | "
        f"{'theta coverage':<10} | {'Mean alpha coverage':<12} | {'Overall coverage':<12} | "
        f"{'theta posterior std':<12} | {'theta HPD width'}"
    )
    print(h2)
    print("-" * 108)
    for m in eval_strides:
        r = results_by_stride[m]
        cov = r["empirical_coverage"]
        print(
            f"m={m:<9d} | {r['tau']:<11.3f} | {int(round(r['avg_pairs'])):<7d} | "
            f"{cov[0]:<10.1%} | {np.mean(cov[1:]):<12.1%} | {np.mean(cov):<12.1%} | "
            f"{r['avg_post_std'][0]:<12.4f} | {r['avg_hpd_width'][0]:.4f}"
        )
    if irregular_res is not None:
        cov = irregular_res["empirical_coverage"]
        tau_span_str = f"[{min(taus):.2f},{max(taus):.2f}]"
        print("-" * 108)
        print(
            f"{'Irregular':<11} | {tau_span_str:<11} | {int(round(irregular_res['avg_pairs'])):<7d} | "
            f"{cov[0]:<10.1%} | {np.mean(cov[1:]):<12.1%} | {np.mean(cov):<12.1%} | "
            f"{irregular_res['avg_post_std'][0]:<12.4f} | {irregular_res['avg_hpd_width'][0]:.4f}"
        )
    print("=" * 108 + "\n")

    # 5. Draw the three-panel full-Bayes benchmark figure.
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    tau_arr = np.array([results_by_stride[m]["tau"] for m in eval_strides])
    post_mre_arr = np.array([results_by_stride[m]["mean_post_re"] * 100 for m in eval_strides])
    post_med_arr = np.array([results_by_stride[m]["median_post_re"] * 100 for m in eval_strides])
    q25_arr = np.array([results_by_stride[m]["q25_post_re"] * 100 for m in eval_strides])
    q75_arr = np.array([results_by_stride[m]["q75_post_re"] * 100 for m in eval_strides])

    # Subplot 1: relative error vs. time span tau.
    ax1 = axes[0]
    ax1.plot(tau_arr, post_mre_arr, marker="o", linewidth=2.2, color="royalblue", label="Posterior Mean MRE")
    ax1.plot(tau_arr, post_med_arr, marker="s", linestyle="--", linewidth=1.8, color="darkorange", label="Posterior Median RE")
    if eval_map:
        map_mre_arr = np.array([results_by_stride[m]["mean_map_re"] * 100 for m in eval_strides])
        ax1.plot(tau_arr, map_mre_arr, marker="^", linestyle=":", linewidth=1.8, color="forestgreen", label="MAP Point MRE")
    ax1.fill_between(tau_arr, q25_arr, q75_arr, color="royalblue", alpha=0.16, label="25% - 75% IQR")

    for m, t_val, err_val in zip(eval_strides, tau_arr, post_mre_arr):
        n_obs_tag = int(round(results_by_stride[m]["avg_pairs"]))
        ax1.annotate(
            f"m={m}\n(N={n_obs_tag})",
            (t_val, err_val),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=7.5
        )

    ax1.set_xscale("log")
    ax1.set_xticks(tau_arr)
    ax1.set_xticklabels([f"{t:.2f}" for t in tau_arr])
    ax1.set_xlabel(r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)", fontsize=10.5)
    ax1.set_ylabel("Relative Parameter Error (%)", fontsize=10.5)
    budget_title = f"N={target_pairs}" if budget_mode == "fixed_pairs" else f"T={trajectory_length}"
    ax1.set_title(f"Estimation Error ({test_mode} | {budget_title})", fontsize=11.5, fontweight="bold")
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    # Subplot 2: posterior-mean RMSE for each parameter.
    ax2 = axes[1]
    colors = ["crimson", "teal", "slateblue", "goldenrod", "purple"]
    for i, name in enumerate(names):
        param_rmse_arr = np.array([results_by_stride[m]["rmse_mean"][i] for m in eval_strides])
        ax2.plot(
            tau_arr,
            param_rmse_arr,
            marker="D" if i == 0 else "o",
            linestyle="-" if i == 0 else "--",
            linewidth=2.0,
            color=colors[i % len(colors)],
            label=f"{name} RMSE"
        )
    ax2.set_xscale("log")
    ax2.set_xticks(tau_arr)
    ax2.set_xticklabels([f"{t:.2f}" for t in tau_arr])
    ax2.set_xlabel(r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)", fontsize=10.5)
    ax2.set_ylabel("Posterior Mean RMSE", fontsize=10.5)
    ax2.set_title("Per-Parameter RMSE across Horizons", fontsize=11.5, fontweight="bold")
    ax2.grid(True, which="both", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    # Subplot 3: empirical 90% HPD coverage calibration for full-Bayes inference.
    ax3 = axes[2]
    theta_cov_arr = np.array([results_by_stride[m]["empirical_coverage"][0] * 100 for m in eval_strides])
    alpha_cov_arr = np.array([np.mean(results_by_stride[m]["empirical_coverage"][1:]) * 100 for m in eval_strides])
    overall_cov_arr = np.array([np.mean(results_by_stride[m]["empirical_coverage"]) * 100 for m in eval_strides])

    ax3.plot(tau_arr, overall_cov_arr, marker="o", linewidth=2.3, color="navy", label="Overall Coverage")
    ax3.plot(tau_arr, theta_cov_arr, marker="D", linestyle="--", linewidth=1.7, color="crimson", label=r"$\theta_{\mathrm{drift}}$ Coverage")
    ax3.plot(tau_arr, alpha_cov_arr, marker="s", linestyle="--", linewidth=1.7, color="teal", label=r"$\alpha$ Mean Coverage")
    ax3.axhline(credibility_level * 100, color="black", linestyle="--", linewidth=1.6, label=f"Nominal Target ({cov_pct}%)")

    ax3.set_xscale("log")
    ax3.set_xticks(tau_arr)
    ax3.set_xticklabels([f"{t:.2f}" for t in tau_arr])
    ax3.set_ylim(0, 105)
    ax3.set_xlabel(r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)", fontsize=10.5)
    ax3.set_ylabel(f"{cov_pct}% HPD Empirical Coverage (%)", fontsize=10.5)
    ax3.set_title("Bayesian Credible Interval Calibration", fontsize=11.5, fontweight="bold")
    ax3.grid(True, which="both", linestyle=":", alpha=0.6)
    ax3.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    plt.savefig(save_plot_path, dpi=220)
    plt.close()
    print(f"SBI full-Bayes multi-stride benchmark figure saved to: {save_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full-Bayes multiscale continuous-span benchmark using sbi")
    parser.add_argument("--model_path", type=str, default="model/best_sbi_surrogate.pt", help="Path to the trained sbi surrogate model")
    parser.add_argument("--trials", type=int, default=30, help="Number of independent evaluation trajectories (default: 30)")
    parser.add_argument("--mode", type=str, default="same_param", choices=["same_param", "random_param"], help="Parameter evaluation mode")
    parser.add_argument(
        "--budget_mode",
        type=str,
        default="fixed_pairs",
        choices=["fixed_pairs", "fixed_horizon"],
        help="Variable-control mode: fixed_pairs (fixed N_obs per stride) or fixed_horizon (fixed total duration T)"
    )
    parser.add_argument("--target_pairs", type=int, default=100, help="Fixed pair count per stride in fixed_pairs mode (default: 100)")
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="subsampled",
        choices=["subsampled", "sliding", "strided_window"],
        help="Trajectory-pair sampling strategy (subsampled is required for full-Bayes UQ)"
    )
    parser.add_argument(
        "--strides",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 15, 30, 50],
        help="Evaluation stride list (for example: --strides 1 2 5 10 15 30 50)"
    )
    parser.add_argument("--skip_irregular", action="store_true", help="Skip irregular-random-interval trajectory tests")
    parser.add_argument("--traj_len", type=float, default=10.0, help="Base trajectory duration T (default: 10.0)")
    parser.add_argument("--dt", type=float, default=0.01, help="Reference time step size (default: 0.01)")
    parser.add_argument("--num_samples", type=int, default=1000, help="Number of MCMC posterior samples per trajectory (default: 1000)")
    parser.add_argument("--mcmc_chains", type=int, default=16, help="Number of parallel MCMC chains (default: 16)")
    parser.add_argument("--mcmc_warmup", type=int, default=150, help="Number of MCMC warmup steps (default: 150)")
    parser.add_argument("--mcmc_thin", type=int, default=2, help="MCMC thinning interval (default: 2)")
    parser.add_argument("--skip_map", action="store_true", help="Skip L-BFGS MAP estimation to speed up full-Bayes evaluation")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed for the test set")
    parser.add_argument("--save_plot", type=str, default="img/benchmark_sbi_multi_stride.png", help="Output figure path")

    args = parser.parse_args()

    inferencer = BayesianSDEInferencer.from_checkpoint(
        checkpoint_path=args.model_path,
        eval_chunk_size=32768
    )

    run_sbi_multi_stride_benchmark(
        inferencer=inferencer,
        num_trials=args.trials,
        test_mode=args.mode,
        budget_mode=args.budget_mode,
        target_pairs=args.target_pairs,
        sample_mode=args.sample_mode,
        eval_strides=args.strides,
        eval_irregular=not args.skip_irregular,
        trajectory_length=args.traj_len,
        dt=args.dt,
        num_posterior_samples=args.num_samples,
        mcmc_chains=args.mcmc_chains,
        mcmc_warmup=args.mcmc_warmup,
        mcmc_thin=args.mcmc_thin,
        credibility_level=0.90,
        eval_map=not args.skip_map,
        seed=args.seed,
        save_plot_path=args.save_plot
    )