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
    从连续仿真轨迹 X_traj 中提取 (x_t, x_next, tau) 状态转移对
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
        raise ValueError(f"不支持的采样模式: {sample_mode}")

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
    固定样本量模式 (fixed_pairs):
    确保任意步幅 m 下都严格提供 target_pairs 个转移对，剥离“样本量缩水”对大跨度 tau 精度的干扰。
    若单条基础轨迹 (base_traj_len) 不足以切出 target_pairs 对，则自动生成多条独立非平衡态轨迹拼接凑足，
    从而在保证样本量一致的同时，维持相同的非平衡态弛豫信号比例。
    """
    dimension = len(alpha_true)
    tau_val = float(stride * dt)
    # 保证单段轨迹至少能容纳 10 个该步幅的转移对，同时不低于 base_traj_len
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
    提取无重叠的【非均匀随机时间间隔】观测序列 tau ~ LogUniform(tau_min, tau_max)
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
    test_mode: str = "same_param",          # "same_param" 或 "random_param"
    budget_mode: str = "fixed_pairs",       # "fixed_pairs" (控制样本量一致) 或 "fixed_horizon" (固定总时长 T)
    target_pairs: int = 100,                # fixed_pairs 模式下每个步幅的固定样本对数
    sample_mode: str = "subsampled",        # 全贝叶斯 UQ 强烈建议 "subsampled"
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
        f"fixed_pairs (各步幅严格固定 N_obs = {target_pairs} 对)"
        if budget_mode == "fixed_pairs"
        else f"fixed_horizon (固定总时长 T = {trajectory_length}, N_obs = T/tau)"
    )

    print("\n" + "=" * 102)
    print(f"      SBI 全贝叶斯多尺度连续基准评测 (轨迹数: {num_trials}, 参数模式: {test_mode})")
    print(f"      变量控制协议    : {budget_desc}")
    print(f"      模型训练跨度    : tau in [{inferencer.metadata.get('tau_min', 0.01):.4f}, {trained_tau_max:.4f}] | 缩放残差: {inferencer.predict_scaled_residual}")
    print(f"      轨迹采样策略    : {sample_mode} | MCMC 样本: {num_posterior_samples} ({mcmc_chains} 链, warmup={mcmc_warmup}, thin={mcmc_thin})")
    print(f"      评测步幅列表 m  : {eval_strides}")
    print(f"      对应时间跨度 tau: {[round(t, 4) for t in taus]}")
    print("=" * 102)

    if sample_mode != "subsampled":
        print("[警告] 当前 sample_mode 非 'subsampled'，重叠窗口会违反马尔可夫条件独立性，导致后验区间偏窄、覆盖率偏低。\n")

    dimension = inferencer.dimension
    names = ["theta_drift"] + [f"alpha_{i+1}" for i in range(dimension)]

    # 1. 预先生成每个 trial 的真实参数与基础轨迹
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

        # fixed_horizon 模式下需要预先生成基础轨迹；fixed_pairs 在各 stride 内部按需生成等量样本对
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

    # 2. 逐个步幅跨度执行直接马尔可夫 MAP + 全贝叶斯 MCMC 推断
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

    # 可选：评估非均匀随机间隔观测轨迹 (Irregularly-Sampled)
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

    # 3. 打印表 1：点估计与后验均值精度对比（新增有效样本对数 N_obs 列）
    print("\n" + "=" * 108)
    print(f"表 1: 多尺度直接马尔可夫精度评估 [{budget_mode}] (MAP vs 全贝叶斯后验均值)")
    print("-" * 108)
    h1 = (
        f"{'步幅/模式':<11} | {'跨度 tau':<11} | {'样本数N':<7} | {'MAP MRE':<9} | "
        f"{'后验均值MRE':<11} | {'中位RE':<8} | {'theta RMSE':<10} | {'alpha均RMSE':<11} | {'耗时/条'}"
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

    # 4. 打印表 2：全贝叶斯不确定性量化与 90% HPD 覆盖率诊断
    cov_pct = int(round(credibility_level * 100))
    print("\n" + "=" * 108)
    print(f"表 2: 全贝叶斯不确定性量化与 {cov_pct}% HPD 经验覆盖率 (理想校准目标: {credibility_level:.1%})")
    print("-" * 108)
    h2 = (
        f"{'步幅/模式':<11} | {'跨度 tau':<11} | {'样本数N':<7} | "
        f"{'theta覆盖率':<10} | {'alpha均覆盖率':<12} | {'总平均覆盖率':<12} | "
        f"{'theta后验Std':<12} | {'theta HPD宽度'}"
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

    # 5. 绘制三联全贝叶斯基准评测图
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    tau_arr = np.array([results_by_stride[m]["tau"] for m in eval_strides])
    post_mre_arr = np.array([results_by_stride[m]["mean_post_re"] * 100 for m in eval_strides])
    post_med_arr = np.array([results_by_stride[m]["median_post_re"] * 100 for m in eval_strides])
    q25_arr = np.array([results_by_stride[m]["q25_post_re"] * 100 for m in eval_strides])
    q75_arr = np.array([results_by_stride[m]["q75_post_re"] * 100 for m in eval_strides])

    # 子图 1: 相对误差 vs 时间跨度 tau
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

    # 子图 2: 各参数后验均值 RMSE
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

    # 子图 3: 全贝叶斯 90% HPD 经验覆盖率校准诊断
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
    print(f"SBI 全贝叶斯多步长基准评测图已保存至: {save_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于 sbi 的全贝叶斯多尺度连续跨度统计基准评测")
    parser.add_argument("--model_path", type=str, default="model/best_sbi_surrogate.pt", help="训练好的 sbi 替代模型路径")
    parser.add_argument("--trials", type=int, default=30, help="独立评测轨迹数 (默认: 30)")
    parser.add_argument("--mode", type=str, default="same_param", choices=["same_param", "random_param"], help="参数评测模式")
    parser.add_argument(
        "--budget_mode",
        type=str,
        default="fixed_pairs",
        choices=["fixed_pairs", "fixed_horizon"],
        help="变量控制模式: fixed_pairs (固定各跨度样本对数 N_obs) 或 fixed_horizon (固定总时长 T)"
    )
    parser.add_argument("--target_pairs", type=int, default=100, help="fixed_pairs 模式下各步幅的固定样本对数 (默认: 100)")
    parser.add_argument(
        "--sample_mode",
        type=str,
        default="subsampled",
        choices=["subsampled", "sliding", "strided_window"],
        help="轨迹配对采样策略 (全贝叶斯 UQ 必须使用 subsampled)"
    )
    parser.add_argument(
        "--strides",
        type=int,
        nargs="+",
        default=[1, 2, 5, 10, 15, 30, 50],
        help="测试步幅列表 (例如: --strides 1 2 5 10 15 30 50)"
    )
    parser.add_argument("--skip_irregular", action="store_true", help="跳过非均匀随机间隔轨迹测试")
    parser.add_argument("--traj_len", type=float, default=10.0, help="基础轨迹时长 T (默认: 10.0)")
    parser.add_argument("--dt", type=float, default=0.01, help="参考时间步长 (默认: 0.01)")
    parser.add_argument("--num_samples", type=int, default=1000, help="每条轨迹的 MCMC 后验样本数 (默认: 1000)")
    parser.add_argument("--mcmc_chains", type=int, default=16, help="并行 MCMC 链数 (默认: 16)")
    parser.add_argument("--mcmc_warmup", type=int, default=150, help="MCMC 预热步数 (默认: 150)")
    parser.add_argument("--mcmc_thin", type=int, default=2, help="MCMC 链稀疏化步长 (默认: 2)")
    parser.add_argument("--skip_map", action="store_true", help="跳过 L-BFGS MAP 点估计以加快纯贝叶斯评测速度")
    parser.add_argument("--seed", type=int, default=2026, help="测试集随机种子")
    parser.add_argument("--save_plot", type=str, default="img/benchmark_sbi_multi_stride.png", help="输出图表路径")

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