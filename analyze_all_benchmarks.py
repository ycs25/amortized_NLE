import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt


def load_all_segments(archive_dir: str = "./data"):
    """扫描归档目录下所有的 segment_*.npz 与 summary.json"""
    npz_files = sorted(glob.glob(os.path.join(archive_dir, "**", "segment_*.npz"), recursive=True))
    if not npz_files:
        raise FileNotFoundError(f"在 '{archive_dir}' 及其子目录下未找到任何 segment_*.npz 文件！")

    dataset = []
    for npz_path in npz_files:
        json_path = npz_path.replace(".npz", "_summary.json")
        if not os.path.exists(json_path):
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        cfg = meta.get("config", {})
        stride = cfg.get("stride", None)
        if not isinstance(stride, int):
            continue  # 跳过 irregular，专注步幅序列分析

        data = np.load(npz_path)
        true_params = data["true_params"]
        post_means = data["post_means"]
        hits = data["coverage_hits"]

        valid = ~np.isnan(post_means).any(axis=1) & ~np.isinf(post_means).any(axis=1)
        t_val = true_params[valid]
        m_val = post_means[valid]
        h_val = hits[valid]

        trial_re = np.linalg.norm(m_val - t_val, axis=1) / np.linalg.norm(t_val, axis=1) * 100.0
        trial_theta_err = np.abs(m_val[:, 0] - t_val[:, 0])
        trial_alpha_rmse = np.sqrt(np.mean((m_val[:, 1:] - t_val[:, 1:]) ** 2, axis=1))

        dataset.append({
            "test_mode": cfg.get("test_mode", "unknown"),
            "budget_mode": cfg.get("budget_mode", "unknown"),
            "stride": int(stride),
            "tau": float(meta["tau"]),
            "avg_pairs": float(meta["avg_pairs"]),
            "mean_post_re": float(meta["mean_post_re"]) * 100.0,
            "median_post_re": float(meta["median_post_re"]) * 100.0,
            "q25_post_re": float(meta["q25_post_re"]) * 100.0,
            "q75_post_re": float(meta["q75_post_re"]) * 100.0,
            "rmse_mean": np.array(meta["rmse_mean"], dtype=float),
            "empirical_coverage": np.array(meta["empirical_coverage"], dtype=float) * 100.0,
            # 逐轨迹原始细节，用于事后分层切片
            "true_params": t_val,
            "post_means": m_val,
            "hits": h_val,
            "trial_re": trial_re,
            "trial_theta_err": trial_theta_err,
            "trial_alpha_rmse": trial_alpha_rmse,
        })

    # 打印已归档数据盘点
    summary_map = {}
    for d in dataset:
        key = (d["test_mode"], d["budget_mode"])
        summary_map.setdefault(key, []).append(d["stride"])

    print("\n" + "=" * 75)
    print(f"已扫描归档目录: {os.path.abspath(archive_dir)} (共加载 {len(dataset)} 个分段文件)")
    for (tm, bm), strides in sorted(summary_map.items()):
        print(f"  - [{tm:<12} | {bm:<13}] -> 已完成步幅 m = {sorted(strides)}")
    print("=" * 75 + "\n")
    return dataset


def plot_budget_comparison(dataset, test_mode: str = "same_param", save_dir: str = "analysis_plots"):
    """
    分析 1: 对比 fixed_pairs (等样本量) vs fixed_horizon (等总时长)
    剥离样本量缩水与时间尺度信噪比的影响
    """
    fp_recs = sorted([d for d in dataset if d["test_mode"] == test_mode and d["budget_mode"] == "fixed_pairs"], key=lambda x: x["stride"])
    fh_recs = sorted([d for d in dataset if d["test_mode"] == test_mode and d["budget_mode"] == "fixed_horizon"], key=lambda x: x["stride"])

    if not fp_recs or not fh_recs:
        print(f"[跳过双预算对比] '{test_mode}' 模式下尚未同时集齐 fixed_pairs 和 fixed_horizon 数据。")
        return

    os.makedirs(save_dir, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=220)
    fig.suptitle(f"Budget Protocol Comparison: fixed_pairs vs. fixed_horizon ({test_mode})", fontsize=13.5, fontweight="bold")

    # (a) 整体 MRE 对比
    ax1 = axes[0]
    for recs, label, color, marker in [
        (fp_recs, "fixed_pairs (Constant N)", "#1f77b4", "o"),
        (fh_recs, "fixed_horizon (Constant T, N=T/τ)", "#d62728", "s"),
    ]:
        taus = [r["tau"] for r in recs]
        mres = [r["mean_post_re"] for r in recs]
        ax1.plot(taus, mres, marker=marker, lw=2.2, color=color, label=label)
        for r in recs:
            ax1.annotate(f"N={int(round(r['avg_pairs']))}", (r["tau"], r["mean_post_re"]),
                         textcoords="offset points", xytext=(0, 7 if color == "#1f77b4" else -13),
                         ha="center", fontsize=7.5, color=color)

    all_taus = sorted(list(set([r["tau"] for r in fp_recs + fh_recs])))
    ax1.set_xscale("log")
    ax1.set_xticks(all_taus)
    ax1.set_xticklabels([f"{t:.2f}" for t in all_taus])
    ax1.set_xlabel(r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)")
    ax1.set_ylabel("Posterior Mean MRE (%)")
    ax1.set_title("(a) Overall Relative Error Trade-off", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    # (b) theta_drift RMSE 对比
    ax2 = axes[1]
    for recs, label, color, marker in [
        (fp_recs, "fixed_pairs (θ RMSE)", "#1f77b4", "o"),
        (fh_recs, "fixed_horizon (θ RMSE)", "#d62728", "s"),
    ]:
        ax2.plot([r["tau"] for r in recs], [r["rmse_mean"][0] for r in recs], marker=marker, lw=2.2, color=color, label=label)
    ax2.set_xscale("log")
    ax2.set_xticks(all_taus)
    ax2.set_xticklabels([f"{t:.2f}" for t in all_taus])
    ax2.set_xlabel(r"Observation Horizon $\tau$ (log scale)")
    ax2.set_ylabel(r"$\theta_{\mathrm{drift}}$ RMSE")
    ax2.set_title(r"(b) Drift Rate $\theta$ Estimation Precision", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    # (c) 90% HPD 经验覆盖率对比
    ax3 = axes[2]
    for recs, label, color, marker in [
        (fp_recs, "fixed_pairs Coverage", "#1f77b4", "o"),
        (fh_recs, "fixed_horizon Coverage", "#d62728", "s"),
    ]:
        ax3.plot([r["tau"] for r in recs], [np.mean(r["empirical_coverage"]) for r in recs], marker=marker, lw=2.2, color=color, label=label)
    ax3.axhline(90.0, color="black", ls="--", lw=1.5, label="Nominal 90%")
    ax3.set_xscale("log")
    ax3.set_xticks(all_taus)
    ax3.set_xticklabels([f"{t:.2f}" for t in all_taus])
    ax3.set_ylim(0, 105)
    ax3.set_xlabel(r"Observation Horizon $\tau$ (log scale)")
    ax3.set_ylabel("90% HPD Coverage (%)")
    ax3.set_title("(c) Credible Interval Calibration", fontweight="bold")
    ax3.grid(True, which="both", ls=":", alpha=0.6)
    ax3.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"compare_budgets_{test_mode}.png")
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[生成图表] 双预算对比图已保存至: {out_path}")


def plot_theta_stratified_analysis(dataset, budget_mode: str = "fixed_pairs", save_dir: str = "analysis_plots"):
    """
    分析 2: 针对 random_param 结果，按真实漂移率 theta 分层切片 (低/中/高漂移)
    并检验无量纲时间尺度 (theta * tau) 的最优窗口坍缩规律
    """
    recs = sorted([d for d in dataset if d["test_mode"] == "random_param" and d["budget_mode"] == budget_mode], key=lambda x: x["stride"])
    if not recs:
        print(f"[跳过分层分析] 尚未找到 random_param + {budget_mode} 数据。")
        return

    os.makedirs(save_dir, exist_ok=True)
    # 基于所有切片共有的 theta 分布确定三分位阈值
    ref_thetas = recs[0]["true_params"][:, 0]
    q33, q67 = np.percentile(ref_thetas, [33.3, 66.7])
    bins = [
        ("Low Drift (Slow Relax)", lambda th: th <= q33, "#2ca02c", "o"),
        ("Mid Drift (Medium Relax)", lambda th: (th > q33) & (th <= q67), "#1f77b4", "s"),
        ("High Drift (Fast Relax)", lambda th: th > q67, "#d62728", "^"),
    ]

    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=220)
    fig.suptitle(f"Stratified Analysis by Drift Rate θ (random_param | {budget_mode})", fontsize=13.5, fontweight="bold")

    taus = np.array([r["tau"] for r in recs])

    # 左图：物理时间跨度 tau vs 分层相对误差
    ax1 = axes[0]
    # 右图：无量纲演化度 (theta_group_mean * tau) vs 分层相对误差
    ax2 = axes[1]

    for label, cond_fn, color, marker in bins:
        group_mres = []
        group_thetas = []
        for r in recs:
            thetas = r["true_params"][:, 0]
            mask = cond_fn(thetas)
            if np.any(mask):
                group_mres.append(np.mean(r["trial_re"][mask]))
                group_thetas.append(np.mean(thetas[mask]))
            else:
                group_mres.append(np.nan)
                group_thetas.append(np.nan)

        mean_th = np.nanmean(group_thetas)
        full_label = f"{label} (mean θ={mean_th:.2f})"
        ax1.plot(taus, group_mres, marker=marker, lw=2.2, color=color, label=full_label)

        dimless_tau = taus * mean_th
        ax2.plot(dimless_tau, group_mres, marker=marker, lw=2.2, color=color, label=full_label)

    ax1.set_xscale("log")
    ax1.set_xticks(taus)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus])
    ax1.set_xlabel(r"Physical Observation Horizon $\tau = m \cdot \Delta t$ (log scale)")
    ax1.set_ylabel("Group Mean Relative Error (%)")
    ax1.set_title("(a) Error vs. Physical Horizon τ (Optimal τ* Shifts Left for High θ)", fontweight="bold")
    ax1.grid(True, which="both", ls=":", alpha=0.6)
    ax1.legend(fontsize=8.5)

    ax2.set_xscale("log")
    ax2.set_xlabel(r"Dimensionless Relaxation Horizon $\tilde{\tau} = \bar{\theta} \cdot \tau$ (log scale)")
    ax2.set_ylabel("Group Mean Relative Error (%)")
    ax2.set_title(r"(b) Collapse Test on Dimensionless Scale $\tilde{\tau} = \theta \cdot \tau$", fontweight="bold")
    ax2.grid(True, which="both", ls=":", alpha=0.6)
    ax2.legend(fontsize=8.5)

    plt.tight_layout()
    out_path = os.path.join(save_dir, f"stratified_theta_{budget_mode}.png")
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    print(f"[生成图表] θ 分层与无量纲坍缩图已保存至: {out_path}")


if __name__ == "__main__":
    # 只要把每次云端跑完的 segment_*.npz 和 summary.json 放进 archive_dir（支持多级子文件夹）即可自动聚合分析
    all_data = load_all_segments(archive_dir="./data")

    # 1. 自动对比 fixed_pairs vs fixed_horizon（只要目录下集齐两组数据就会自动出图）
    plot_budget_comparison(all_data, test_mode="same_param", save_dir="analysis_plots")
    plot_budget_comparison(all_data, test_mode="random_param", save_dir="analysis_plots")

    # 2. 自动对 random_param 结果按 θ 分层切片并做无量纲时间尺度检验
    plot_theta_stratified_analysis(all_data, budget_mode="fixed_pairs", save_dir="analysis_plots")
    plot_theta_stratified_analysis(all_data, budget_mode="fixed_horizon", save_dir="analysis_plots")