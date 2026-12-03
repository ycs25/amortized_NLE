import os
import glob
import json
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


def load_and_plot_fixed_pairs(
    results_dir: str = "data/same_param_fixed_pairs",
    test_mode: Optional[str] = None,  # 可选: "same_param" 或 "random_param"，设为 None 则自动检测
    save_path: str = "img/fixed_pairs_multi_stride_comparison.png",
):
    """
    自动加载 cloud_results 目录下 fixed_pairs 模式的各个步幅分段结果并绘制综合误差对比图
    """
    npz_files = sorted(glob.glob(os.path.join(results_dir, "segment_*.npz")))
    if not npz_files:
        raise FileNotFoundError(
            f"在目录 '{results_dir}' 中未找到任何 segment_*.npz 文件！"
        )

    records = []
    detected_modes = set()

    for npz_path in npz_files:
        json_path = npz_path.replace(".npz", "_summary.json")
        if not os.path.exists(json_path):
            print(f"[跳过] 缺少对应的 summary json 文件: {json_path}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            meta_json = json.load(f)

        cfg = meta_json.get("config", {})
        b_mode = cfg.get("budget_mode", "")
        t_mode = cfg.get("test_mode", "unknown")
        stride = cfg.get("stride", None)

        # 仅保留 fixed_pairs 且为固定步幅 m 的实验（过滤掉 irregular）
        if b_mode != "fixed_pairs" or not isinstance(stride, int):
            continue

        detected_modes.add(t_mode)
        if test_mode is not None and t_mode != test_mode:
            continue

        data = np.load(npz_path)
        true_params = data["true_params"]  # (N_trials, 1+d)
        post_means = data["post_means"]  # (N_trials, 1+d)
        map_ests = data["map_ests"] if "map_ests" in data else None

        # 过滤有效轨迹并重新计算逐轨迹误差，以便绘制箱线图与误差分布
        valid_mask = ~np.isnan(post_means).any(axis=1) & ~np.isinf(
            post_means
        ).any(axis=1)
        t_valid = true_params[valid_mask]
        m_valid = post_means[valid_mask]

        per_trial_post_re = (
            np.linalg.norm(m_valid - t_valid, axis=1)
            / np.linalg.norm(t_valid, axis=1)
            * 100.0
        )
        per_trial_param_err = m_valid - t_valid  # (N_valid, 1+d)

        records.append({
            "stride": int(stride),
            "tau": float(meta_json["tau"]),
            "test_mode": t_mode,
            "target_pairs": int(
                cfg.get("target_pairs", round(meta_json["avg_pairs"]))
            ),
            "credibility_level": float(cfg.get("credibility_level", 0.90)),
            "mean_post_re": float(meta_json["mean_post_re"]) * 100.0,
            "median_post_re": float(meta_json["median_post_re"]) * 100.0,
            "q25_post_re": float(meta_json["q25_post_re"]) * 100.0,
            "q75_post_re": float(meta_json["q75_post_re"]) * 100.0,
            "mean_map_re": float(meta_json["mean_map_re"]) * 100.0,
            "rmse_mean": np.array(meta_json["rmse_mean"], dtype=float),
            "bias_mean": np.array(meta_json["bias_mean"], dtype=float),
            "empirical_coverage": (
                np.array(meta_json["empirical_coverage"], dtype=float) * 100.0
            ),
            "per_trial_post_re": per_trial_post_re,
            "per_trial_param_err": per_trial_param_err,
            "eval_map": (
                bool(cfg.get("eval_map", False))
                and not np.isnan(meta_json["mean_map_re"])
            ),
        })

    if not records:
        raise ValueError(
            f"未找到符合 fixed_pairs 条件的有效实验记录 (检测到模式: {detected_modes}, 指定过滤: {test_mode})"
        )

    # 如果目录下同时存在 same_param 和 random_param 且未手动指定，默认选第一个并提示
    if test_mode is None and len(detected_modes) > 1:
        chosen_mode = sorted(list(detected_modes))[0]
        print(
            f"[提示] 检测到多种测试模式 {detected_modes}，当前默认绘制 '{chosen_mode}'。"
            f"如需绘制另一种，请传入参数 test_mode='...'"
        )
        records = [r for r in records if r["test_mode"] == chosen_mode]

    # 按步幅 stride 从小到大排序
    records.sort(key=lambda x: x["stride"])

    active_mode = records[0]["test_mode"]
    target_pairs = records[0]["target_pairs"]
    cred_level = records[0]["credibility_level"]
    cov_pct = int(round(cred_level * 100))
    has_map = any(r["eval_map"] for r in records)

    strides = np.array([r["stride"] for r in records])
    taus = np.array([r["tau"] for r in records])
    dim_total = len(records[0]["rmse_mean"])
    param_names = [r"$\theta_{\mathrm{drift}}$"] + [
        rf"$\alpha_{i+1}$" for i in range(dim_total - 1)
    ]

    # ================= 打印汇总统计表 =================
    print("\n" + "=" * 96)
    print(
        f"Fixed-Pairs 模式多步幅误差汇总 | 测试模式: {active_mode} | 固定样本对数 N = {target_pairs}"
    )
    print("-" * 96)
    print(
        f"{'步幅 m':<8} | {'跨度 tau':<10} | {'后验均值MRE':<12} | {'中位RE':<10} | {'MAP MRE':<10} | {'theta RMSE':<11} | {'alpha均RMSE':<12} | {f'{cov_pct}%覆盖率'}"
    )
    print("-" * 96)
    for r in records:
        map_s = f"{r['mean_map_re']:.2f}%" if r["eval_map"] else "N/A"
        print(
            f"m={r['stride']:<6d} | {r['tau']:<10.3f} | {r['mean_post_re']:<11.2f}% | "
            f"{r['median_post_re']:<9.2f}% | {map_s:<10} | {r['rmse_mean'][0]:<11.4f} | "
            f"{np.mean(r['rmse_mean'][1:]):<12.4f} | {np.mean(r['empirical_coverage']):.1f}%"
        )
    print("=" * 96 + "\n")

    # ================= 开始绘制 2x2 综合对比图 =================
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=220)
    fig.suptitle(
        f"Multi-Stride Inference Error Comparison (Budget: fixed_pairs, N={target_pairs} | Mode: {active_mode})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ---------------------------------------------------------
    # 子图 1 (左上): 整体参数相对误差 (MRE / Median / IQR / MAP)
    # ---------------------------------------------------------
    ax1 = axes[0, 0]
    post_mre = np.array([r["mean_post_re"] for r in records])
    post_med = np.array([r["median_post_re"] for r in records])
    q25 = np.array([r["q25_post_re"] for r in records])
    q75 = np.array([r["q75_post_re"] for r in records])

    ax1.plot(
        taus,
        post_mre,
        marker="o",
        linewidth=2.3,
        color="#1f77b4",
        label="Posterior Mean MRE",
    )
    ax1.plot(
        taus,
        post_med,
        marker="s",
        linestyle="--",
        linewidth=1.9,
        color="#ff7f0e",
        label="Posterior Median RE",
    )
    ax1.fill_between(
        taus, q25, q75, color="#1f77b4", alpha=0.16, label="25% - 75% IQR"
    )

    if has_map:
        map_mre = np.array([r["mean_map_re"] for r in records])
        ax1.plot(
            taus,
            map_mre,
            marker="^",
            linestyle=":",
            linewidth=2.0,
            color="#2ca02c",
            label="MAP Point MRE",
        )

    # 标注最优步幅位置
    best_idx = int(np.argmin(post_mre))
    ax1.scatter(
        [taus[best_idx]],
        [post_mre[best_idx]],
        s=130,
        facecolors="none",
        edgecolors="crimson",
        linewidths=2.2,
        zorder=5,
    )
    for r in records:
        ax1.annotate(
            f"m={r['stride']}\n({r['mean_post_re']:.1f}%)",
            (r["tau"], r["mean_post_re"]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8,
        )

    ax1.set_xscale("log")
    ax1.set_xticks(taus)
    ax1.set_xticklabels([f"{t:.2f}" for t in taus])
    ax1.set_xlabel(
        r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)",
        fontsize=10.5,
    )
    ax1.set_ylabel("Relative Parameter Error (%)", fontsize=10.5)
    ax1.set_title(
        "(a) Overall Relative Error vs. Stride Horizon",
        fontsize=11.5,
        fontweight="bold",
    )
    ax1.grid(True, which="both", linestyle=":", alpha=0.6)
    ax1.legend(fontsize=9, loc="best")

    # ---------------------------------------------------------
    # 子图 2 (右上): 逐轨迹相对误差分布箱线图 (观察长尾与方差收敛)
    # ---------------------------------------------------------
    ax2 = axes[0, 1]
    box_data = [r["per_trial_post_re"] for r in records]
    box_labels = [f"m={r['stride']}\n(τ={r['tau']:.2f})" for r in records]

    bp = ax2.boxplot(
        box_data,
        tick_labels=box_labels,
        patch_artist=True,
        showmeans=True,
        meanprops=dict(
            marker="D",
            markeredgecolor="black",
            markerfacecolor="crimson",
            markersize=5,
        ),
        medianprops=dict(color="navy", linewidth=1.8),
    )
    cmap = plt.cm.Blues(np.linspace(0.35, 0.85, len(records)))
    for patch, color in zip(bp["boxes"], cmap):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax2.set_ylabel("Per-Trial Relative Error (%)", fontsize=10.5)
    ax2.set_title(
        "(b) Trial-wise Error Distribution & Variance Across Strides",
        fontsize=11.5,
        fontweight="bold",
    )
    ax2.grid(True, axis="y", linestyle=":", alpha=0.6)

    # ---------------------------------------------------------
    # 子图 3 (左下): 各独立参数 (theta_drift vs alpha_i) 的 RMSE 对比
    # ---------------------------------------------------------
    ax3 = axes[1, 0]
    palette = ["#d62728", "#17becf", "#9467bd", "#8c564b", "#e377c2"]
    for i, p_name in enumerate(param_names):
        p_rmse = np.array([r["rmse_mean"][i] for r in records])
        ax3.plot(
            taus,
            p_rmse,
            marker="D" if i == 0 else "o",
            linestyle="-" if i == 0 else "--",
            linewidth=2.3 if i == 0 else 1.8,
            color=palette[i % len(palette)],
            label=f"{p_name} RMSE",
        )

    ax3.set_xscale("log")
    ax3.set_xticks(taus)
    ax3.set_xticklabels([f"{t:.2f}" for t in taus])
    ax3.set_xlabel(
        r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)",
        fontsize=10.5,
    )
    ax3.set_ylabel("Posterior Mean RMSE", fontsize=10.5)
    ax3.set_title(
        "(c) Per-Parameter RMSE Evolution (Drift vs. Stationary Shape)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax3.grid(True, which="both", linestyle=":", alpha=0.6)
    ax3.legend(fontsize=9, loc="best")

    # ---------------------------------------------------------
    # 子图 4 (右下): 全贝叶斯 90% HPD 经验覆盖率校准诊断
    # ---------------------------------------------------------
    ax4 = axes[1, 1]
    theta_cov = np.array([r["empirical_coverage"][0] for r in records])
    alpha_cov = np.array([np.mean(r["empirical_coverage"][1:]) for r in records])
    overall_cov = np.array([np.mean(r["empirical_coverage"]) for r in records])

    ax4.plot(
        taus,
        overall_cov,
        marker="o",
        linewidth=2.4,
        color="navy",
        label="Overall Mean Coverage",
    )
    ax4.plot(
        taus,
        theta_cov,
        marker="D",
        linestyle="--",
        linewidth=1.8,
        color="#d62728",
        label=r"$\theta_{\mathrm{drift}}$ Coverage",
    )
    ax4.plot(
        taus,
        alpha_cov,
        marker="s",
        linestyle="--",
        linewidth=1.8,
        color="#17becf",
        label=r"$\alpha$ Mean Coverage",
    )
    ax4.axhline(
        cov_pct,
        color="black",
        linestyle="--",
        linewidth=1.6,
        label=f"Nominal Target ({cov_pct}%)",
    )
    ax4.axhspan(
        cov_pct - 5,
        min(100, cov_pct + 5),
        color="gray",
        alpha=0.12,
        label="±5% Calibration Band",
    )

    ax4.set_xscale("log")
    ax4.set_xticks(taus)
    ax4.set_xticklabels([f"{t:.2f}" for t in taus])
    ax4.set_ylim(0, 105)
    ax4.set_xlabel(
        r"Observation Horizon $\tau = m \cdot \Delta t$ (log scale)",
        fontsize=10.5,
    )
    ax4.set_ylabel(f"{cov_pct}% HPD Empirical Coverage (%)", fontsize=10.5)
    ax4.set_title(
        "(d) Bayesian Credible Interval Calibration Across Strides",
        fontsize=11.5,
        fontweight="bold",
    )
    ax4.grid(True, which="both", linestyle=":", alpha=0.6)
    ax4.legend(fontsize=8.5, loc="lower left")

    plt.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=220)
    plt.show()
    print(f"[完成] 对比图表已保存至: {save_path}")


if __name__ == "__main__":
    # 如果目录下同时跑了 same_param 和 random_param，可通过 test_mode="same_param" 或 "random_param" 分别出图
    load_and_plot_fixed_pairs(
        results_dir="data/same_param_fixed_pairs",
        test_mode=None,
        save_path="img/fixed_pairs_multi_stride_comparison.png",
    )