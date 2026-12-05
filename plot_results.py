import os
import glob
import json
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt


def load_and_plot_fixed_pairs(
    results_dir: str = "data/same_param_fixed_pairs",
    test_mode: Optional[str] = None,  # Optional: "same_param" or "random_param"; None detects it automatically.
    save_path: str = "img/fixed_pairs_multi_stride_comparison.png",
):
    """
    Load fixed_pairs segment results for each stride in cloud_results and plot the combined error comparison.
    """
    npz_files = sorted(glob.glob(os.path.join(results_dir, "segment_*.npz")))
    if not npz_files:
        raise FileNotFoundError(
            f"No segment_*.npz files found in '{results_dir}'."
        )

    records = []
    detected_modes = set()

    for npz_path in npz_files:
        json_path = npz_path.replace(".npz", "_summary.json")
        if not os.path.exists(json_path):
            print(f"[Skipped] Missing corresponding summary JSON file: {json_path}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            meta_json = json.load(f)

        cfg = meta_json.get("config", {})
        b_mode = cfg.get("budget_mode", "")
        t_mode = cfg.get("test_mode", "unknown")
        stride = cfg.get("stride", None)

        # Keep only fixed_pairs experiments with fixed stride m (exclude irregular experiments).
        if b_mode != "fixed_pairs" or not isinstance(stride, int):
            continue

        detected_modes.add(t_mode)
        if test_mode is not None and t_mode != test_mode:
            continue

        data = np.load(npz_path)
        true_params = data["true_params"]  # (N_trials, 1+d)
        post_means = data["post_means"]  # (N_trials, 1+d)
        map_ests = data["map_ests"] if "map_ests" in data else None

        # Filter valid trajectories and recompute per-trajectory errors for box plots and distributions.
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
            f"No valid fixed_pairs experiment records found (detected modes: {detected_modes}; requested filter: {test_mode})"
        )

    # If both same_param and random_param are present and no mode is specified, choose the first and notify the user.
    if test_mode is None and len(detected_modes) > 1:
        chosen_mode = sorted(list(detected_modes))[0]
        print(
            f"[Info] Multiple test modes detected: {detected_modes}; defaulting to '{chosen_mode}'."
            f"To plot another mode, pass test_mode='...'."
        )
        records = [r for r in records if r["test_mode"] == chosen_mode]

    # Sort strides from smallest to largest.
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

    # ================= Print summary statistics table =================
    print("\n" + "=" * 96)
    print(
        f"Fixed-Pairs multi-stride error summary | Test mode: {active_mode} | Fixed pair count N = {target_pairs}"
    )
    print("-" * 96)
    print(
        f"{'Stride m':<8} | {'Span tau':<10} | {'Posterior mean MRE':<12} | {'Median RE':<10} | {'MAP MRE':<10} | {'theta RMSE':<11} | {'Mean alpha RMSE':<12} | {f'{cov_pct}% coverage'}"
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

    # ================= Draw the 2x2 comparison figure =================
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=220)
    fig.suptitle(
        f"Multi-Stride Inference Error Comparison (Budget: fixed_pairs, N={target_pairs} | Mode: {active_mode})",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # ---------------------------------------------------------
    # Subplot 1 (upper left): overall parameter relative error (MRE / Median / IQR / MAP).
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

    # Mark the optimal stride.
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
    # Subplot 2 (upper right): per-trajectory relative-error distribution (long tails and variance convergence).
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
    # Subplot 3 (lower left): RMSE comparison for individual parameters (theta_drift vs. alpha_i).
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
    # Subplot 4 (lower right): empirical 90% HPD coverage calibration for full-Bayes inference.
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
    print(f"[Complete] Comparison figure saved to: {save_path}")


if __name__ == "__main__":
    # If both same_param and random_param are evaluated, pass test_mode="same_param" or "random_param" to plot separately.
    load_and_plot_fixed_pairs(
        results_dir="data/same_param_fixed_pairs",
        test_mode=None,
        save_path="img/fixed_pairs_multi_stride_comparison.png",
    )