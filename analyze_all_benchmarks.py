import os
import glob
import json
import numpy as np
import matplotlib.pyplot as plt


def load_all_segments(archive_dir: str = "./data"):
    """Scan the archive directory for all segment_*.npz and summary.json files."""
    npz_files = sorted(glob.glob(os.path.join(archive_dir, "**", "segment_*.npz"), recursive=True))
    if not npz_files:
        raise FileNotFoundError(f"No segment_*.npz files found in '{archive_dir}' or its subdirectories.")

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
            continue  # Skip irregular data and focus on stride-sequence analysis.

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
            # Per-trajectory details for subsequent stratified analysis.
            "true_params": t_val,
            "post_means": m_val,
            "hits": h_val,
            "trial_re": trial_re,
            "trial_theta_err": trial_theta_err,
            "trial_alpha_rmse": trial_alpha_rmse,
        })

    # Print the archive inventory.
    summary_map = {}
    for d in dataset:
        key = (d["test_mode"], d["budget_mode"])
        summary_map.setdefault(key, []).append(d["stride"])

    print("\n" + "=" * 75)
    print(f"Scanned archive directory: {os.path.abspath(archive_dir)} ({len(dataset)} segment files loaded)")
    for (tm, bm), strides in sorted(summary_map.items()):
        print(f"  - [{tm:<12} | {bm:<13}] -> Completed strides m = {sorted(strides)}")
    print("=" * 75 + "\n")
    return dataset


def plot_budget_comparison(dataset, test_mode: str = "same_param", save_dir: str = "analysis_plots"):
    """
    Analysis 1: Compare fixed_pairs (equal sample count) with fixed_horizon (equal total duration)
    while controlling for sample shrinkage and time-scale signal-to-noise effects.
    """
    fp_recs = sorted([d for d in dataset if d["test_mode"] == test_mode and d["budget_mode"] == "fixed_pairs"], key=lambda x: x["stride"])
    fh_recs = sorted([d for d in dataset if d["test_mode"] == test_mode and d["budget_mode"] == "fixed_horizon"], key=lambda x: x["stride"])

    if not fp_recs or not fh_recs:
        print(f"[Skipping dual-budget comparison] '{test_mode}' mode does not yet contain both fixed_pairs and fixed_horizon data.")
        return

    os.makedirs(save_dir, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), dpi=220)
    fig.suptitle(f"Budget Protocol Comparison: fixed_pairs vs. fixed_horizon ({test_mode})", fontsize=13.5, fontweight="bold")

    # (a) Overall MRE comparison.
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

    # (b) theta_drift RMSE comparison.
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

    # (c) Empirical 90% HPD coverage comparison.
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
    print(f"[Chart generated] Dual-budget comparison plot saved to: {out_path}")


def plot_theta_stratified_analysis(dataset, budget_mode: str = "fixed_pairs", save_dir: str = "analysis_plots"):
    """
    Analysis 2: Stratify random_param results by true drift theta (low, medium, and high drift)
    and test whether the dimensionless time scale theta * tau exhibits a collapse pattern.
    """
    recs = sorted([d for d in dataset if d["test_mode"] == "random_param" and d["budget_mode"] == budget_mode], key=lambda x: x["stride"])
    if not recs:
        print(f"[Skipping stratified analysis] No random_param + {budget_mode} data found.")
        return

    os.makedirs(save_dir, exist_ok=True)
    # Determine tertile thresholds from the theta distribution shared by all slices.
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

    # Left: physical time span tau vs. stratified relative error.
    ax1 = axes[0]
    # Right: dimensionless evolution measure (theta_group_mean * tau) vs. stratified relative error.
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
    print(f"[Chart generated] Theta stratification and dimensionless-collapse plot saved to: {out_path}")


if __name__ == "__main__":
    # Place each completed cloud run's segment_*.npz and summary.json files in archive_dir
    # (subdirectories are supported) to enable automatic aggregation.
    all_data = load_all_segments(archive_dir="./data")

    # 1. Automatically compare fixed_pairs vs. fixed_horizon when both datasets are available.
    plot_budget_comparison(all_data, test_mode="same_param", save_dir="analysis_plots")
    plot_budget_comparison(all_data, test_mode="random_param", save_dir="analysis_plots")

    # 2. Stratify random_param results by theta and test dimensionless time-scale behavior.
    plot_theta_stratified_analysis(all_data, budget_mode="fixed_pairs", save_dir="analysis_plots")
    plot_theta_stratified_analysis(all_data, budget_mode="fixed_horizon", save_dir="analysis_plots")