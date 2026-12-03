import os
import argparse
from concurrent.futures import ProcessPoolExecutor
from typing import Optional, Tuple, Dict, Any
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from tqdm import tqdm

from simulation import DirichletDiffusionSimulator
from utility import (
    SimplexTransform,
    sample_uniform_simplex,
    extract_multi_horizon_pairs,
    build_condition_tensor,
    build_box_prior,
    create_sbi_flow_estimator,
    save_surrogate_checkpoint,
)


def compute_scaled_target(
    y_t: torch.Tensor,
    y_next: torch.Tensor,
    tau: torch.Tensor,
    predict_scaled_residual: bool = True
) -> torch.Tensor:
    """
    计算流网络的预测目标张量:
    - predict_scaled_residual=True : y_tilde = (y_{t+tau} - y_t) / sqrt(tau)
      使跨 50 倍时间尺度的扩散位移方差保持在 O(1) 同量级，彻底消除极小 tau 下的样条过度平滑偏差。
    - predict_scaled_residual=False: 直接预测绝对坐标 y_{t+tau}
    """
    if not predict_scaled_residual:
        return y_next
    tau_col = tau.unsqueeze(-1) if tau.dim() == 1 else tau
    return (y_next - y_t) / torch.sqrt(torch.clamp(tau_col, min=1e-8))


def load_npz_as_flow_tensors(
    npz_path: str,
    transform: SimplexTransform,
    predict_scaled_residual: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """
    加载 generate_dataset_sbi.py 生成的连续多尺度数据集，转换为 sbi DensityEstimator 所需的 (target, condition) 张量
    """
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"未找到数据集: {npz_path}")

    data = np.load(npz_path)
    x_t = torch.from_numpy(data["x_t"].astype(np.float32))
    x_next = torch.from_numpy(data["x_next"].astype(np.float32))
    theta = torch.from_numpy(data["theta"].astype(np.float32))
    tau = torch.from_numpy(data["tau"].astype(np.float32))

    y_t = transform.to_real(x_t)
    y_next = transform.to_real(x_next)

    target = compute_scaled_target(y_t, y_next, tau, predict_scaled_residual=predict_scaled_residual)
    cond = build_condition_tensor(y_t=y_t, theta=theta, tau=tau)

    base_dt = float(data["dt"])
    sim_dt = float(data["sim_dt"]) if "sim_dt" in data else base_dt

    meta = {
        "dimension": int(data["dimension"]),
        "dt": base_dt,
        "sim_dt": sim_dt,
        "min_stride": float(data["min_stride"]) if "min_stride" in data else 1.0,
        "max_stride": float(data["max_stride"]) if "max_stride" in data else 50.0,
        "tau_min": float(torch.min(tau).item()),
        "tau_max": float(torch.max(tau).item()),
        "predict_scaled_residual": bool(predict_scaled_residual),
        "theta_prior": tuple(data["theta_prior"].tolist()) if "theta_prior" in data else (0.5, 6.0),
        "alpha_prior": tuple(data["alpha_prior"].tolist()) if "alpha_prior" in data else (0.5, 3.0),
    }
    return target, cond, meta


def _snle_sim_worker(args: Tuple) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    SNLE 主动学习并行仿真子任务：使用与离线数据集严格一致的 sim_dt 与连续浮点跨度采样
    """
    (
        theta_vec,
        trange,
        sim_dt,
        base_dt,
        min_stride,
        max_stride,
        pairs_per_traj,
        stride_sampling,
        seed
    ) = args

    if seed is not None:
        np.random.seed(seed)

    theta_drift = float(theta_vec[0])
    alpha_vec = np.asarray(theta_vec[1:], dtype=np.float64)

    sim = DirichletDiffusionSimulator(theta=theta_drift, alpha=alpha_vec)
    start_x = sample_uniform_simplex(sim.dimension)
    X_traj, _, _, _ = sim.simulate(trange=trange, dt=sim_dt, start=start_x, return_triplets=False)

    x_t, x_next, tau = extract_multi_horizon_pairs(
        X_traj=X_traj,
        dt=sim_dt,
        min_stride=min_stride,
        max_stride=max_stride,
        num_pairs=pairs_per_traj,
        stride_sampling=stride_sampling,
        base_dt=base_dt
    )
    theta_mat = np.tile(np.asarray(theta_vec, dtype=np.float32), (len(tau), 1))
    return x_t, x_next, theta_mat, tau


class SurrogateTrainer:
    """
    基于 sbi DensityEstimator (Neural Spline Flow / MAF) 的条件转移密度训练器：
    - 支持时间尺度归一化位移建模 (y_{t+tau} - y_t) / sqrt(tau)
    - 支持 Round 0 离线大规模摊销预训练 (Amortized NLE)
    - 支持 Round 1..R 顺序神经似然主动学习 (SNLE Active Learning)
    """
    def __init__(
        self,
        dimension: int,
        model_type: str = "zuko_nsf",
        hidden_features: int = 128,
        num_transforms: int = 8,
        num_bins: int = 16,
        predict_scaled_residual: bool = True,
        device: Optional[str] = None
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dimension = dimension
        self.predict_scaled_residual = predict_scaled_residual
        self.transform = SimplexTransform()

        self.model_config = {
            "dimension": dimension,
            "model_type": model_type,
            "hidden_features": hidden_features,
            "num_transforms": num_transforms,
            "num_bins": num_bins,
            "predict_scaled_residual": predict_scaled_residual,
        }
        self.flow_net = create_sbi_flow_estimator(
            dimension=dimension,
            model_type=model_type,
            hidden_features=hidden_features,
            num_transforms=num_transforms,
            num_bins=num_bins,
            device=self.device
        )

    def fit(
        self,
        target: torch.Tensor,
        cond: torch.Tensor,
        epochs: int = 30,
        batch_size: int = 1024,
        lr: float = 1e-3,
        weight_decay: float = 1e-6,
        val_ratio: float = 0.1,
        patience: int = 6,
        reinit_standardization: bool = True
    ) -> float:
        """
        使用 sbi DensityEstimator.loss() 最小化条件负对数似然 (NLL)
        """
        if reinit_standardization:
            idx_sub = torch.randperm(len(target))[:min(len(target), 50000)]
            from sbi.neural_nets import likelihood_nn
            net_builder = likelihood_nn(
                model=self.model_config["model_type"],
                hidden_features=self.model_config["hidden_features"],
                num_transforms=self.model_config["num_transforms"],
                num_bins=self.model_config["num_bins"],
                z_score_x="independent",
                z_score_theta="independent",
            )
            self.flow_net = net_builder(cond[idx_sub], target[idx_sub]).to(self.device)

        dataset = TensorDataset(target, cond)
        val_size = int(len(dataset) * val_ratio)
        train_size = len(dataset) - val_size
        train_ds, val_ds = torch.utils.data.random_split(
            dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42)
        )

        use_pin = (self.device.type == "cuda")
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, pin_memory=use_pin)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, pin_memory=use_pin)

        optimizer = torch.optim.AdamW(self.flow_net.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        best_val_loss = float("inf")
        best_state = None
        no_improve_epochs = 0

        for epoch in range(1, epochs + 1):
            self.flow_net.train()
            train_loss_sum, train_count = 0.0, 0
            for y_b, c_b in train_loader:
                y_b = y_b.to(self.device, non_blocking=use_pin)
                c_b = c_b.to(self.device, non_blocking=use_pin)

                optimizer.zero_grad()
                loss = self.flow_net.loss(y_b, condition=c_b).mean()
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.flow_net.parameters(), max_norm=5.0)
                optimizer.step()

                train_loss_sum += loss.item() * y_b.size(0)
                train_count += y_b.size(0)

            self.flow_net.eval()
            val_loss_sum, val_count = 0.0, 0
            with torch.no_grad():
                for y_b, c_b in val_loader:
                    y_b = y_b.to(self.device, non_blocking=use_pin)
                    c_b = c_b.to(self.device, non_blocking=use_pin)
                    v_loss = self.flow_net.loss(y_b, condition=c_b).mean()
                    if not (torch.isnan(v_loss) or torch.isinf(v_loss)):
                        val_loss_sum += v_loss.item() * y_b.size(0)
                        val_count += y_b.size(0)

            train_nll = train_loss_sum / max(train_count, 1)
            val_nll = val_loss_sum / max(val_count, 1)
            scheduler.step()

            if val_nll < best_val_loss - 1e-4:
                best_val_loss = val_nll
                best_state = {k: v.cpu().clone() for k, v in self.flow_net.state_dict().items()}
                no_improve_epochs = 0
            else:
                no_improve_epochs += 1

            print(
                f"Epoch [{epoch:02d}/{epochs:02d}] | Train NLL: {train_nll:.4f} | "
                f"Val NLL: {val_nll:.4f} | Best: {best_val_loss:.4f}"
            )

            if no_improve_epochs >= patience:
                print(f"触发早停 (Early Stopping at epoch {epoch})")
                break

        if best_state is not None:
            self.flow_net.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.flow_net.eval()
        return best_val_loss

    def run_snle_active_learning(
        self,
        packed_x_obs: torch.Tensor,
        initial_target: torch.Tensor,
        initial_cond: torch.Tensor,
        base_meta: Dict[str, Any],
        num_rounds: int = 3,
        sims_per_round: int = 2000,
        pairs_per_traj: int = 200,
        defensive_prior_ratio: float = 0.15,
        finetune_epochs: int = 12,
        save_path: str = "model/best_sbi_snle.pt",
        max_workers: Optional[int] = None
    ):
        """
        多轮顺序神经似然估计 (SNLE Active Learning)
        """
        from inference import BayesianSDEInferencer

        prior = build_box_prior(
            dimension=self.dimension,
            theta_bounds=base_meta["theta_prior"],
            alpha_bounds=base_meta["alpha_prior"],
            device=self.device
        )

        target_pool = initial_target
        cond_pool = initial_cond
        sim_dt = float(base_meta.get("sim_dt", base_meta["dt"]))
        base_dt = float(base_meta["dt"])
        rng = np.random.default_rng(12345)

        for r in range(1, num_rounds + 1):
            print(f"\n==================== SNLE Active Learning Round {r}/{num_rounds} ====================")
            full_meta_curr = {**base_meta, **self.model_config}
            inferencer = BayesianSDEInferencer(
                flow_net=self.flow_net,
                metadata=full_meta_curr,
                device=str(self.device)
            )
            n_post = int(sims_per_round * (1.0 - defensive_prior_ratio))
            n_prior = sims_per_round - n_post

            post_thetas = inferencer.sample_posterior(
                packed_x_o=packed_x_obs,
                num_samples=n_post,
                method="slice_np_vectorized",
                num_chains=16,
                warmup_steps=150
            )
            prior_thetas = prior.sample((n_prior,)).to(post_thetas.device)
            proposal_thetas = torch.cat([post_thetas, prior_thetas], dim=0).cpu().numpy()
            worker_seeds = rng.integers(0, 2**31 - 1, size=len(proposal_thetas))

            tasks = [
                (
                    theta_row,
                    (0.0, 6.0),
                    sim_dt,
                    base_dt,
                    base_meta["min_stride"],
                    base_meta["max_stride"],
                    pairs_per_traj,
                    "log_uniform",
                    int(worker_seeds[idx])
                )
                for idx, theta_row in enumerate(proposal_thetas)
            ]

            x_t_list, x_next_list, theta_list, tau_list = [], [], [], []
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                for xt_i, xn_i, th_i, tau_i in tqdm(
                    executor.map(_snle_sim_worker, tasks, chunksize=64),
                    total=len(tasks),
                    desc=f"Round {r} Simulating"
                ):
                    x_t_list.append(xt_i)
                    x_next_list.append(xn_i)
                    theta_list.append(th_i)
                    tau_list.append(tau_i)

            new_xt = torch.from_numpy(np.concatenate(x_t_list, axis=0))
            new_xn = torch.from_numpy(np.concatenate(x_next_list, axis=0))
            new_th = torch.from_numpy(np.concatenate(theta_list, axis=0))
            new_tau = torch.from_numpy(np.concatenate(tau_list, axis=0))

            new_y_t = self.transform.to_real(new_xt)
            new_y_next = self.transform.to_real(new_xn)
            new_target = compute_scaled_target(
                new_y_t, new_y_next, new_tau, predict_scaled_residual=self.predict_scaled_residual
            )
            new_cond = build_condition_tensor(new_y_t, new_th, new_tau)

            target_pool = torch.cat([target_pool, new_target], dim=0)
            cond_pool = torch.cat([cond_pool, new_cond], dim=0)
            print(f"累积训练转移对总数: {len(target_pool):,}")

            best_val = self.fit(
                target=target_pool,
                cond=cond_pool,
                epochs=finetune_epochs,
                batch_size=1024,
                lr=3e-4,
                reinit_standardization=False
            )
            full_meta = {**base_meta, **self.model_config, "best_val_loss": best_val, "snle_round": r}
            save_surrogate_checkpoint(save_path, self.flow_net, full_meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于 sbi (Neural Spline Flow) 的多尺度 SDE 转移密度训练器")
    parser.add_argument("--dataset_path", type=str, default="data/dirichlet_sde_sbi.npz")
    parser.add_argument("--model_type", type=str, default="zuko_nsf", choices=["zuko_nsf", "zuko_maf"])
    parser.add_argument("--hidden_features", type=int, default=128)
    parser.add_argument("--num_transforms", type=int, default=8)
    parser.add_argument("--num_bins", type=int, default=16, help="zuko_nsf 样条分箱数 (默认: 16)")
    parser.add_argument("--no_scaled_residual", action="store_true", help="禁用时间归一化位移建模，直接预测绝对坐标 y_{t+tau}")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--save_path", type=str, default="model/best_sbi_surrogate.pt")
    args = parser.parse_args()

    predict_scaled = not args.no_scaled_residual
    transform = SimplexTransform()
    target, cond, meta = load_npz_as_flow_tensors(
        args.dataset_path,
        transform,
        predict_scaled_residual=predict_scaled
    )

    trainer = SurrogateTrainer(
        dimension=meta["dimension"],
        model_type=args.model_type,
        hidden_features=args.hidden_features,
        num_transforms=args.num_transforms,
        num_bins=args.num_bins,
        predict_scaled_residual=predict_scaled
    )
    best_val = trainer.fit(
        target=target,
        cond=cond,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )

    full_meta = {**meta, **trainer.model_config, "best_val_loss": best_val}
    save_surrogate_checkpoint(args.save_path, trainer.flow_net, full_meta)
    print(f"\n模型已保存至: {args.save_path} (Best Val NLL: {best_val:.4f})")