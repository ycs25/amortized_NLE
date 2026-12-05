import argparse
from typing import Optional, Dict, Any, Union
import numpy as np
import torch
from torch.distributions import biject_to
from sbi.inference.potentials.base_potential import BasePotential
from sbi.inference import MCMCPosterior, VIPosterior
from sbi.diagnostics import run_tarp
from sbi.utils import BoxUniform

from simulation import DirichletDiffusionSimulator
from utility import (
    SimplexTransform,
    build_condition_tensor,
    build_box_prior,
    pack_observations,
    unpack_observations,
    trajectory_to_nonoverlapping_pairs,
    load_surrogate_checkpoint,
    sample_uniform_simplex,
)


class DirichletSDEPotential(BasePotential):
    """
    Full-Bayes potential function compatible with sbi:
    log p(theta | X_obs) = log p(X_obs | theta) + log p(theta).
    - Directly evaluates the exact Markov transition log-likelihood of the multiscale conditional-flow
      surrogate at any time span tau.
    - Includes the Jacobian correction for time-scale-normalized displacement
      (y_{t+tau} - y_t) / sqrt(tau).
    - Uses eval_chunk_size GPU-memory chunking and precomputed observation features for high
      throughput with low memory usage.
    """
    def __init__(
        self,
        flow_net: torch.nn.Module,
        prior: torch.distributions.Distribution,
        dimension: int,
        predict_scaled_residual: bool = True,
        eval_chunk_size: int = 32768,
        use_prior: bool = True,
        device: Union[str, torch.device] = "cuda"
    ):
        super().__init__(prior=prior, x_o=None, device=str(device))
        self.flow_net = flow_net
        self.dimension = int(dimension)
        self.latent_dim = self.dimension - 1
        self.predict_scaled_residual = bool(predict_scaled_residual)
        self.eval_chunk_size = int(eval_chunk_size)
        self.use_prior = bool(use_prior)
        self.transform = SimplexTransform()

        # Precache observation features to avoid repeating the Simplex -> R^(d-1) transform across thousands of MCMC calls.
        self._cached_x_o_ptr: Optional[int] = None
        self._cached_y_t: Optional[torch.Tensor] = None
        self._cached_target: Optional[torch.Tensor] = None
        self._cached_tau: Optional[torch.Tensor] = None
        self._cached_total_log_jac: Optional[torch.Tensor] = None

    def _prepare_observation_cache(self):
        """
        Preprocess the injected observation x_o into latent-space features and the total Jacobian constant:
        log p_X(x_{t+tau} | x_t, theta, tau)
          = log p_phi(target | y_t, theta, log_tau)
            + log |det(dy_{t+tau} / dx_{t+tau})|
            - 0.5 * (d - 1) * log(tau)   [when predict_scaled_residual=True]
        """
        if self.x_o is None:
            raise ValueError("Observation data must be injected with set_x() or set_default_x() first.")

        curr_ptr = self.x_o.data_ptr()
        if self._cached_x_o_ptr == curr_ptr and self._cached_y_t is not None:
            return

        x_t, x_next, tau = unpack_observations(self.x_o, self.dimension)
        y_t = self.transform.to_real(x_t)
        y_next = self.transform.to_real(x_next)

        # 1. Log-Jacobian term for the Simplex -> R^(d-1) transform.
        simplex_log_jac = self.transform.log_abs_det_jacobian_x_to_y(x_next).sum()

        # 2. Time-scale-normalized displacement target and scaled-Jacobian correction.
        if self.predict_scaled_residual:
            tau_clamped = torch.clamp(tau, min=1e-8)
            target = (y_next - y_t) / torch.sqrt(tau_clamped)
            scale_log_jac = -0.5 * float(self.latent_dim) * torch.log(tau_clamped).sum()
        else:
            target = y_next
            scale_log_jac = torch.tensor(0.0, device=y_t.device, dtype=y_t.dtype)

        self._cached_x_o_ptr = curr_ptr
        self._cached_y_t = y_t
        self._cached_target = target
        self._cached_tau = tau
        self._cached_total_log_jac = simplex_log_jac + scale_log_jac

    def _compute_log_likelihood(self, theta: torch.Tensor) -> torch.Tensor:
        """
        Memory-safe chunked vectorized log-likelihood evaluation:
        Given candidate parameters with shape (B, 1+d), return the full-trajectory joint
        log-likelihood for each parameter set, with shape (B,).
        """
        self._prepare_observation_cache()
        y_t = self._cached_y_t
        target = self._cached_target
        tau = self._cached_tau
        total_log_jac = self._cached_total_log_jac

        B = theta.shape[0]
        N_obs = y_t.shape[0]

        b_step = max(1, self.eval_chunk_size // max(1, N_obs))
        log_lik_chunks = []

        for b0 in range(0, B, b_step):
            b1 = min(b0 + b_step, B)
            b_cur = b1 - b0

            y_t_exp = y_t.unsqueeze(0).expand(b_cur, N_obs, -1).reshape(b_cur * N_obs, self.latent_dim)
            target_exp = target.unsqueeze(0).expand(b_cur, N_obs, -1).reshape(b_cur * N_obs, self.latent_dim)
            tau_exp = tau.unsqueeze(0).expand(b_cur, N_obs, -1).reshape(b_cur * N_obs, 1)
            theta_exp = theta[b0:b1].unsqueeze(1).expand(b_cur, N_obs, -1).reshape(b_cur * N_obs, -1)

            cond = build_condition_tensor(y_t=y_t_exp, theta=theta_exp, tau=tau_exp)
            # sbi DensityEstimator.loss(x, condition) returns per-sample NLL = -log p(x | condition).
            log_probs_y = -self.flow_net.loss(target_exp, condition=cond).reshape(b_cur, N_obs)
            log_lik_chunks.append(log_probs_y.sum(dim=1) + total_log_jac)

        return torch.cat(log_lik_chunks, dim=0)

    def __call__(self, theta: torch.Tensor, track_gradients: bool = True) -> torch.Tensor:
        orig_device = theta.device
        theta = torch.atleast_2d(theta).to(self.device)
        with torch.set_grad_enabled(track_gradients):
            log_lik = self._compute_log_likelihood(theta)

            if self.use_prior and self.prior is not None:
                log_prior = self.prior.log_prob(theta)
                log_lik = torch.where(torch.isfinite(log_prior), log_lik + log_prior, log_prior)

            return log_lik.to(orig_device)


class BayesianSDEInferencer:
    """
    Unified parameter-inference and full-Bayes uncertainty-quantification engine:
    - Point estimates: multi-start L-BFGS optimization for MAP / MLE.
    - Full-Bayes posterior sampling: sbi MCMCPosterior (Vectorized Slice / NUTS) or VIPosterior.
    - Uncertainty quantification: posterior mean, median, standard deviation, and HPD intervals.
    """
    def __init__(
        self,
        flow_net: torch.nn.Module,
        metadata: Dict[str, Any],
        eval_chunk_size: int = 32768,
        device: Optional[str] = None
    ):
        self.device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.flow_net = flow_net.to(self.device)
        self.flow_net.eval()
        for p in self.flow_net.parameters():
            p.requires_grad = False

        self.metadata = metadata
        self.dimension = int(metadata["dimension"])
        self.predict_scaled_residual = bool(metadata.get("predict_scaled_residual", False))
        self.eval_chunk_size = int(eval_chunk_size)

        self.prior = build_box_prior(
            dimension=self.dimension, 
            device=self.device, 
            theta_bounds=metadata.get("theta_prior", (0.5, 6.0)), 
            alpha_bounds=metadata.get("alpha_prior", (0.5, 3.0))
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        eval_chunk_size: int = 32768,
        device: Optional[str] = None
    ) -> "BayesianSDEInferencer":
        dev = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        flow_net, meta = load_surrogate_checkpoint(checkpoint_path, device=dev)
        return cls(
            flow_net=flow_net,
            metadata=meta,
            eval_chunk_size=eval_chunk_size,
            device=dev
        )

    def build_potential(self, use_prior: bool = True) -> DirichletSDEPotential:
        return DirichletSDEPotential(
            flow_net=self.flow_net,
            prior=self.prior,
            dimension=self.dimension,
            predict_scaled_residual=self.predict_scaled_residual,
            eval_chunk_size=self.eval_chunk_size,
            use_prior=use_prior,
            device=self.device
        )

    def point_estimate(
        self,
        packed_x_o: torch.Tensor,
        mode: str = "MAP",
        num_restarts: int = 4,
        candidate_pool_size: int = 256,
        max_iter: int = 100
    ) -> np.ndarray:
        """
        Find MAP or MLE point estimates with intelligent multi-start L-BFGS:
        batch-evaluate candidate_pool_size prior samples, use GPU-memory chunking for one forward pass,
        and select the Top-K candidates with the highest potential as L-BFGS starting points.
        """
        use_prior = (mode.upper() == "MAP")
        potential = self.build_potential(use_prior=use_prior)
        potential.set_x(packed_x_o.to(self.device))

        # 1. Batch-screen for high-quality initial points.
        n_pool = max(num_restarts, candidate_pool_size)
        with torch.no_grad():
            candidates = self.prior.sample((n_pool,))
            scores = potential(candidates, track_gradients=False)
            valid_mask = torch.isfinite(scores)
            if valid_mask.any():
                valid_candidates = candidates[valid_mask]
                valid_scores = scores[valid_mask]
                top_k = min(num_restarts, len(valid_candidates))
                top_indices = torch.topk(valid_scores, k=top_k).indices
                init_thetas = valid_candidates[top_indices]
            else:
                init_thetas = candidates[:num_restarts]

        # 2. Locally refine the selected high-potential points with L-BFGS.
        transform_to_box = biject_to(self.prior.support)
        best_val = -float("inf")
        best_theta = init_thetas[0].detach().cpu().numpy()

        for i in range(len(init_thetas)):
            u = transform_to_box.inv(init_thetas[i]).detach().clone().requires_grad_(True)
            optimizer = torch.optim.LBFGS(
                [u],
                lr=1.0,
                max_iter=max_iter,
                tolerance_grad=1e-6,
                tolerance_change=1e-8,
                line_search_fn="strong_wolfe"
            )

            def closure():
                optimizer.zero_grad()
                theta_curr = transform_to_box(u).unsqueeze(0)
                log_target = potential(theta_curr, track_gradients=True).squeeze()
                log_jac = transform_to_box.log_abs_det_jacobian(u, theta_curr.squeeze(0)).sum()
                loss = -(log_target + log_jac)
                if torch.isnan(loss) or torch.isinf(loss):
                    return torch.tensor(1e8, device=self.device, requires_grad=True)
                loss.backward()
                return loss

            try:
                optimizer.step(closure)
                with torch.no_grad():
                    theta_final = transform_to_box(u).unsqueeze(0)
                    score = float(potential(theta_final, track_gradients=False).item())
                    if np.isfinite(score) and score > best_val:
                        best_val = score
                        best_theta = theta_final.squeeze(0).cpu().numpy()
            except Exception:
                continue

        return best_theta

    def build_posterior(
        self,
        inference_method: str = "mcmc",
        mcmc_method: str = "slice_np_vectorized",
        num_chains: int = 16,
        warmup_steps: int = 150,
        thin: int = 2
    ):
        """
        Construct a standard sbi Posterior object that can be passed directly to
        sbi.diagnostics.run_tarp or run_sbc.
        """
        potential = self.build_potential(use_prior=True)
        cpu_prior = build_box_prior(
                dimension=self.dimension,
                device="cpu",
                theta_bounds=self.metadata.get("theta_prior", (0.5, 6.0)),
                alpha_bounds=self.metadata.get("alpha_prior", (0.5, 3.0))
        )
        
        if inference_method == "mcmc":
            return MCMCPosterior(
                potential_fn=potential,
                proposal=cpu_prior,
                method=mcmc_method,
                num_chains=num_chains,
                warmup_steps=warmup_steps,
                thin=thin,
                device="cpu"
            )
        elif inference_method == "vi":
            return VIPosterior(
                potential_fn=potential,
                prior=cpu_prior,
                device=str(self.device)
            )
        else:
            raise ValueError(f"Unsupported inference mode: {inference_method}")

    def sample_posterior(
        self,
        packed_x_o: torch.Tensor,
        num_samples: int = 1000,
        method: str = "slice_np_vectorized",
        num_chains: int = 16,
        warmup_steps: int = 150,
        thin: int = 2,
        num_candidate_samples: int = 1024
    ) -> torch.Tensor:
        """
        Run full-Bayes MCMC posterior sampling and return posterior samples with shape (num_samples, 1+d).
        The default uses 16 vectorized slice chains with thin=2 for a balance of sampling speed
        and low within-chain autocorrelation.
        """
        posterior = self.build_posterior(
            inference_method="mcmc",
            mcmc_method=method,
            num_chains=num_chains,
            warmup_steps=warmup_steps,
            thin=thin
        )
        posterior.set_default_x(packed_x_o.to(self.device))
        samples = posterior.sample(
            (num_samples,),
            init_strategy="sir",
            init_strategy_parameters={"num_candidate_samples": num_candidate_samples},
            show_progress_bars=False
        )
        return samples

    @staticmethod
    def summarize_posterior(
        samples: Union[np.ndarray, torch.Tensor],
        credibility_level: float = 0.90
    ) -> Dict[str, np.ndarray]:
        """
        Compute full-Bayes posterior statistics and minimum-volume HPD credible intervals.
        """
        arr = samples.detach().cpu().numpy() if isinstance(samples, torch.Tensor) else np.asarray(samples)
        n_samples, param_dim = arr.shape
        interval_len = int(np.floor(credibility_level * n_samples))

        hpd_low = np.zeros(param_dim)
        hpd_high = np.zeros(param_dim)

        for j in range(param_dim):
            sorted_col = np.sort(arr[:, j])
            widths = sorted_col[interval_len:] - sorted_col[:n_samples - interval_len]
            min_idx = int(np.argmin(widths))
            hpd_low[j] = sorted_col[min_idx]
            hpd_high[j] = sorted_col[min_idx + interval_len]

        return {
            "mean": np.mean(arr, axis=0),
            "median": np.median(arr, axis=0),
            "std": np.std(arr, axis=0),
            "hpd_low": hpd_low,
            "hpd_high": hpd_high,
            "credibility_level": credibility_level,
        }


def evaluate_empirical_coverage(
    inferencer: BayesianSDEInferencer,
    num_trials: int = 30,
    traj_len: float = 12.0,
    dt: float = 0.01,
    stride: int = 10,
    num_posterior_samples: int = 800,
    credibility_level: float = 0.90
) -> Dict[str, Any]:
    """
    Full-Bayes calibration and coverage check (Simulation-Based Coverage & TARP):
    Draw num_trials true parameter sets from the prior, simulate observation trajectories,
    and verify empirical hit rates for 90% HPD credible intervals.
    """
    thetas_true = inferencer.prior.sample((num_trials,))
    hits = np.zeros((num_trials, 1 + inferencer.dimension), dtype=bool)
    xs_list = []

    for i in range(num_trials):
        th_vec = thetas_true[i].cpu().numpy()
        sim = DirichletDiffusionSimulator(theta=float(th_vec[0]), alpha=th_vec[1:].astype(np.float64))
        x0 = sample_uniform_simplex(inferencer.dimension)
        X_traj, _, _, _ = sim.simulate(trange=(0.0, traj_len), dt=dt, start=x0)

        x_t, x_next, tau = trajectory_to_nonoverlapping_pairs(X_traj, dt=dt, stride=stride)
        packed_x = pack_observations(x_t, x_next, tau, device=inferencer.device)
        xs_list.append(packed_x.cpu())

        post_samples = inferencer.sample_posterior(
            packed_x_o=packed_x,
            num_samples=num_posterior_samples,
            method="slice_np_vectorized",
            num_chains=12,
            warmup_steps=100,
            thin=2
        )
        summary = inferencer.summarize_posterior(post_samples, credibility_level=credibility_level)
        hits[i] = (th_vec >= summary["hpd_low"]) & (th_vec <= summary["hpd_high"])

    posterior = inferencer.build_posterior(
        inference_method="mcmc",
        mcmc_method="slice_np_vectorized",
        num_chains=12,
        warmup_steps=100,
        thin=2
    )
    ecp, alpha_grid = run_tarp(
        thetas=thetas_true.cpu(),
        xs=torch.stack(xs_list, dim=0),
        posterior=posterior,
        num_posterior_samples=num_posterior_samples,
        show_progress_bars=False
    )

    return {
        "nominal_level": credibility_level,
        "marginal_empirical_coverage": np.mean(hits, axis=0),
        "tarp_ecp": ecp.numpy(),
        "tarp_alpha": alpha_grid.numpy(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Full-Bayes multiscale SDE parameter inference and uncertainty quantification with sbi")
    parser.add_argument("--model_path", type=str, default="model/best_sbi_surrogate.pt")
    parser.add_argument("--theta_true", type=float, default=2.5)
    parser.add_argument("--alpha_true", type=float, nargs="+", default=[1.2, 0.8, 1.5])
    parser.add_argument("--stride", type=int, default=30, help="Observation stride multiplier m (supports arbitrary spans)")
    parser.add_argument("--traj_len", type=float, default=15.0)
    parser.add_argument("--dt", type=float, default=0.01)
    parser.add_argument("--num_samples", type=int, default=1000)
    parser.add_argument("--eval_chunk_size", type=int, default=32768)
    args = parser.parse_args()

    true_alpha = np.array(args.alpha_true, dtype=np.float64)
    true_params = np.concatenate([[args.theta_true], true_alpha])

    # 1. Generate a non-equilibrium test trajectory.
    sim = DirichletDiffusionSimulator(theta=args.theta_true, alpha=true_alpha)
    x0 = sample_uniform_simplex(len(true_alpha))
    X_test, _, _, _ = sim.simulate(trange=(0.0, args.traj_len), dt=args.dt, start=x0)

    x_t, x_next, tau = trajectory_to_nonoverlapping_pairs(X_test, dt=args.dt, stride=args.stride)
    packed_obs = pack_observations(x_t, x_next, tau)

    # 2. Load the sbi surrogate inference engine.
    inferencer = BayesianSDEInferencer.from_checkpoint(
        checkpoint_path=args.model_path,
        eval_chunk_size=args.eval_chunk_size
    )

    tau_val = args.stride * args.dt
    print(
        f"Test span tau={tau_val:.3f} (m={args.stride}) | "
        f"Scaled residual mode: {inferencer.predict_scaled_residual}"
    )

    # 3. MAP point estimate.
    map_est = inferencer.point_estimate(packed_obs, mode="MAP", num_restarts=4)
    rel_err_map = float(np.linalg.norm(map_est - true_params) / np.linalg.norm(true_params))

    # 4. Full-Bayes MCMC posterior sampling with a 90% HPD credible interval.
    post_samples = inferencer.sample_posterior(
        packed_x_o=packed_obs,
        num_samples=args.num_samples,
        method="slice_np_vectorized",
        num_chains=16,
        warmup_steps=150,
        thin=2
    )
    summary = inferencer.summarize_posterior(post_samples, credibility_level=0.90)
    rel_err_mean = float(np.linalg.norm(summary["mean"] - true_params) / np.linalg.norm(true_params))

    param_names = ["theta_drift"] + [f"alpha_{i+1}" for i in range(len(true_alpha))]
    print(f"\nFull-Bayes inference results for stride m={args.stride} (tau={tau_val:.3f}):")
    print("=" * 80)
    print(f"{'Parameter':<14} | {'True':<8} | {'MAP estimate':<9} | {'Posterior mean +/- std':<18} | {'90% HPD interval'}")
    print("-" * 80)
    for idx, name in enumerate(param_names):
        m_val = summary["mean"][idx]
        s_val = summary["std"][idx]
        lo, hi = summary["hpd_low"][idx], summary["hpd_high"][idx]
        print(f"{name:<14} | {true_params[idx]:<8.4f} | {map_est[idx]:<9.4f} | {m_val:6.4f} ± {s_val:6.4f}   | [{lo:.4f}, {hi:.4f}]")
    print("=" * 80)
    print(f"MAP relative error: {rel_err_map:.2%} | Posterior mean relative error: {rel_err_mean:.2%}")