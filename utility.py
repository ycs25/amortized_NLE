import os
from typing import Dict, Any, Tuple, Optional, Union
import numpy as np
import torch
from sbi.utils import BoxUniform
from sbi.neural_nets import likelihood_nn


class SimplexTransform:
    """
    Logit-Ratio Bijection transform and determinant of Jacobian for mapping between the standard simplex and R^{d-1}.:
    Simplex(d) <---> R^{d-1}
    """
    def __init__(self, eps: float = 1e-7):
        self.eps = eps

    def to_real(self, x: torch.Tensor) -> torch.Tensor:
        """
        Simplex (..., d) -> R^{d-1}: y_i = log(x_i) - log(x_d)
        """
        x_clamped = torch.clamp(x, min=self.eps)
        return torch.log(x_clamped[..., :-1]) - torch.log(x_clamped[..., -1:])

    def to_simplex(self, y: torch.Tensor) -> torch.Tensor:
        """
        R^{d-1} (..., d-1) -> Simplex (..., d)
        """
        zeros = torch.zeros((*y.shape[:-1], 1), device=y.device, dtype=y.dtype)
        y_aug = torch.cat([y, zeros], dim=-1)
        return torch.softmax(y_aug, dim=-1)

    def log_abs_det_jacobian_x_to_y(self, x: torch.Tensor) -> torch.Tensor:
        """
        log |det(dy/dx)| = - sum_{i=1}^d log(x_i)
        """
        x_clamped = torch.clamp(x, min=self.eps)
        return -torch.sum(torch.log(x_clamped), dim=-1)

def sample_uniform_simplex(dimension: int, size: Optional[int] = None) -> np.ndarray:
    """
    Random sampling of initial values x_0 (Dirichlet(1,...,1))
    on d-dimensional standard simplex using normalized exponential distribution.
    """
    if size is None:
        exp_samples = np.random.exponential(scale=1.0, size=dimension)
        return exp_samples / np.sum(exp_samples)
    else:
        exp_samples = np.random.exponential(scale=1.0, size=(size, dimension))
        return exp_samples / np.sum(exp_samples, axis=1, keepdims=True)

def extract_multi_horizon_pairs(
    X_traj: np.ndarray,
    dt: float = 0.01,
    min_stride: float = 1.0,
    max_stride: float = 50.0,
    num_pairs: int = 300,
    stride_sampling: str = "log_uniform",
    base_dt: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From high accuray numerical trajectory X_traj, retrieve state pairs (x_t, x_{t+tau}) with time step tau = m * base_dt.
    Support continuous float m (e.g. m = 1.42 -> tau = 0.0142), this makes log_uniform sampling smooth on [min_stride, max_stride].

    Parameters:
    -----
    X_traj : np.ndarray of shape (L, d)
        High accuray simulated trajectory, with dt as the integration step size.
    dt : float
        True integration step size of the process (e.g. 0.002 or 0.01).
    min_stride : float
        Minimum stride multiplyer m_min (relative to base_dt).
    max_stride : float
        Maximum stride multiplyer m_max (relative to base_dt).
    num_pairs : int
        Number of state pairs draw from the trajectory.
    stride_sampling : str
        'log_uniform' (recommended) or 'uniform'。
    base_dt : Optional[float]
        Define the time unit relative to stride m (=dt by default).
    """
    L, d = X_traj.shape
    ref_dt = float(base_dt) if base_dt is not None else float(dt)
    substeps_per_unit = ref_dt / float(dt)  # if ref_dt=0.01, dt=0.002，one stride matches 5 integration steps

    max_allowed_m = (L - 2) / substeps_per_unit
    eff_max_m = min(float(max_stride), max_allowed_m)
    eff_min_m = max(1e-3, min(float(min_stride), eff_max_m))

    # 1. Continuous sampling of float multiplyer m
    if stride_sampling == "log_uniform":
        log_m = np.random.uniform(np.log(eff_min_m), np.log(eff_max_m), size=num_pairs)
        m_samples = np.exp(log_m)
    else:
        m_samples = np.random.uniform(eff_min_m, eff_max_m, size=num_pairs)

    # 2. Map float myltiplyer m to trajectory index offset: float_offset
    float_offsets = m_samples * substeps_per_unit
    floor_offsets = np.floor(float_offsets).astype(np.int64)
    ceil_offsets = np.minimum(floor_offsets + 1, L - 1)
    frac = (float_offsets - floor_offsets).reshape(-1, 1)  # Linear interpolation weight in [0, 1)

    # 3. Pick a legal starting point for each random sample: start_idx
    max_start_indices = np.maximum(0, L - ceil_offsets - 1)
    start_indices = (np.random.rand(num_pairs) * (max_start_indices + 1)).astype(np.int64)

    x_t = X_traj[start_indices]

    # If frac == 0 (e.g. both m and substeps_per_unit are integers)，directly use exact index; else use interpolation on the simplex.
    x_floor = X_traj[start_indices + floor_offsets]
    x_ceil = X_traj[start_indices + ceil_offsets]
    x_next = (1.0 - frac) * x_floor + frac * x_ceil

    # True continuous time span: tau = m * ref_dt
    tau = (m_samples * ref_dt).astype(np.float32).reshape(-1, 1)

    return x_t.astype(np.float32), x_next.astype(np.float32), tau

def build_condition_tensor(
    y_t: torch.Tensor,
    theta: torch.Tensor,
    tau: Union[torch.Tensor, float]
) -> torch.Tensor:
    """
    Construct the Conditioning Vector for theflow NN: c = [y_t, theta, log(tau)]
    Dimension: (d - 1) + (1 + d) + 1 = 2d + 1
    """
    batch_size = y_t.shape[0]
    if theta.dim() == 1:
        theta_batch = theta.unsqueeze(0).expand(batch_size, -1)
    else:
        theta_batch = theta

    if isinstance(tau, (int, float)):
        log_tau_batch = torch.full(
            (batch_size, 1),
            fill_value=float(np.log(max(float(tau), 1e-8))),
            dtype=y_t.dtype,
            device=y_t.device
        )
    else:
        tau_t = tau.to(device=y_t.device, dtype=y_t.dtype)
        if tau_t.dim() == 1:
            tau_t = tau_t.unsqueeze(-1)
        log_tau_batch = torch.log(torch.clamp(tau_t, min=1e-8))

    return torch.cat([y_t, theta_batch, log_tau_batch], dim=-1)


def build_box_prior(
    dimension: int,
    theta_bounds: Tuple[float, float] = (0.5, 6.0),
    alpha_bounds: Tuple[float, float] = (0.5, 3.0),
    device: Union[str, torch.device] = "cpu"
) -> BoxUniform:
    """
    Construct the parameter prior strictly matching dataset generator as BoxUniform:
    Parameter order: [theta_drift, alpha_1, ..., alpha_d]
    """
    low = torch.tensor(
        [theta_bounds[0]] + [alpha_bounds[0]] * dimension,
        dtype=torch.float32,
        device=device
    )
    high = torch.tensor(
        [theta_bounds[1]] + [alpha_bounds[1]] * dimension,
        dtype=torch.float32,
        device=device
    )
    return BoxUniform(low=low, high=high, device=str(device))


def pack_observations(
    x_t: Union[np.ndarray, torch.Tensor],
    x_next: Union[np.ndarray, torch.Tensor],
    tau: Union[float, np.ndarray, torch.Tensor],
    device: Optional[Union[str, torch.device]] = None
) -> torch.Tensor:
    """
    Pack observed pairs (x_t, x_next, tau) as an individual 2d tensor (N_obs, 2d + 1),
    such that it is compitable with sbi's BasePotential.set_x() and process_x() port.
    """
    x_t_t = torch.as_tensor(x_t, dtype=torch.float32, device=device)
    x_next_t = torch.as_tensor(x_next, dtype=torch.float32, device=device)
    n_obs = x_t_t.shape[0]

    if isinstance(tau, (int, float)):
        tau_t = torch.full((n_obs, 1), float(tau), dtype=torch.float32, device=x_t_t.device)
    else:
        tau_t = torch.as_tensor(tau, dtype=torch.float32, device=x_t_t.device)
        if tau_t.dim() == 1:
            tau_t = tau_t.unsqueeze(-1)

    return torch.cat([x_t_t, x_next_t, tau_t], dim=-1)


def unpack_observations(packed_x_o: torch.Tensor, dimension: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Restore (x_t, x_next, tau) from packed tensor (N_obs, 2d + 1)
    """
    if packed_x_o.dim() == 3:
        # Compitable to the batch dimension (1, N_obs, 2d + 1) which sbi accepts
        packed_x_o = packed_x_o.squeeze(0)
    x_t = packed_x_o[:, :dimension]
    x_next = packed_x_o[:, dimension:2 * dimension]
    tau = packed_x_o[:, 2 * dimension:2 * dimension + 1]
    return x_t, x_next, tau


def trajectory_to_nonoverlapping_pairs(
    X_traj: np.ndarray,
    dt: float,
    stride: int = 1
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From high accuracy X_traj, retrieve **nonoverlapping** Markov observed pairs (x_{t_k}, x_{t_{k+1}}, tau) of fixed step size.
    """
    sub_traj = X_traj[::stride]
    x_t = sub_traj[:-1].astype(np.float32)
    x_next = sub_traj[1:].astype(np.float32)
    tau = np.full((len(x_t), 1), float(stride * dt), dtype=np.float32)
    return x_t, x_next, tau


def create_sbi_flow_estimator(
    dimension: int,
    model_type: str = "zuko_nsf",
    hidden_features: int = 128,
    num_transforms: int = 8,
    num_bins: int = 8,
    device: Union[str, torch.device] = "cpu"
):
    """
    Use sbi built-in method to construct the conditional density estimator for: p_phi(y_{t+tau} | [y_t, theta, log_tau]).
    By default uses zuko_nsf (Neural Spline Flow), one of the available model types.
    """
    latent_dim = dimension - 1
    cond_dim = 2 * dimension + 1

    builder = likelihood_nn(
        model=model_type,
        hidden_features=hidden_features,
        num_transforms=num_transforms,
        num_bins=num_bins,
        z_score_x="independent",
        z_score_theta="independent",
    )
    # Use dummy sample to initialize the structure and inner layers of sbi DensityEstimator
    # caution: in the constructor of sbi likelihood_nn, the order of arguments is: (condition, target)
    dummy_x = torch.randn(64, latent_dim)
    dummy_cond = torch.randn(64, cond_dim)
    flow_net = builder(dummy_cond, dummy_x).to(device)
    return flow_net


def save_surrogate_checkpoint(
    save_path: str,
    flow_net: torch.nn.Module,
    metadata: Dict[str, Any]
):
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    torch.save({
        "model_state_dict": flow_net.state_dict(),
        "metadata": metadata
    }, save_path)


def load_surrogate_checkpoint(
    checkpoint_path: str,
    device: Union[str, torch.device] = "cpu"
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model weight file not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device)
    meta = ckpt["metadata"]

    flow_net = create_sbi_flow_estimator(
        dimension=int(meta["dimension"]),
        model_type=meta.get("model_type", "zuko_nsf"),
        hidden_features=int(meta.get("hidden_features", 128)),
        num_transforms=int(meta.get("num_transforms", 8)),
        num_bins=int(meta.get("num_bins", 8)),
        device=device
    )
    flow_net.load_state_dict(ckpt["model_state_dict"])
    flow_net.eval()
    for p in flow_net.parameters():
        p.requires_grad = False

    return flow_net, meta