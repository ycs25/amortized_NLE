# Inference Diagnostics: Prior Constraints, Jacobian Effects, and Out-of-Prior Extrapolation

This document analyzes key statistical and numerical behaviors in the current Simulation-Based Inference (SBI) pipeline (`inference.py`, `train_surrogate.py`, and `benchmark_sbi_cloud.py`). Specifically, it examines the role of the Jacobian determinant in MAP optimization, the boundary lock-in imposed by the `BoxUniform` prior, the resulting shrinkage biases in multiscale benchmarks, diagnostic metrics computable from existing `.npz` archives, and architectural modifications required for out-of-prior extrapolation on real-world data.

---

## 1. Impact of `log_jac` on MAP Point Estimation

In `BayesianSDEInferencer.point_estimate()`, unconstrained L-BFGS optimization is performed by mapping bounded parameters $\theta \in \mathcal{B}$ to an unconstrained space $u \in \mathbb{R}^{1+d}$ via PyTorch's `transform_to_box = biject_to(self.prior.support)` (a scaled sigmoid bijection). Inside the L-BFGS closure, the objective is currently defined as:

$$\mathcal{L}(u) = -\left( \log p(\theta(u) \mid X_{\text{obs}}) + \log \left|\det \frac{\partial \theta}{\partial u}\right| \right)$$

### Mathematical Consequence
Under a smooth bijection $\theta = T(u)$, the maximizer of a scalar function is invariant:

$$\arg\max_{\theta} \log p_{\Theta}(\theta \mid X_{\text{obs}}) = T\!\left(\arg\max_{u} \log p_{\Theta}(T(u) \mid X_{\text{obs}})\right)$$

However, **the mode of a probability density is not invariant under nonlinear reparameterization**. By adding `log_jac` ($\log |\det J_T(u)|$), the optimizer actually maximizes the posterior density in the **unconstrained $u$-space**, $p_U(u \mid X_{\text{obs}})$, rather than the physical parameter space $p_{\Theta}(\theta \mid X_{\text{obs}})$.

### Practical Effect: Boundary Repulsion
For a finite box $[a, b]$, the derivative of the sigmoid-based bijection vanishes at the boundaries ($\theta \to a^+$ or $\theta \to b^-$), causing:

$$\log \left|\det \frac{\partial \theta}{\partial u}\right| \to -\infty$$

This term acts as an implicit **boundary-repelling barrier** that pulls the MAP estimate inward toward the center of the prior box.
* **When the likelihood is sharp** (e.g., within the optimal dimensionless window $\tilde{\tau} = \theta \cdot \tau \in [0.5, 1.0]$), the likelihood dominates and the shift is negligible.
* **When the likelihood is flat** (extreme $\tau$) or **when the true parameter is close to a boundary** (e.g., $\theta_{\text{true}} = 1.0$ near the lower bound $0.5$), `log_jac` introduces a noticeable inward bias in MAP estimates compared to the true $\theta$-space mode.

**Fix:** For strict $\theta$-space MAP or MLE point estimation, remove `log_jac` from `closure()` and minimize `loss = -log_target`. For reporting primary benchmark results, prefer MCMC posterior summaries (posterior mean/median), which are unaffected by this closure.

---

## 2. Support Lock-in of `BoxUniform` on Full Bayesian Inference and SNLE

While bounding parameters inside the training box prevents out-of-distribution (OOD) neural network explosions during synthetic validation, the current hard-bounded `BoxUniform` prior strictly traps **all three** inference modes inside the box:

1. **Point Estimation (MAP / MLE):** Even when `mode="MLE"` (`use_prior=False`), `biject_to(self.prior.support)` hard-constrains the search domain to the box. If $\theta_{\text{true}} \notin \mathcal{B}$, the estimation error is strictly lower-bounded by the distance from $\theta_{\text{true}}$ to the nearest box face.
2. **Full Bayesian Inference (MCMC):** By Bayes' theorem, $p(\theta \mid X_{\text{obs}}) \propto \hat{p}_{\phi}(X_{\text{obs}} \mid \theta) \, p(\theta)$. Because `BoxUniform` assigns strictly zero probability (`log_prior = -inf`) outside $\mathcal{B}$ (Cromwell's Rule), no amount of likelihood evidence can move MCMC chains past the boundary. Posterior samples pile up against the wall, causing severe bias and invalid HPD credible intervals.
3. **Sequential Neural Likelihood Estimation (SNLE):** In `SurrogateTrainer.run_snle_active_learning()`, each round's simulation proposals combine `post_thetas` (sampled from `inferencer`) and `prior_thetas` (sampled from `prior`). Because both use the exact same `BoxUniform`, **100% of new SNLE simulations remain trapped inside the original box**. Consequently, the current SNLE loop can only *refine* accuracy inside the initial box—it cannot *extrapolate* to real-world parameters lying outside it.

---

## 3. Benchmark Biases and Posterior Degeneration at Extreme $\tau$

In synthetic benchmarks where $\theta_{\text{true}} \in \mathcal{B}$, the `BoxUniform(0.5, 6.0)` prior (mean $\mu_{\text{prior}} = 3.25$, standard deviation $\sigma_{\text{prior}} = \frac{5.5}{\sqrt{12}} \approx 1.588$) is well-specified and preserves the validity of the dimensionless scaling law ($\tilde{\tau} = \theta \cdot \tau$). However, it introduces predictable finite-box artifacts in weak-identifiability regimes:

### Posterior Degeneration to the Prior
The drift rate $\theta$ loses identifiability in two opposite limits:
* **Noise-dominated regime ($\tilde{\tau} \ll 1$):** Brownian diffusion $\mathcal{O}(\sqrt{\tau})$ overwhelms the deterministic drift $\mathcal{O}(\tau)$.
* **Stationary-saturation regime ($\tilde{\tau} \gg 1$):** The transition density converges to the stationary $\text{Dirichlet}(\alpha)$ distribution, which is independent of $\theta$.

In both limits, the likelihood flattens along $\theta$, and the posterior degenerates back to the prior: $p(\theta \mid X_{\text{obs}}) \to \text{Uniform}(0.5, 6.0)$.

### Three Side Effects to Account for in Analysis
1. **Asymmetric Prior Shrinkage across $\theta$ Strata:** As the posterior reverts toward $\mu_{\text{prior}} = 3.25$:
   * **Mid-$\theta$ trajectories** (e.g., $\bar{\theta} \approx 3.55$) sit close to the prior mean and receive an artificially low RMSE in weak-identifiability regimes.
   * **Low-$\theta$ trajectories** (e.g., `same_param` with $\theta = 1.0$, or low-drift strata $\bar{\theta} = 1.89$) are pulled upward, exhibiting systematic **positive bias**.
   * **High-$\theta$ trajectories** (e.g., $\bar{\theta} = 4.79$) are pulled downward, exhibiting systematic **negative bias**.
2. **Capped U-Curve Extremes:** Because $\sigma_{\text{prior}}$ is bounded at $1.588$, the posterior standard deviation and RMSE cannot diverge to infinity at extreme $\tau$. Under an unbounded prior, the upward rebound of the U-shaped error curve would be steeper.
3. **Slightly Inflated Empirical Coverage in `random_param`:** `benchmark_sbi_cloud.py` draws test parameters from the inner 80% of the box (10% margin on each side) rather than the full prior. When the posterior degenerates to the full prior at extreme $\tau$, a 90% HPD interval covers almost the entire inner 80% region, which can make empirical coverage appear artificially high ($\ge 90\%$) despite poor point-estimation accuracy.

---

## 4. Quantifying These Effects Using Existing `.npz` Benchmark Data

No additional cloud runs are required. The `segment_*.npz` files saved by `benchmark_sbi_cloud.py` already contain `true_params`, `post_means`, `post_stds`, `bias_mean`, `avg_post_std`, and raw `post_samples`. You can diagnose and quantify prior shrinkage using three metrics:

### 1. Posterior Contraction Ratio
Measures how much uncertainty the data removes relative to the prior:

$$C(\tau) = 1 - \frac{\mathbb{E}[\sigma_{\text{post}}^2(\theta \mid X_{\text{obs}})]}{\sigma_{\text{prior}}^2}, \quad \sigma_{\text{prior}}^2 = \frac{(b - a)^2}{12}$$

* $C(\tau) \to 1$: Strong likelihood identifiability (data-dominated).
* $C(\tau) \to 0$: Posterior has degenerated to the prior (unidentifiable regime).

### 2. Stratified Bias Profile
Compute $\text{Bias}(\theta) = \mathbb{E}[\hat{\theta}_{\text{mean}} - \theta_{\text{true}}]$ separately for low-, mid-, and high-$\theta$ strata across $\tau$. Near-zero bias inside $\tilde{\tau} \in [0.5, 1.0]$ transitioning to opposite-sign biases at extreme $\tau$ directly confirms prior shrinkage.

### 3. Boundary-Wall Pile-Up Rate
Check the fraction of MCMC samples falling within 5% of the box boundaries $[a, b]$ to detect truncation artifacts.

```python
import numpy as np

def diagnose_prior_effects(npz_path: str, theta_bounds=(0.5, 6.0)):
    data = np.load(npz_path)
    true_theta = data["true_params"][:, 0]
    post_mean_theta = data["post_means"][:, 0]
    post_std_theta = data["post_stds"][:, 0]
    samples_theta = data["post_samples"][:, :, 0]  # (num_trials, num_samples)

    a, b = theta_bounds
    prior_var = ((b - a) ** 2) / 12.0
    margin = 0.05 * (b - a)

    # 1. Posterior Contraction
    contraction = 1.0 - np.mean(post_std_theta ** 2) / prior_var

    # 2. Signed Bias
    bias = np.mean(post_mean_theta - true_theta)

    # 3. Boundary Pile-up Fraction
    near_low = np.mean(samples_theta < (a + margin))
    near_high = np.mean(samples_theta > (b - margin))

    return {
        "posterior_contraction": float(contraction),
        "theta_bias": float(bias),
        "near_lower_bound_frac": float(near_low),
        "near_upper_bound_frac": float(near_high),
    }
```

---

## 5. Modifying MCMC and SNLE for Out-of-Prior Extrapolation

To enable reliable inference when real-world parameters may lie outside the Round 0 training box, **decouple the Round 0 training proposal from the inference prior**.

### Step 1: Replace `BoxUniform` with a Soft-Bounded Positive Prior in Inference
Because $\theta > 0$ and $\alpha_i > 0$ are strictly positive physical parameters, use a distribution supported on $(0, +\infty)$—such as an independent `LogNormal` or `Gamma` prior—during MCMC and SNLE:

```python
from torch.distributions import Independent, LogNormal

def build_positive_inference_prior(dimension: int, device="cpu"):
    # Example: broad LogNormal covering [0.1, 50+] smoothly without hard walls
    loc = torch.tensor([1.0] + [0.3] * dimension, dtype=torch.float32, device=device)
    scale = torch.tensor([1.2] + [0.8] * dimension, dtype=torch.float32, device=device)
    return Independent(LogNormal(loc, scale), 1)
```

* In `BayesianSDEInferencer`, accept an optional `inference_prior` argument so `DirichletSDEPotential` and `MCMCPosterior` evaluate `inference_prior.log_prob(theta)` instead of the Round 0 `BoxUniform`.
* Use boundary pile-up in an initial `BoxUniform` run as a diagnostic trigger to switch to the unbounded positive prior.

### Step 2: Enable Outward Exploration in SNLE (`run_snle_active_learning`)
When `flow_net` evaluates parameters outside its Round 0 training box, its likelihood surface is an OOD extrapolation and can be noisy or overconfident. To step outward safely:

1. **Use the Unbounded Prior in Proposals:** Pass `inference_prior` into `inferencer` inside `run_snle_active_learning()` so `post_thetas` can naturally extend into the tails beyond the initial box.
2. **Add a Wide Defensive Component:** Draw `prior_thetas` (e.g., 15%–20% of each round's budget) from the wide `inference_prior` (or a tempered/inflated covariance around the current posterior) rather than the narrow Round 0 box.
3. **Gradual Step-Out (Safety Clamping / Tempering):** In early SNLE rounds, optionally temper the likelihood ($\beta \log \hat{p}_{\phi}(X_{\text{obs}} \mid \theta)$ with $\beta \in (0, 1]$) or cap the maximum step outside the current training hull (e.g., expanding bounds by $1.5\times$ per round). This prevents wild OOD proposals from crashing the SDE simulator while allowing the active learning loop to smoothly track and enclose out-of-prior real-world parameters.
4. **Update Standardization:** If the parameter range expands substantially across SNLE rounds, avoid freezing narrow Round 0 z-score statistics indefinitely; either train on $\log \theta$ in the conditioning vector `build_condition_tensor()` (which naturally compresses multi-order-of-magnitude shifts) or re-initialize standardization when starting a dedicated real-data SNLE run.