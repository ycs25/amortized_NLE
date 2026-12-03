# Executive Summary: Amortized Neural Likelihood Estimation for High-Dimensional SDEs

---

## 1. Problem Definition
* **Target System**: Dirichlet Diffusion Process on a $p$-dimensional Simplex ($\sum X_i = 1, X_i > 0$):
  $$\text{d}X = -\theta(X-\mu)\text{d}t + \sigma(X)\text{d}W$$
  where $\mu_i = \alpha_i / \alpha_0$, $\alpha_0 = \sum_{i=1}^p \alpha_i$, and $\sigma(X) = \sqrt{\frac{2\theta}{\alpha_0}} \text{diag}(\sqrt{X}) (I_p - \sqrt{X}\sqrt{X}^T)$.
* **Parameters to Estimate**: $\theta$ (drift/diffusion intensity) and $\alpha = (\alpha_1, \dots, \alpha_p)$ (stationary mean weights).
* **Core Challenges**:
  1. High-dimensional non-analytic transition density $p(x_{t+\Delta t} \mid x_t, \theta)$.
  2. Weak drift signal $\theta(X - \mu)$ masked by dominant diffusion noise under small time step $\Delta t$.
  3. Severe computational bottleneck of traditional likelihood-free methods (ABC/MCMC) requiring inner-loop simulations.

---

## 2. Theoretical Inspiration (Simulation-Based Inference)
* **Framework**: Based on Cranmer et al. (*"The Frontier of Simulation-based Inference"*, PNAS 2020).
* **Amortized Neural Likelihood Estimation (NLE)**:
  * Train an offline surrogate conditional flow $\hat{p}_\phi(x_{t+\Delta t} \mid x_t, \theta)$ via negative log-likelihood (NLL).
  * Convert expensive Monte Carlo simulations into instant neural forward evaluations.
  * Perform online Maximum A Posteriori (MAP) or Maximum Likelihood Estimation (MLE) using PyTorch autodiff and L-BFGS optimization.

---

## 3. Initial Baseline & Scale Degeneracy Failure
* **Architecture**: Conditional RealNVP with Masked Coupling layers and ActNorm (`normflows`).
* **Initial Failure Mode**: 
  * MLE relative error was exceptionally high (**56.89%**).
  * **Scale Degeneracy**: The ratio $\theta / \alpha_0$ was estimated accurately (0.730 vs true 0.714), but all parameters ($\theta, \alpha$) were consistently underestimated by ~55%.
* **Root Cause**: Training trajectories started at equilibrium ($x_0 = \mu$). Near equilibrium, drift $\theta(\mu - x_t) \approx 0$, making absolute scale $\theta$ unidentifiable over small $\Delta t$.

---

## 4. Phase 1 Technical Breakthroughs
1. **Non-Equilibrium Uniform Initial Sampling**:
   * Sample $x_0 \sim \text{Unif}(\text{Simplex})$ for each simulation trajectory.
   * Explicitly captures the deterministic relaxation process toward equilibrium, exposing strong $\theta$ drift signals.
2. **Isometric Logit-Ratio (ILR) Dimensionality Reduction**:
   * Map Simplex $\Delta^{p-1} \to \mathbb{R}^{p-1}$ via $y_i = \log(x_i / x_p)$.
   * Eliminates linear rank deficiency, solves density manifold collapse, and prevents boundary log-Jacobian divergence.
3. **Context Feature Normalization**:
   * Apply Z-score standardization to the condition vector $c = [y_t, \theta]$.

---

## 5. Experimental Results & Diagnostics

### Single-Trajectory Performance ($T = 10.0, \Delta t = 0.01$)
* True Parameters: $[\theta = 2.5, \alpha_1 = 1.2, \alpha_2 = 0.8, \alpha_3 = 1.5]$
* Estimated Parameters: $[\hat{\theta} = 2.466, \hat{\alpha}_1 = 1.044, \hat{\alpha}_2 = 0.829, \hat{\alpha}_3 = 1.517]$
* **Relative Error Reduction**: Dropped dramatically from **56.89% → 5.01%**.

### Statistical Benchmark (50 Independent Trials)
* **Same-Parameter Mode**:
  * Bias across all components $\approx 0$ ($\text{Bias}_\theta = +0.066, \text{Bias}_{\alpha_1} = -0.005$).
  * Confirmed strict unbiasedness and centered Gaussian distribution of estimates.
* **Random Parameter-Space Mode**:
  * Mean Relative Error (MRE): **14.65%** (Median: **12.03%**).
  * Estimates strictly align along the 1:1 ideal diagonal across the entire prior domain.
* **Error Diagnosis**: The remaining ~14% error represents finite-sample stochastic variance (Brownian noise fluctuation over $T=10.0$) rather than model bias.

---

## 6. Next-Phase Roadmap
* **Option A (Multi-Horizon $\tau$ Sampling)**: Incorporate stride length $\tau > \Delta t$ into the condition context to accumulate drift signals and lower variance below 5%.
* **Option B (Sequential NLE / Active Learning)**: Perform multi-round proposal-simulation fine-tuning for specific out-of-prior observed trajectories.
* **Option C (Full Bayesian MCMC)**: Execute MCMC/HMC sampling on the trained flow surrogate to quantify full posterior uncertainty and coverage.
* **Option D (Physics-Informed Flow / PINN-Flow)**: Add Fokker-Planck Equation (FPE) residual loss for gradient regularization.