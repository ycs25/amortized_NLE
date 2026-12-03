import numpy as np
from scipy.interpolate import interp1d
from typing import Optional

class DirichletDiffusionSimulator:
    """
    Simulates a diffusion process with a Dirichlet invariant distribution on a simplex.
    Based on the Euler-Maruyama algorithm with boundary reflection and normalization.
    """
    def __init__(self, dimension: int = 3, theta: float = 1.0, alpha: Optional[np.ndarray] = None):
        if alpha is None:
            self.alpha = np.ones(dimension, dtype=np.float64)
            self.dimension = dimension
        else:
            self.alpha = np.array(alpha, dtype=np.float64)
            self.dimension = len(self.alpha)
        
        self.theta = float(theta)
        self.alpha_zero = np.sum(self.alpha)
        self.mu = self.alpha / self.alpha_zero

    def generate_brownian_motion(self, trange: tuple = (0.0, 1.0), dt: float = 1e-2, start: float = 0.0) -> np.ndarray:
        """
        Generates standard multi-dimensional Brownian Motion increments.
        Returns: matrix dW of shape (n_steps, dimension), where n_steps is the
        number of time-step increments over the requested time window.
        """
        if dt <= 0:
            raise ValueError("dt must be positive.")

        n_steps = int(np.round((trange[1] - trange[0]) / dt))
        if n_steps <= 0:
            return np.empty((0, self.dimension), dtype=np.float64)

        dW = np.random.normal(loc=0.0, scale=np.sqrt(dt), size=(n_steps, self.dimension))
        return dW

    def simulate(
        self, 
        trange: tuple = (0.0, 1.0), 
        dt: float = 1e-2, 
        start: Optional[np.ndarray] = None, 
        implicit: float = 0.0,
        return_triplets: bool = False
    ):
        """
        Simulates the Dirichlet SDE process.
        
        Parameters:
        -----------
        trange : tuple
            (t_start, t_end) range for simulation.
        dt : float
            Simulation time step.
        start : np.ndarray, optional
            Initial state on the simplex. Defaults to stationary mean mu.
        implicit : float
            0.0 for explicit Euler-Maruyama, 1.0 for fully implicit, or values in between.
        return_triplets : bool
            If True, directly returns (x_next, x_curr, theta) arrays suitable for SBI training.

        Returns:
        --------
        X : np.ndarray of shape (n_steps, dimension)
        t : np.ndarray of shape (n_steps,)
        (optional) (x_next, x_curr, theta_vec) if return_triplets is True
        """
        n_steps = int(np.round((trange[1] - trange[0]) / dt)) + 1
        
        if start is None:
            x_curr = self.mu.copy()
        else:
            x_curr = np.array(start, dtype=np.float64)
            x_curr = x_curr / np.sum(x_curr)

        # Generate Brownian Motion increments dW
        dW = self.generate_brownian_motion(trange=trange, dt=dt)
        
        X = np.zeros((n_steps, self.dimension), dtype=np.float64)
        X[0, :] = x_curr
        
        # Pre-compute constants
        diff_constant = np.sqrt(2.0 * self.theta / self.alpha_zero)
        mu_theta_dt = self.mu * self.theta * dt
        one_minus_theta_dt = 1.0 - self.theta * (1.0 - implicit) * dt
        one_over_implicit_dt = 1.0 / (1.0 + self.theta * implicit * dt)
        
        # Euler-Maruyama Loop
        for i in range(1, n_steps):
            dw_i = dW[i - 1, :]
            
            # Boundary safeguard: xx = sqrt(max(x, 0))
            xx = np.sqrt(np.maximum(x_curr, 0.0))
            
            # S = diff_constant * xx * (dW - xx * (xx^T @ dW))
            # Matrix-free formulation matching R code
            dot_product = np.dot(xx, dw_i)
            S = diff_constant * xx * (dw_i - xx * dot_product)
            
            # Update state with implicit/explicit weighting
            x_next = x_curr * one_minus_theta_dt + mu_theta_dt + S
            x_next = x_next * one_over_implicit_dt
            
            # Boundary Reflection Step
            x_next = np.abs(x_next)
            
            # Rescaling to project back onto the Simplex sum(x) = 1
            x_sum = np.sum(x_next)
            if x_sum > 0:
                x_next = x_next / x_sum
            else:
                x_next = self.mu.copy()  # Fallback protection
                
            X[i, :] = x_next
            x_curr = x_next

        t = np.linspace(trange[0], trange[1], n_steps)

        if return_triplets:
            x_t = X[:-1, :]        # x_t
            x_t_next = X[1:, :]    # x_{t+\Delta t}

            full_theta = np.concatenate(([self.theta], self.alpha))
            theta_vec = np.tile(full_theta, (n_steps - 1, 1))
            return x_t_next, x_t, theta_vec, t
            
        return X, t, None, None

# Linear Interpolation (matapproxfun / diridiff in R counterpart)
def create_trajectory_interpolator(t_grid: np.ndarray, X_grid: np.ndarray):
    """
    Creates a continuous vector-valued interpolation function X(t) over the simulation grid.
    """
    return interp1d(t_grid, X_grid, axis=0, kind='linear', fill_value="extrapolate")

if __name__ == "__main__":
    # theta = 2.0, alpha = [1.0, 2.0, 1.0]
    sim = DirichletDiffusionSimulator(theta=2.0, alpha=np.array([1.0, 2.0, 1.0], dtype=np.float64))

    # Run simulation and retrieve triplets for SBI training
    x_next, x_t, theta_vec, t_grid = sim.simulate(
        trange=(0.0, 10.0), 
        dt=0.01, 
        implicit=0.0, 
        return_triplets=True
    )

    print(f"x_t shape: {x_t.shape}")            # (1000, 3)
    print(f"x_{{t+dt}} shape: {x_next.shape}")  # (1000, 3)
    print(f"theta shape: {theta_vec.shape}")    # (1000, 4)
    print(f"Sample theta row: {theta_vec[0]}")  # [2. 1. 2. 1.]

    # Validate that the sum of each row in x_next is approximately 1 (Simplex condition)
    print("Check Simplex condition sum(X) == 1:", np.allclose(np.sum(x_next, axis=1), 1.0))