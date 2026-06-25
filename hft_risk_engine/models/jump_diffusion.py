"""Merton Jump-Diffusion Model - captures fat tails and sudden moves."""

import numpy as np


class MertonJumpDiffusion:
    """
    Merton Jump-Diffusion Model.

    dS/S = (μ - λk)dt + σdW + J dN

    Where:
    - J ~ N(jump_mu, jump_sigma²) is the jump size
    - N is a Poisson process with intensity λ
    - k = E[e^J - 1] is the compensator

    Critical for HFT: captures flash crashes and sudden regime shifts.
    """

    def __init__(
        self,
        mu: float = 0.05,
        sigma: float = 0.15,
        jump_intensity: float = 5.0,  # ~5 jumps per year
        jump_mu: float = -0.02,  # Average jump is negative (crashes)
        jump_sigma: float = 0.03,
    ):
        self.mu = mu
        self.sigma = sigma
        self.jump_intensity = jump_intensity
        self.jump_mu = jump_mu
        self.jump_sigma = jump_sigma

    def simulate_terminal(
        self,
        s0: float,
        dt: float,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Vectorized terminal value simulation with jumps.

        For HFT timescales, aggregates jump effects over the horizon.
        """
        total_time = dt * n_steps
        compensator = self.jump_intensity * (
            np.exp(self.jump_mu + 0.5 * self.jump_sigma**2) - 1.0
        )

        # Diffusion
        drift = (self.mu - 0.5 * self.sigma**2 - compensator) * total_time
        diffusion = self.sigma * np.sqrt(total_time) * rng.standard_normal(n_paths)

        # Jumps: number of jumps in period
        n_jumps = rng.poisson(self.jump_intensity * total_time, n_paths)
        max_jumps = n_jumps.max() if n_jumps.max() > 0 else 1

        # Vectorized jump sizes
        jump_sizes = rng.normal(self.jump_mu, self.jump_sigma, (n_paths, max_jumps))

        # Mask jumps that didn't occur
        mask = np.arange(max_jumps) < n_jumps[:, np.newaxis]
        total_jump = np.sum(jump_sizes * mask, axis=1)

        return s0 * np.exp(drift + diffusion + total_jump)

    def simulate_paths(
        self,
        s0: float,
        dt: float,
        n_steps: int,
        n_paths: int,
        rng: np.random.Generator,
        use_numba: bool = True,
    ) -> np.ndarray:
        """
        Full path simulation with jump-diffusion dynamics.

        Vectorized over all paths and steps. The number of jumps in a step is
        Poisson(λ·dt); the summed jump size of ``k`` jumps is distributed as
        N(k·jump_mu, k·jump_sigma²), which is sampled directly so steps with
        multiple jumps are handled correctly.
        """
        normals = rng.standard_normal((n_paths, n_steps))
        poisson_counts = rng.poisson(
            self.jump_intensity * dt, (n_paths, n_steps)
        ).astype(np.float64)
        jump_normals = rng.standard_normal((n_paths, n_steps))

        compensator = self.jump_intensity * (
            np.exp(self.jump_mu + 0.5 * self.jump_sigma**2) - 1.0
        )
        drift = (self.mu - 0.5 * self.sigma**2 - compensator) * dt
        vol = self.sigma * np.sqrt(dt)

        log_returns = drift + vol * normals
        # Aggregate jump contribution: sum of `poisson_counts` N(jump_mu, jump_sigma)
        log_returns += (
            poisson_counts * self.jump_mu
            + np.sqrt(poisson_counts) * self.jump_sigma * jump_normals
        )

        log_paths = np.concatenate(
            [np.zeros((n_paths, 1)), np.cumsum(log_returns, axis=1)], axis=1
        )
        return s0 * np.exp(log_paths)
