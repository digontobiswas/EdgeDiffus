"""The teacher's noise schedule: continuous-time VP-SDE with linear beta(t).

beta(t) = beta_min + t (beta_max - beta_min), t in [0, 1]
log alpha_t = -t^2 (beta_max - beta_min) / 4 - t beta_min / 2
sigma_t = sqrt(1 - alpha_t^2), lambda_t = log(alpha_t / sigma_t)  (half log-SNR)
"""
from __future__ import annotations

import torch


class VPLinearSchedule:
    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0):
        self.beta_min = beta_min
        self.beta_max = beta_max

    def log_alpha(self, t: torch.Tensor) -> torch.Tensor:
        return -0.25 * t ** 2 * (self.beta_max - self.beta_min) - 0.5 * t * self.beta_min

    def alpha(self, t: torch.Tensor) -> torch.Tensor:
        return torch.exp(self.log_alpha(t))

    def sigma(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(1.0 - torch.exp(2.0 * self.log_alpha(t)))

    def lam(self, t: torch.Tensor) -> torch.Tensor:
        la = self.log_alpha(t)
        return la - 0.5 * torch.log(1.0 - torch.exp(2.0 * la))

    def inverse_lambda(self, lam: torch.Tensor) -> torch.Tensor:
        """t such that lambda_t = lam (closed form for the linear schedule)."""
        d = self.beta_max - self.beta_min
        tmp = 2.0 * d * torch.logaddexp(-2.0 * lam, torch.zeros_like(lam))
        return tmp / (torch.sqrt(self.beta_min ** 2 + tmp) + self.beta_min) / d

    def logsnr_timesteps(self, steps: int, t_start: float = 1.0, t_end: float = 1e-3,
                         device=None) -> torch.Tensor:
        """steps+1 times, uniform in lambda, from t_start down to t_end."""
        l0 = self.lam(torch.tensor(t_start, dtype=torch.float64)).item()
        l1 = self.lam(torch.tensor(t_end, dtype=torch.float64)).item()
        lams = torch.linspace(l0, l1, steps + 1, dtype=torch.float64)
        return self.inverse_lambda(lams).to(dtype=torch.float32, device=device)
