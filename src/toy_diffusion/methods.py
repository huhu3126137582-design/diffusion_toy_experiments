from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

import torch
from torch import nn
from torch.nn import functional as F
from tqdm.auto import trange

from .models import TimeMLP


BatchSampler = Callable[[int, torch.device], torch.Tensor]


class TrainableMethod(Protocol):
    name: str

    def sample(self, n: int, use_ema: bool = True) -> torch.Tensor: ...


SnapshotCallback = Callable[[int, TrainableMethod], None]


@dataclass(frozen=True)
class TrainConfig:
    steps: int
    batch_size: int
    lr: float
    hidden_dim: int
    time_dim: int
    depth: int
    log_every: int
    x_fourier_features: int = 0
    x_fourier_max_freq: float = 8.0
    ema_decay: float = 0.999


def make_model(config: TrainConfig, device: torch.device) -> TimeMLP:
    return TimeMLP(
        hidden_dim=config.hidden_dim,
        time_dim=config.time_dim,
        depth=config.depth,
        x_fourier_features=config.x_fourier_features,
        x_fourier_max_freq=config.x_fourier_max_freq,
    ).to(device)


def _append_metric(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


def _progress_disabled() -> bool:
    return os.environ.get("TQDM_DISABLE", "").lower() in {"1", "true", "yes"}


def _make_ema_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _update_ema_state(
    ema_state: dict[str, torch.Tensor] | None,
    model: nn.Module,
    decay: float,
) -> None:
    if ema_state is None:
        return
    current = model.state_dict()
    for name, value in current.items():
        if torch.is_floating_point(value):
            ema_state[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
        else:
            ema_state[name].copy_(value)


def _sample_time_indices(
    n: int,
    timesteps: int,
    device: torch.device,
    low_noise_fraction: float,
    low_noise_power: float,
) -> torch.Tensor:
    uniform = torch.randint(0, timesteps, (n,), device=device)
    if low_noise_fraction <= 0.0:
        return uniform
    low_noise = torch.floor(torch.rand(n, device=device).pow(low_noise_power) * timesteps).long()
    low_noise = torch.clamp(low_noise, max=timesteps - 1)
    mask = torch.rand(n, device=device) < low_noise_fraction
    return torch.where(mask, low_noise, uniform)


def _make_beta_schedule(config: dict, device: torch.device) -> torch.Tensor:
    timesteps = int(config["timesteps"])
    schedule = str(config.get("beta_schedule", "linear"))
    if schedule == "linear":
        betas = torch.linspace(
            float(config["beta_start"]),
            float(config["beta_end"]),
            timesteps,
            device=device,
        )
    elif schedule == "cosine":
        s = float(config.get("cosine_s", 0.008))
        steps = torch.arange(timesteps + 1, device=device, dtype=torch.float64)
        alpha_bar = torch.cos(((steps / timesteps) + s) / (1.0 + s) * math.pi / 2.0) ** 2
        alpha_bar = alpha_bar / alpha_bar[0]
        betas = 1.0 - alpha_bar[1:] / alpha_bar[:-1]
        betas = betas.clamp(max=float(config.get("max_beta", 0.999))).float()
    else:
        raise ValueError(f"Unknown beta_schedule {schedule!r}. Available: linear, cosine")
    if torch.any(betas <= 0.0) or torch.any(betas >= 1.0):
        raise ValueError("All betas must be in (0, 1).")
    return betas


def _make_vp_schedule(config: dict, device: torch.device) -> dict[str, torch.Tensor]:
    betas = _make_beta_schedule(config, device)
    alphas = 1.0 - betas
    alpha_bars = torch.cumprod(alphas, dim=0)
    alpha_bars_prev = torch.cat([torch.ones(1, device=device), alpha_bars[:-1]])
    posterior_variance = betas * (1.0 - alpha_bars_prev) / (1.0 - alpha_bars).clamp_min(1e-12)
    return {
        "betas": betas,
        "alphas": alphas,
        "alpha_bars": alpha_bars,
        "alpha_bars_prev": alpha_bars_prev,
        "posterior_variance": posterior_variance.clamp_min(1e-20),
    }


def _sliced_ot_pair(x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    direction = torch.randn(2, device=x0.device)
    direction = direction / direction.norm().clamp_min(1e-8)
    order0 = torch.argsort(x0 @ direction)
    order1 = torch.argsort(x1 @ direction)
    return x0[order0], x1[order1]


class DDPM:
    name = "ddpm"

    def __init__(self, config: dict, train_config: TrainConfig, device: torch.device) -> None:
        self.config = config
        self.train_config = train_config
        self.device = device
        self.model = make_model(train_config, device)
        schedule = _make_vp_schedule(config, device)
        self.timesteps = int(config["timesteps"])
        self.betas = schedule["betas"]
        self.alphas = schedule["alphas"]
        self.alpha_bars = schedule["alpha_bars"]
        self.posterior_variance = schedule["posterior_variance"]
        self.low_noise_fraction = float(config.get("low_noise_fraction", 0.0))
        self.low_noise_power = float(config.get("low_noise_power", 2.0))
        self.x0_loss_weight = float(config.get("x0_loss_weight", 0.0))
        self.ema_decay = float(config.get("ema_decay", train_config.ema_decay))
        self.ema_state = _make_ema_state(self.model) if self.ema_decay > 0.0 else None

    def train(
        self,
        sampler: BatchSampler,
        metrics_path: Path,
        dataset: str,
        snapshot_callback: SnapshotCallback | None = None,
        snapshot_every: int = 0,
    ) -> None:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.train_config.lr)
        if snapshot_callback is not None:
            snapshot_callback(0, self)
        iterator = trange(
            self.train_config.steps,
            desc=f"{dataset}/{self.name}",
            leave=False,
            disable=_progress_disabled(),
        )
        for step in iterator:
            x0 = sampler(self.train_config.batch_size, self.device)
            t_idx = _sample_time_indices(
                x0.shape[0],
                self.timesteps,
                self.device,
                self.low_noise_fraction,
                self.low_noise_power,
            )
            eps = torch.randn_like(x0)
            alpha_bar = self.alpha_bars[t_idx].view(-1, 1)
            noise_std = (1.0 - alpha_bar).sqrt()
            xt = alpha_bar.sqrt() * x0 + (1.0 - alpha_bar).sqrt() * eps
            t = (t_idx.float() + 0.5) / self.timesteps
            pred = self.model(xt, t)
            loss = F.mse_loss(pred, eps)
            if self.x0_loss_weight > 0.0:
                x0_pred = (xt - noise_std * pred) / alpha_bar.sqrt()
                loss = loss + self.x0_loss_weight * F.mse_loss(x0_pred, x0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            _update_ema_state(self.ema_state, self.model, self.ema_decay)
            step_num = step + 1
            if step % self.train_config.log_every == 0 or step == self.train_config.steps - 1:
                value = float(loss.detach().cpu())
                iterator.set_postfix(loss=f"{value:.4f}")
                _append_metric(
                    metrics_path,
                    {"dataset": dataset, "method": self.name, "step": step_num, "loss": value},
                )
            if (
                snapshot_callback is not None
                and snapshot_every > 0
                and (step_num % snapshot_every == 0 or step_num == self.train_config.steps)
            ):
                snapshot_callback(step_num, self)

    @torch.no_grad()
    def sample(self, n: int, use_ema: bool = True) -> torch.Tensor:
        restore_state = None
        if use_ema and self.ema_state is not None:
            restore_state = _make_ema_state(self.model)
            self.model.load_state_dict(self.ema_state)
        was_training = self.model.training
        x = torch.randn(n, 2, device=self.device)
        self.model.eval()
        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), (i + 0.5) / self.timesteps, device=self.device)
            eps = self.model(x, t)
            beta = self.betas[i]
            alpha = self.alphas[i]
            alpha_bar = self.alpha_bars[i]
            mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha)
            if i > 0:
                x = mean + torch.sqrt(self.posterior_variance[i]) * torch.randn_like(x)
            else:
                x = mean
        out = x.detach().cpu()
        if restore_state is not None:
            self.model.load_state_dict(restore_state)
        if was_training:
            self.model.train()
        return out

    def checkpoint_payload(self, dataset: str) -> dict:
        return {
            "dataset": dataset,
            "method": self.name,
            "config": self.config,
            "train_config": asdict(self.train_config),
            "state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema_state,
        }


class ScoreVP:
    name = "score"

    def __init__(self, config: dict, train_config: TrainConfig, device: torch.device) -> None:
        self.config = config
        self.train_config = train_config
        self.device = device
        self.model = make_model(train_config, device)
        schedule = _make_vp_schedule(config, device)
        self.timesteps = int(config["timesteps"])
        self.betas = schedule["betas"]
        self.alphas = schedule["alphas"]
        self.alpha_bars = schedule["alpha_bars"]
        self.posterior_variance = schedule["posterior_variance"]
        self.low_noise_fraction = float(config.get("low_noise_fraction", 0.0))
        self.low_noise_power = float(config.get("low_noise_power", 2.0))
        self.x0_loss_weight = float(config.get("x0_loss_weight", 0.0))
        self.sampler = str(config.get("sampler", "reverse_sde"))
        if self.sampler not in {"reverse_sde", "probability_flow_ode", "ddpm_ancestral"}:
            raise ValueError(
                "score.sampler must be one of: reverse_sde, probability_flow_ode, ddpm_ancestral"
            )
        self.ema_decay = float(config.get("ema_decay", train_config.ema_decay))
        self.ema_state = _make_ema_state(self.model) if self.ema_decay > 0.0 else None

    def train(
        self,
        sampler: BatchSampler,
        metrics_path: Path,
        dataset: str,
        snapshot_callback: SnapshotCallback | None = None,
        snapshot_every: int = 0,
    ) -> None:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.train_config.lr)
        if snapshot_callback is not None:
            snapshot_callback(0, self)
        iterator = trange(
            self.train_config.steps,
            desc=f"{dataset}/{self.name}",
            leave=False,
            disable=_progress_disabled(),
        )
        for step in iterator:
            x0 = sampler(self.train_config.batch_size, self.device)
            t_idx = _sample_time_indices(
                x0.shape[0],
                self.timesteps,
                self.device,
                self.low_noise_fraction,
                self.low_noise_power,
            )
            eps = torch.randn_like(x0)
            alpha_bar = self.alpha_bars[t_idx].view(-1, 1)
            noise_std = torch.sqrt(1.0 - alpha_bar)
            xt = alpha_bar.sqrt() * x0 + noise_std * eps
            target_score = -eps / noise_std
            t = (t_idx.float() + 0.5) / self.timesteps
            pred_score = self.model(xt, t)
            loss = (((pred_score - target_score) ** 2).sum(dim=1) * noise_std.view(-1) ** 2).mean()
            if self.x0_loss_weight > 0.0:
                eps_pred = -noise_std * pred_score
                x0_pred = (xt - noise_std * eps_pred) / alpha_bar.sqrt()
                loss = loss + self.x0_loss_weight * F.mse_loss(x0_pred, x0)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            _update_ema_state(self.ema_state, self.model, self.ema_decay)
            step_num = step + 1
            if step % self.train_config.log_every == 0 or step == self.train_config.steps - 1:
                value = float(loss.detach().cpu())
                iterator.set_postfix(loss=f"{value:.4f}")
                _append_metric(
                    metrics_path,
                    {"dataset": dataset, "method": self.name, "step": step_num, "loss": value},
                )
            if (
                snapshot_callback is not None
                and snapshot_every > 0
                and (step_num % snapshot_every == 0 or step_num == self.train_config.steps)
            ):
                snapshot_callback(step_num, self)

    @torch.no_grad()
    def sample(self, n: int, use_ema: bool = True) -> torch.Tensor:
        restore_state = None
        if use_ema and self.ema_state is not None:
            restore_state = _make_ema_state(self.model)
            self.model.load_state_dict(self.ema_state)
        was_training = self.model.training
        self.model.eval()
        x = torch.randn(n, 2, device=self.device)
        for i in reversed(range(self.timesteps)):
            t = torch.full((n,), (i + 0.5) / self.timesteps, device=self.device)
            score = self.model(x, t)
            beta = self.betas[i]
            if self.sampler == "ddpm_ancestral":
                alpha = self.alphas[i]
                alpha_bar = self.alpha_bars[i]
                eps = -torch.sqrt(1.0 - alpha_bar) * score
                mean = (x - beta / torch.sqrt(1.0 - alpha_bar) * eps) / torch.sqrt(alpha)
                if i > 0:
                    x = mean + torch.sqrt(self.posterior_variance[i]) * torch.randn_like(x)
                else:
                    x = mean
            elif self.sampler == "probability_flow_ode":
                x = x + 0.5 * beta * (x + score)
            else:
                drift = 0.5 * beta * x + beta * score
                if i > 0:
                    x = x + drift + torch.sqrt(beta) * torch.randn_like(x)
                else:
                    x = x + drift
        out = x.detach().cpu()
        if restore_state is not None:
            self.model.load_state_dict(restore_state)
        if was_training:
            self.model.train()
        return out

    def checkpoint_payload(self, dataset: str) -> dict:
        return {
            "dataset": dataset,
            "method": self.name,
            "config": self.config,
            "train_config": asdict(self.train_config),
            "state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema_state,
        }


class FlowMatching:
    name = "flow"

    def __init__(self, config: dict, train_config: TrainConfig, device: torch.device) -> None:
        self.config = config
        self.train_config = train_config
        self.device = device
        self.model = make_model(train_config, device)
        self.ot_coupling = str(config.get("ot_coupling", "none"))
        self.ema_decay = float(config.get("ema_decay", train_config.ema_decay))
        self.ema_state = _make_ema_state(self.model) if self.ema_decay > 0.0 else None

    def train(
        self,
        sampler: BatchSampler,
        metrics_path: Path,
        dataset: str,
        snapshot_callback: SnapshotCallback | None = None,
        snapshot_every: int = 0,
    ) -> None:
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.train_config.lr)
        if snapshot_callback is not None:
            snapshot_callback(0, self)
        iterator = trange(
            self.train_config.steps,
            desc=f"{dataset}/{self.name}",
            leave=False,
            disable=_progress_disabled(),
        )
        for step in iterator:
            x1 = sampler(self.train_config.batch_size, self.device)
            x0 = torch.randn_like(x1)
            if self.ot_coupling == "sliced":
                x0, x1 = _sliced_ot_pair(x0, x1)
            t = torch.rand(x1.shape[0], device=self.device)
            xt = (1.0 - t.view(-1, 1)) * x0 + t.view(-1, 1) * x1
            target_v = x1 - x0
            pred_v = self.model(xt, t)
            loss = F.mse_loss(pred_v, target_v)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()
            _update_ema_state(self.ema_state, self.model, self.ema_decay)
            step_num = step + 1
            if step % self.train_config.log_every == 0 or step == self.train_config.steps - 1:
                value = float(loss.detach().cpu())
                iterator.set_postfix(loss=f"{value:.4f}")
                _append_metric(
                    metrics_path,
                    {"dataset": dataset, "method": self.name, "step": step_num, "loss": value},
                )
            if (
                snapshot_callback is not None
                and snapshot_every > 0
                and (step_num % snapshot_every == 0 or step_num == self.train_config.steps)
            ):
                snapshot_callback(step_num, self)

    @torch.no_grad()
    def sample(self, n: int, use_ema: bool = True) -> torch.Tensor:
        restore_state = None
        if use_ema and self.ema_state is not None:
            restore_state = _make_ema_state(self.model)
            self.model.load_state_dict(self.ema_state)
        was_training = self.model.training
        self.model.eval()
        steps = int(self.config["ode_steps"])
        x = torch.randn(n, 2, device=self.device)
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((n,), (i + 0.5) / steps, device=self.device)
            x = x + dt * self.model(x, t)
        out = x.detach().cpu()
        if restore_state is not None:
            self.model.load_state_dict(restore_state)
        if was_training:
            self.model.train()
        return out

    def checkpoint_payload(self, dataset: str) -> dict:
        return {
            "dataset": dataset,
            "method": self.name,
            "config": self.config,
            "train_config": asdict(self.train_config),
            "state_dict": self.model.state_dict(),
            "ema_state_dict": self.ema_state,
        }


METHODS = {
    "ddpm": DDPM,
    "score": ScoreVP,
    "flow": FlowMatching,
}


def build_method(name: str, method_config: dict, train_config: TrainConfig, device: torch.device):
    try:
        cls = METHODS[name]
    except KeyError as exc:
        names = ", ".join(sorted(METHODS))
        raise ValueError(f"Unknown method {name!r}. Available: {names}") from exc
    return cls(method_config, train_config, device)
