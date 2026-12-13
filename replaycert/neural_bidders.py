"""PyTorch Neural Auto-Bidders (Colab L4/A100/H100 GPU-ready) sharing the BaseTickBidder API:
  1. BCMLPBidder: Behavior-Cloning MLP on logged tick observations.
  2. IQLBidder: Implicit Q-Learning (Kostrikov et al., ICLR 2022) with expectile V-net,
     twin Q-nets, and advantage-weighted policy extraction.
  3. DecisionTransformerBidder: Causal Transformer conditioned on Return-to-Go (RTG),
     remaining budget ratio, and intraday tick history (Chen et al., NeurIPS 2021).
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from replaycert.theory_envs import BaseTickBidder

OBS_DIM = 8


def obs_dict_to_vec(obs: Dict[str, float], target_cpa: float = 12.0, value_norm_cap: float = 60.0) -> np.ndarray:
    vcap = float(obs.get("value_norm_cap", value_norm_cap))
    return np.array([
        obs["time_left"],
        obs["budget_left"],
        obs["cum_spend"] / max(obs["budget"], 1e-6),
        obs["cum_conv"] / max(vcap, 1e-6),
        min(3.0, obs["cum_cpa"] / max(target_cpa, 1e-6)),
        obs["mean_pcvr"],
        obs["last_win_rate"],
        obs["last_mean_paid"] / max(target_cpa, 1e-6),
    ], dtype=np.float32)


def record_to_vec(rec: Dict[str, float]) -> np.ndarray:
    return np.array([
        rec["time_left"],
        rec["budget_left"],
        rec["cum_spend_norm"],
        rec["cum_conv_norm"],
        rec["cum_cpa_ratio"],
        rec["mean_pcvr"],
        rec["last_win_rate"],
        rec["last_mean_paid_norm"],
    ], dtype=np.float32)


def extract_dataset_from_cycles(
    cycles: List[Dict[str, Any]],
    cpa_penalty_weight: float = 0.0,
    value_norm_cap: float = 60.0,
) -> Dict[str, np.ndarray]:
    """Convert logged cycle telemetry into (states, actions, rewards, next_states, dones, rtgs, seq_states, seq_actions, seq_rtgs)."""
    all_s, all_a, all_r, all_ns, all_d = [], [], [], [], []
    seq_s, seq_a, seq_rtg = [], [], []
    for cyc in cycles:
        recs = cyc["tick_records"]
        T = len(recs)
        vcap = float(recs[0].get("value_norm_cap", value_norm_cap)) if T > 0 else float(value_norm_cap)
        s_ep = np.stack([record_to_vec(r) for r in recs], axis=0)  # (T, OBS_DIM)
        a_ep = np.array([r["action_mult"] for r in recs], dtype=np.float32)
        # Step reward: conversions per tick normalized by vcap + optional terminal CPA violation penalty
        r_ep = np.array([r["tick_conv"] / max(vcap, 1e-6) for r in recs], dtype=np.float32)
        if cpa_penalty_weight > 0.0 and cyc["cpa_viol"] > 0.5:
            r_ep[-1] -= cpa_penalty_weight
        rtg_ep = np.cumsum(r_ep[::-1])[::-1].astype(np.float32)

        seq_s.append(s_ep)
        seq_a.append(a_ep)
        seq_rtg.append(rtg_ep)
        for t in range(T):
            all_s.append(s_ep[t])
            all_a.append(a_ep[t])
            all_r.append(r_ep[t])
            all_ns.append(s_ep[t + 1] if t + 1 < T else np.zeros(OBS_DIM, dtype=np.float32))
            all_d.append(1.0 if t + 1 == T else 0.0)

    return {
        "states": np.asarray(all_s, dtype=np.float32),
        "actions": np.asarray(all_a, dtype=np.float32),
        "rewards": np.asarray(all_r, dtype=np.float32),
        "next_states": np.asarray(all_ns, dtype=np.float32),
        "dones": np.asarray(all_d, dtype=np.float32),
        "seq_states": np.asarray(seq_s, dtype=np.float32),
        "seq_actions": np.asarray(seq_a, dtype=np.float32),
        "seq_rtgs": np.asarray(seq_rtg, dtype=np.float32),
    }


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 128, out_dim: int = 1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BCMLPBidder(BaseTickBidder):
    """Behavior-Cloning MLP Bidder (or top-quantile filtered BC)."""

    def __init__(self, name: str = "BC-MLP", hidden: int = 128, device: str = "cpu") -> None:
        self.name = name
        self.device = torch.device(device)
        self.model = _MLPNet(OBS_DIM, hidden, 1).to(self.device)
        self.obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
        self.obs_std = np.ones(OBS_DIM, dtype=np.float32)

    def fit(self, ds: Dict[str, np.ndarray], epochs: int = 25, batch_size: int = 256, lr: float = 1e-3, seed: int = 0) -> float:
        torch.manual_seed(seed)
        S = ds["states"]
        A = ds["actions"]
        self.obs_mean = S.mean(axis=0)
        self.obs_std = S.std(axis=0) + 1e-5
        Sn = torch.tensor((S - self.obs_mean) / self.obs_std, device=self.device)
        An = torch.tensor(A[:, None], device=self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()
        n = len(Sn)
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                pred = F.softplus(self.model(Sn[idx]))
                loss = F.mse_loss(pred, An[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
        self.model.eval()
        return last_loss

    @torch.no_grad()
    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        x = (obs_dict_to_vec(obs, obs["target_cpa"], obs.get("value_norm_cap", 60.0)) - self.obs_mean) / self.obs_std
        t = torch.from_numpy(x[None, :]).to(self.device)
        val = float(F.softplus(self.model(t)).item())
        return float(np.clip(val, 0.15, 1.50))


class IQLBidder(BaseTickBidder):
    """Implicit Q-Learning (Kostrikov et al., ICLR 2022) continuous-action auto-bidder."""

    def __init__(self, name: str = "IQL-Bidder", hidden: int = 128, expectile: float = 0.75, temp: float = 3.0, device: str = "cpu") -> None:
        self.name = name
        self.device = torch.device(device)
        self.expectile = float(expectile)
        self.temp = float(temp)
        self.q1 = _MLPNet(OBS_DIM + 1, hidden, 1).to(self.device)
        self.q2 = _MLPNet(OBS_DIM + 1, hidden, 1).to(self.device)
        self.q1_t = _MLPNet(OBS_DIM + 1, hidden, 1).to(self.device)
        self.q2_t = _MLPNet(OBS_DIM + 1, hidden, 1).to(self.device)
        self.v = _MLPNet(OBS_DIM, hidden, 1).to(self.device)
        self.pi = _MLPNet(OBS_DIM, hidden, 1).to(self.device)
        self.q1_t.load_state_dict(self.q1.state_dict())
        self.q2_t.load_state_dict(self.q2.state_dict())
        self.obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
        self.obs_std = np.ones(OBS_DIM, dtype=np.float32)

    def fit(self, ds: Dict[str, np.ndarray], epochs: int = 35, batch_size: int = 256, lr: float = 1e-3, gamma_rl: float = 0.99, seed: int = 0) -> Dict[str, float]:
        torch.manual_seed(seed)
        S, A, R, NS, D = ds["states"], ds["actions"], ds["rewards"], ds["next_states"], ds["dones"]
        self.obs_mean = S.mean(axis=0)
        self.obs_std = S.std(axis=0) + 1e-5
        Sn = torch.tensor((S - self.obs_mean) / self.obs_std, device=self.device)
        NSn = torch.tensor((NS - self.obs_mean) / self.obs_std, device=self.device)
        At = torch.tensor(A[:, None], device=self.device)
        Rt = torch.tensor(R[:, None], device=self.device)
        Dt = torch.tensor(D[:, None], device=self.device)

        opt_q = torch.optim.AdamW(list(self.q1.parameters()) + list(self.q2.parameters()), lr=lr)
        opt_v = torch.optim.AdamW(self.v.parameters(), lr=lr)
        opt_pi = torch.optim.AdamW(self.pi.parameters(), lr=lr)

        n = len(Sn)
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                s, a, r, ns, d = Sn[idx], At[idx], Rt[idx], NSn[idx], Dt[idx]
                sa = torch.cat([s, a], dim=-1)

                # 1. Expectile V update
                with torch.no_grad():
                    q_min = torch.minimum(self.q1_t(sa), self.q2_t(sa))
                v_pred = self.v(s)
                diff = q_min - v_pred
                w_exp = torch.where(diff > 0, self.expectile, 1.0 - self.expectile)
                loss_v = (w_exp * (diff ** 2)).mean()
                opt_v.zero_grad()
                loss_v.backward()
                opt_v.step()

                # 2. Q update
                with torch.no_grad():
                    target_q = r + gamma_rl * (1.0 - d) * self.v(ns)
                loss_q = F.mse_loss(self.q1(sa), target_q) + F.mse_loss(self.q2(sa), target_q)
                opt_q.zero_grad()
                loss_q.backward()
                opt_q.step()

                # 3. Advantage-weighted policy extraction
                with torch.no_grad():
                    adv = q_min - self.v(s)
                    weights = torch.clamp(torch.exp(self.temp * adv), max=25.0)
                pred_a = F.softplus(self.pi(s))
                loss_pi = (weights * ((pred_a - a) ** 2)).mean()
                opt_pi.zero_grad()
                loss_pi.backward()
                opt_pi.step()

                # Polyak target update
                with torch.no_grad():
                    for p, pt in zip(self.q1.parameters(), self.q1_t.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)
                    for p, pt in zip(self.q2.parameters(), self.q2_t.parameters()):
                        pt.data.mul_(0.995).add_(0.005 * p.data)

        self.pi.eval()
        return {"loss_v": float(loss_v.item()), "loss_q": float(loss_q.item()), "loss_pi": float(loss_pi.item())}

    @torch.no_grad()
    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        x = (obs_dict_to_vec(obs, obs["target_cpa"], obs.get("value_norm_cap", 60.0)) - self.obs_mean) / self.obs_std
        t = torch.from_numpy(x[None, :]).to(self.device)
        val = float(F.softplus(self.pi(t)).item())
        return float(np.clip(val, 0.15, 1.50))


class _CausalDT(nn.Module):
    def __init__(self, obs_dim: int, d_model: int = 64, n_heads: int = 4, n_layers: int = 3, max_t: int = 32) -> None:
        super().__init__()
        self.max_t = max_t
        self.emb_s = nn.Linear(obs_dim, d_model)
        self.emb_rtg = nn.Linear(1, d_model)
        self.emb_prev_a = nn.Linear(1, d_model)
        self.pos_emb = nn.Embedding(max_t, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 4,
            dropout=0.05, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, 1)

    def forward(self, states: torch.Tensor, rtgs: torch.Tensor, prev_actions: torch.Tensor) -> torch.Tensor:
        B, T, _ = states.shape
        pos = torch.arange(T, device=states.device).unsqueeze(0).expand(B, T)
        h = self.emb_s(states) + self.emb_rtg(rtgs.unsqueeze(-1)) + self.emb_prev_a(prev_actions.unsqueeze(-1)) + self.pos_emb(pos)
        causal_mask = torch.triu(torch.ones(T, T, device=states.device, dtype=torch.bool), diagonal=1)
        out = self.transformer(h, mask=causal_mask)
        return F.softplus(self.head(out)).squeeze(-1)


class DecisionTransformerBidder(BaseTickBidder):
    """Return-to-Go & Budget-Conditioned Causal Decision Transformer Auto-Bidder."""

    def __init__(
        self,
        name: str = "DT-Bidder",
        target_rtg: float = 0.85,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 3,
        value_norm_cap: float = 60.0,
        device: str = "cpu",
    ) -> None:
        self.name = name
        self.target_rtg = float(target_rtg)
        self.value_norm_cap = float(value_norm_cap)
        self.device = torch.device(device)
        self.model = _CausalDT(OBS_DIM, d_model=d_model, n_heads=n_heads, n_layers=n_layers).to(self.device)
        self.obs_mean = np.zeros(OBS_DIM, dtype=np.float32)
        self.obs_std = np.ones(OBS_DIM, dtype=np.float32)
        self._s_hist: List[np.ndarray] = []
        self._rtg_hist: List[float] = []
        self._pa_hist: List[float] = []
        self._curr_rtg = self.target_rtg

    def fit(self, ds: Dict[str, np.ndarray], epochs: int = 35, batch_size: int = 64, lr: float = 2e-3, seed: int = 0) -> float:
        torch.manual_seed(seed)
        S = ds["seq_states"]   # (N_ep, T, OBS_DIM)
        A = ds["seq_actions"]  # (N_ep, T)
        R = ds["seq_rtgs"]     # (N_ep, T)
        self.obs_mean = S.reshape(-1, OBS_DIM).mean(axis=0)
        self.obs_std = S.reshape(-1, OBS_DIM).std(axis=0) + 1e-5
        Sn = torch.tensor((S - self.obs_mean) / self.obs_std, device=self.device)
        At = torch.tensor(A, device=self.device)
        Rt = torch.tensor(R, device=self.device)
        prev_A = torch.zeros_like(At)
        prev_A[:, 1:] = At[:, :-1]

        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        self.model.train()
        n = len(Sn)
        last_loss = 0.0
        for _ in range(epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, batch_size):
                idx = perm[i : i + batch_size]
                pred = self.model(Sn[idx], Rt[idx], prev_A[idx])
                loss = F.mse_loss(pred, At[idx])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                last_loss = float(loss.item())
        self.model.eval()
        return last_loss

    def reset_cycle(self, budget: float, target_cpa: float, n_ticks: int) -> None:
        self._s_hist = []
        self._rtg_hist = []
        self._pa_hist = []
        self._curr_rtg = self.target_rtg

    @torch.no_grad()
    def select_multiplier(self, obs: Dict[str, float], rng: np.random.Generator) -> float:
        vcap = float(obs.get("value_norm_cap", self.value_norm_cap))
        if len(self._s_hist) > 0:
            self._curr_rtg = max(0.0, self._curr_rtg - obs["last_conv"] / max(vcap, 1e-6))
        x = (obs_dict_to_vec(obs, obs["target_cpa"], vcap) - self.obs_mean) / self.obs_std
        self._s_hist.append(x)
        self._rtg_hist.append(self._curr_rtg)
        prev_a = self._pa_hist[-1] if self._pa_hist else 0.0
        pa_seq = [0.0] + self._pa_hist if len(self._s_hist) > 1 else [0.0]

        st = torch.tensor(np.asarray(self._s_hist)[None, :, :], dtype=torch.float32, device=self.device)
        rt = torch.tensor(np.asarray(self._rtg_hist)[None, :], dtype=torch.float32, device=self.device)
        pt = torch.tensor(np.asarray(pa_seq)[None, :], dtype=torch.float32, device=self.device)
        pred = self.model(st, rt, pt)[0, -1].item()
        act = float(np.clip(pred, 0.15, 1.50))
        self._pa_hist.append(act)
        return act
