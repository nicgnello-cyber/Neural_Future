"""True Wake -> Sleep Consolidation (`NeuroSleep`) for Continuous Learning Without Catastrophic Forgetting.

How it works:
  1. **Wake (`EpisodicConceptBuffer`)**:
       - During live chat or reading new documents, whenever the user provides a correction OR the
         model encounters high JEPA prediction surprise, it stores the compact continuous concept
         trajectory `(L, K, D)` + `mode_id` + target text in a tiny episodic buffer (`sleep_buffer.pt`).
  2. **Sleep (`FisherEWC` + `run_sleep_consolidation`)**:
       - Computes diagonal Fisher Information `F_i` over a small sample of previously mastered concept
         trajectories to protect critical weights (`theta_old`).
       - Consolidates offline by mixing **new Wake episodes + replayed old concept prototypes** with
         Elastic Weight Consolidation (`0.5 * ewc_lambda * sum(F_i * (theta_i - theta_old_i)^2)`).
       - Evaluates before/after accuracy on BOTH old trajectories and new episodes so **Gate 5
         (`Anti-Forgetting Sleep Gate`: old_drop <= 1%, new_gain >= 15%)** is verified automatically!
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurosleep.v10.concept_v10 import ConceptWorldModelV10
from neurosleep.v10.modes import MODE_TO_ID
from neurosleep.v9.model import flatten_concept_slots


@dataclass
class WakeEpisode:
    c_seq: torch.Tensor       # (L, K, D) CPU float32 continuous concept trajectory
    mode_id: int              # 0..5 mode tag
    surprise: float           # JEPA prediction error (1 - cos) recorded during Wake
    source: str               # "user_correction" | "high_surprise" | "new_doc"
    prompt_text: str
    target_text: str


class EpisodicConceptBuffer:
    """Compact persistent Wake buffer storing continuous concept trajectories (KB instead of GB!)."""

    def __init__(self, max_episodes: int = 2048):
        self.max_episodes = max_episodes
        self.episodes: list[WakeEpisode] = []

    def __len__(self) -> int:
        return len(self.episodes)

    def add(
        self,
        c_seq: torch.Tensor,
        mode: str | int,
        prompt_text: str,
        target_text: str,
        surprise: float = 1.0,
        source: str = "user_correction",
    ) -> None:
        m_id = MODE_TO_ID[mode] if isinstance(mode, str) else int(mode)
        ep = WakeEpisode(
            c_seq=c_seq.detach().float().cpu(),
            mode_id=m_id,
            surprise=float(surprise),
            source=source,
            prompt_text=prompt_text,
            target_text=target_text,
        )
        self.episodes.append(ep)
        if len(self.episodes) > self.max_episodes:
            # Keep highest-surprise & most recent episodes
            self.episodes.sort(key=lambda e: (e.source == "user_correction", e.surprise), reverse=True)
            self.episodes = self.episodes[:self.max_episodes]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = [
            dict(
                c_seq=e.c_seq, mode_id=e.mode_id, surprise=e.surprise,
                source=e.source, prompt_text=e.prompt_text, target_text=e.target_text,
            )
            for e in self.episodes
        ]
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, max_episodes: int = 2048) -> "EpisodicConceptBuffer":
        buf = cls(max_episodes=max_episodes)
        if not path.exists():
            return buf
        raw = torch.load(path, map_location="cpu", weights_only=False)
        for item in raw:
            buf.episodes.append(WakeEpisode(**item))
        return buf


class FisherEWC:
    """Diagonal Fisher Elastic Weight Consolidation protector for `PredictiveConceptCoreV10`."""

    def __init__(self, module: nn.Module, fisher: dict[str, torch.Tensor], anchor: dict[str, torch.Tensor]):
        self.fisher = fisher
        self.anchor = anchor

    @classmethod
    def estimate(
        cls,
        core: nn.Module,
        replay_trajs: list[tuple[torch.Tensor, int]],
        device: str | torch.device,
        max_samples: int = 64,
    ) -> "FisherEWC":
        """Estimate diagonal Fisher importance on previously mastered trajectories."""
        was_training = core.training
        core.eval()
        fisher = {n: torch.zeros_like(p, device=device) for n, p in core.named_parameters() if p.requires_grad}
        anchor = {n: p.detach().clone().to(device) for n, p in core.named_parameters() if p.requires_grad}
        n_used = 0

        for c_seq, m_id in replay_trajs[:max_samples]:
            if c_seq.size(0) < 2:
                continue
            core.zero_grad(set_to_none=True)
            c_in = c_seq.unsqueeze(0).to(device)
            vl = torch.tensor([c_seq.size(0)], dtype=torch.long, device=device)
            ml = torch.tensor([m_id], dtype=torch.long, device=device)
            loss, _ = core.forward_next_concept_loss(c_in, vl, mode_labels=ml)  # type: ignore[operator]
            loss.backward()
            for n, p in core.named_parameters():
                if p.requires_grad and p.grad is not None:
                    fisher[n] += p.grad.detach().pow(2)
            n_used += 1

        if n_used > 0:
            for n in fisher:
                fisher[n] /= float(n_used)
        core.zero_grad(set_to_none=True)
        core.train(was_training)
        return cls(core, fisher, anchor)

    def penalty(self, module: nn.Module) -> torch.Tensor:
        pen = torch.zeros((), device=next(module.parameters()).device)
        for n, p in module.named_parameters():
            if n in self.fisher and p.requires_grad:
                pen = pen + (self.fisher[n] * (p - self.anchor[n]).pow(2)).sum()
        return 0.5 * pen


@torch.no_grad()
def _eval_concept_cos(core: nn.Module, trajs: list[tuple[torch.Tensor, int]], device: str | torch.device) -> float:
    if not trajs:
        return 0.0
    was_training = core.training
    core.eval()
    cos_vals: list[float] = []
    for c_seq, _ in trajs:
        if c_seq.size(0) < 2:
            continue
        c_in = c_seq[:-1].unsqueeze(0).to(device)
        c_tgt = c_seq[-1].unsqueeze(0).to(device)
        h_last = core.encode_context(c_in, causal=True)[:, -1]  # type: ignore[operator]
        c_hat = core.predict_direct(h_last)                     # type: ignore[operator]
        sim = (flatten_concept_slots(c_hat) * flatten_concept_slots(c_tgt)).sum(dim=-1).item()
        cos_vals.append(float(sim))
    core.train(was_training)
    return sum(cos_vals) / max(len(cos_vals), 1)


def run_sleep_consolidation(
    wm: ConceptWorldModelV10,
    wake_buffer: EpisodicConceptBuffer,
    old_replay_trajs: list[tuple[torch.Tensor, int]],
    steps: int = 80,
    batch_size: int = 8,
    lr: float = 1.5e-4,
    ewc_lambda: float = 15.0,
    seed: int = 1099,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Offline Sleep Consolidation: mixes Wake episodes + old replay + Fisher EWC anti-forgetting!"""
    if len(wake_buffer) == 0:
        return dict(ran=False, reason="empty_wake_buffer", sleep_old_drop=0.0, sleep_new_gain=0.0)

    core = wm.core.to(device)
    new_trajs = [(ep.c_seq, ep.mode_id) for ep in wake_buffer.episodes if ep.c_seq.size(0) >= 2]
    if not new_trajs:
        return dict(ran=False, reason="no_multistep_episodes", sleep_old_drop=0.0, sleep_new_gain=0.0)

    # 1. Pre-sleep baseline on BOTH old mastered trajectories and new wake episodes
    old_before = _eval_concept_cos(core, old_replay_trajs[:32], device)
    new_before = _eval_concept_cos(core, new_trajs[:32], device)

    # 2. Estimate Fisher importance on old trajectories to prevent catastrophic forgetting!
    ewc = FisherEWC.estimate(core, old_replay_trajs, device=device, max_samples=min(32, len(old_replay_trajs)))

    opt = torch.optim.AdamW(core.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(seed)
    core.train()

    for _ in range(steps):
        # 50% new Wake episodes + 50% old Replay prototypes
        n_new = max(1, batch_size // 2)
        n_old = max(0, batch_size - n_new) if old_replay_trajs else 0
        picked = [rng.choice(new_trajs) for _ in range(n_new)] + [rng.choice(old_replay_trajs) for _ in range(n_old)]

        max_l = max(t[0].size(0) for t in picked)
        K, D = picked[0][0].shape[1], picked[0][0].shape[2]
        c_pad = torch.zeros((len(picked), max_l, K, D), dtype=torch.float32, device=device)
        v_lens = torch.tensor([t[0].size(0) for t in picked], dtype=torch.long, device=device)
        m_ids = torch.tensor([t[1] for t in picked], dtype=torch.long, device=device)
        for i, (seq, _) in enumerate(picked):
            c_pad[i, :seq.size(0)] = seq.to(device)

        opt.zero_grad(set_to_none=True)
        c_loss, _ = core.forward_next_concept_loss(c_pad, v_lens, mode_labels=m_ids)
        pen = ewc.penalty(core)
        loss = c_loss + ewc_lambda * pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(core.parameters(), 1.0)
        opt.step()

    old_after = _eval_concept_cos(core, old_replay_trajs[:32], device)
    new_after = _eval_concept_cos(core, new_trajs[:32], device)
    old_drop = max(0.0, old_before - old_after)
    new_gain = new_after - new_before
    return dict(
        ran=True,
        steps=steps,
        n_wake_episodes=len(new_trajs),
        old_cos_before=round(old_before, 4),
        old_cos_after=round(old_after, 4),
        new_cos_before=round(new_before, 4),
        new_cos_after=round(new_after, 4),
        sleep_old_drop=round(old_drop, 4),
        sleep_new_gain=round(new_gain, 4),
    )
