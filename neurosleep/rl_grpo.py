"""Verifiable GRPO (Group Relative Policy Optimization, DeepSeek-R1-Zero style) for NeuroSleep v7 & v8.

Removes the supervised scratchpad leash: the model receives ONLY the raw prompt, samples `G` free
rollouts (free to discover shorter, cleaner, or latent-thought methodologies!), and is rewarded
strictly by our exact post-hoc mathematical verifier:
  - +1.00 if the final answer is mathematically exact (any valid satisfying assignment for SAT!)
  - +parsimony_bonus * (1 - len/max_new) ONLY when exact (incentivizes elegant/compressed strategies)
  -  0.00 if wrong
  - -0.25 if unterminated (failed to emit <END>)

Uses group-relative advantages (zero critic network -> <2.3 GB VRAM on RTX 3050 4 GB) and
Schulman's unbiased non-negative KL estimator against the frozen starting reference checkpoint.
"""
from __future__ import annotations

import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from neurosleep.exam import full_exam
from neurosleep.models import MathNet, collate, sample_generate
from neurosleep.tasks import TaskConfig, active_tasks, make_example
from neurosleep.tasks_advanced import eval_cnf, make_cnf_instance, parse_sat_assignment, soddisfa_prompt
from neurosleep.train import load_checkpoint, make_grok_optimizer, save_checkpoint
from neurosleep.vocab import END, UNSAT, extract_final

FRONTIER_RL_TASKS: tuple[str, ...] = (
    "sequenza",
    "logica_smt",
    "fattorizza",
    "primo",
    "soddisfa",
    "tautologia",
    "risolvi",
    "espandi",
    "decimale",
    "frazione",
    "sistema",
    "potenza",
    "somma",
    "moltiplica",
    "dividi",
)


HARD_RL_TASKS: tuple[str, ...] = (
    "sequenza",
    "sequenza",
    "risolvi",
    "risolvi",
    "soddisfa",
    "soddisfa",
    "sistema",
    "logica_smt",
    "tautologia",
    "fattorizza",
    "espandi",
    "mcm",
    "moltiplica",
    "dividi",
    "deduci",
)


def _sample_rl_item(task: str, rng: random.Random, cfg: TaskConfig,
                    split: str = "train") -> dict[str, Any]:
    """Sample a verifiable RL problem (NEVER exposes the gold scratchpad to the policy loss!)."""
    if task == "soddisfa":
        n_vars = rng.choice((2, 3, 3))
        want_sat = rng.random() < 0.65
        cls = make_cnf_instance(rng, n_vars, rng.randint(3, 5), want_sat=want_sat)
        q = soddisfa_prompt(cls)
        return dict(task=task, q=q, exp_final=None, cnf=cls, is_sat=want_sat, max_new=164)
    q, gold = make_example(task, rng, cfg, split=split)
    exp_f = extract_final(gold)
    max_new = min(max(len(gold) + 32, 64), 196)
    return dict(task=task, q=q, exp_final=exp_f, cnf=None, is_sat=None, max_new=max_new)


def score_rollout(item: dict[str, Any], gen: list[int], parsimony_bonus: float = 0.12) -> tuple[float, bool]:
    """Exact post-hoc verifiable reward (returns `(reward, is_correct)`)."""
    if not gen or gen[-1] != END:
        return -0.25, False
    fin = extract_final(gen)
    if fin is None:
        return -0.25, False
    if item["cnf"] is not None:
        if not item["is_sat"]:
            ok = fin == [UNSAT]
        else:
            asg = parse_sat_assignment(fin)
            needed = {v for cl in item["cnf"] for v, _ in cl}
            ok = asg is not None and needed.issubset(asg.keys()) and eval_cnf(item["cnf"], asg)
    else:
        ok = (fin == item["exp_final"])
    if not ok:
        return 0.0, False
    parsimony = max(0.0, 1.0 - len(gen) / float(max(item["max_new"], 1)))
    return 1.0 + parsimony_bonus * parsimony, True


def _token_log_probs(model: MathNet, x: torch.Tensor, y: torch.Tensor,
                     pfx: torch.Tensor, use_cuda: bool) -> torch.Tensor:
    """Compute per-token log p(y_t | x_{<=t}) of shape `(B, T)` (0 at ignored positions)."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_cuda):
        logits = model(x, prefix_lens=pfx)
    log_p = F.log_softmax(logits.float(), dim=-1)
    safe_y = y.clamp_min(0)
    gathered = log_p.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
    return gathered * (y != -100).float()


def grpo_step(
    model: MathNet,
    ref_model: MathNet,
    opt: torch.optim.Optimizer,
    items: list[dict[str, Any]],
    device: str | torch.device,
    group_size: int = 4,
    temperature: float = 0.8,
    top_p: float = 0.95,
    kl_beta: float = 0.04,
    clip_eps: float = 0.2,
    parsimony_bonus: float = 0.12,
    moe_weight: float = 0.01,
    ponder_weight: float = 0.001,
) -> dict[str, float]:
    """Execute ONE verifiable GRPO optimizer step across `len(items)` prompts x `group_size` rollouts."""
    use_cuda = str(device).startswith("cuda")
    rep_qs: list[list[int]] = []
    max_new = max(it["max_new"] for it in items)
    for it in items:
        for _ in range(group_size):
            rep_qs.append(it["q"])

    rollouts = sample_generate(
        model, rep_qs, device, max_new=max_new, temperature=temperature, top_p=top_p, chunk=64,
    )

    # Compute group-relative advantages; keep only groups with non-zero variance (informative signal!)
    sel_pairs: list[tuple[list[int], list[int]]] = []
    sel_advs: list[float] = []
    total_correct = 0
    total_reward = 0.0
    total_len = 0
    for idx, it in enumerate(items):
        grp_gens = rollouts[idx * group_size:(idx + 1) * group_size]
        scored = [score_rollout(it, g, parsimony_bonus=parsimony_bonus) for g in grp_gens]
        rews = [r for r, _ in scored]
        oks = [ok for _, ok in scored]
        total_correct += sum(oks)
        total_reward += sum(rews)
        total_len += sum(len(g) for g in grp_gens)
        mean_r = sum(rews) / group_size
        var_r = sum((r - mean_r) ** 2 for r in rews) / group_size
        std_r = math.sqrt(var_r)
        if std_r < 1e-5:
            continue
        for g, r in zip(grp_gens, rews):
            if not g:
                continue
            sel_pairs.append((it["q"], g))
            sel_advs.append((r - mean_r) / (std_r + 1e-6))

    n_tot = max(len(items) * group_size, 1)
    metrics = dict(
        reward=total_reward / n_tot,
        acc=total_correct / n_tot,
        mean_len=total_len / n_tot,
        active_rollouts=float(len(sel_pairs)),
        loss=0.0,
        kl=0.0,
    )
    if not sel_pairs:
        return metrics

    # Process in micro-batches of 8 rollouts to keep peak VRAM strictly < 2.3 GB on RTX 3050!
    model.train()
    opt.zero_grad(set_to_none=True)
    micro = 8
    n_chunks = (len(sel_pairs) + micro - 1) // micro
    loss_acc = 0.0
    kl_acc = 0.0

    for ci in range(0, len(sel_pairs), micro):
        sub_p = sel_pairs[ci:ci + micro]
        sub_a = torch.tensor(sel_advs[ci:ci + micro], dtype=torch.float32, device=device)  # (m,)
        x, y, pfx = collate(sub_p, device)
        mask = (y != -100).float()
        tok_counts = mask.sum(dim=1).clamp_min(1.0)

        with torch.no_grad():
            ref_lp = _token_log_probs(ref_model, x, y, pfx, use_cuda)

        new_lp = _token_log_probs(model, x, y, pfx, use_cuda)
        old_lp = new_lp.detach()
        log_ratio = (new_lp - old_lp).clamp(-10.0, 10.0)
        ratio = torch.exp(log_ratio)
        adv_tok = sub_a[:, None]
        pg1 = ratio * adv_tok
        pg2 = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps) * adv_tok
        pg_loss = -((torch.minimum(pg1, pg2) * mask).sum(dim=1) / tok_counts).mean()

        # Schulman unbiased non-negative KL(pi || pi_ref)
        diff_ref = (ref_lp - new_lp).clamp(-10.0, 10.0)
        kl_tok = torch.exp(diff_ref) - diff_ref - 1.0
        kl_val = ((kl_tok * mask).sum(dim=1) / tok_counts).mean()

        total_l = pg_loss + kl_beta * kl_val
        if model.is_v8:
            aux = model.get_aux_losses()
            if aux["moe_loss"] is not None:
                total_l = total_l + moe_weight * aux["moe_loss"]
            if aux["ponder_loss"] is not None:
                total_l = total_l + ponder_weight * aux["ponder_loss"]

        (total_l / n_chunks).backward()
        loss_acc += float(total_l.item()) / n_chunks
        kl_acc += float(kl_val.item()) / n_chunks
        del x, y, pfx, old_lp, ref_lp, new_lp, total_l

    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    metrics["loss"] = loss_acc
    metrics["kl"] = kl_acc
    return metrics


def train_grpo_rl(
    base_ckpt: Path,
    out_dir: Path,
    steps: int = 400,
    prompts_per_step: int = 6,
    group_size: int = 4,
    lr: float = 6e-5,
    kl_beta: float = 0.04,
    temperature: float = 0.8,
    parsimony_bonus: float = 0.12,
    preset: str = "frontier",
    eval_every: int = 100,
    run_final_exam: bool = True,
    exam_n: int = 16,
    seed: int = 1,
    device: str | None = None,
) -> dict[str, Any]:
    """Run verifiable GRPO RL on any trained `v7` or `v8` checkpoint (zero supervised scratchpad loss!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_cuda = dev.startswith("cuda")
    torch.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)

    model, tcfg, _ = load_checkpoint(base_ckpt, device=dev)
    model.clear_aux_cache()
    ref_model = copy.deepcopy(model).eval().requires_grad_(False)
    for m in (model, ref_model):
        for mod in m.modules():
            if isinstance(mod, torch.nn.RNNBase):
                mod.flatten_parameters()

    avail = set(active_tasks(tcfg))
    if preset == "hard":
        rl_tasks = tuple(t for t in HARD_RL_TASKS if t in avail)
    elif preset == "frontier":
        rl_tasks = tuple(t for t in FRONTIER_RL_TASKS if t in avail)
    else:
        rl_tasks = active_tasks(tcfg)
    unique_eval_tasks = tuple(dict.fromkeys(rl_tasks))
    opt = make_grok_optimizer(model, lr=lr, weight_decay=0.005, use_cuda=use_cuda)
    rng = random.Random(seed + 8800)

    def _eval_dev() -> tuple[float, float]:
        ev_rng = random.Random(99001)
        ev_items = [_sample_rl_item(t, ev_rng, tcfg, split="dev") for t in unique_eval_tasks for _ in range(4)]
        max_n = max(it["max_new"] for it in ev_items)
        preds = sample_generate(model, [it["q"] for it in ev_items], dev, max_new=max_n, temperature=0.0, chunk=64)
        oks = 0
        ok_lens: list[int] = []
        for it, g in zip(ev_items, preds):
            _, ok = score_rollout(it, g, parsimony_bonus=0.0)
            if ok:
                oks += 1
                ok_lens.append(len(g))
        acc = oks / max(len(ev_items), 1)
        mean_ok_len = sum(ok_lens) / max(len(ok_lens), 1)
        return acc, mean_ok_len

    best_dev, best_len = _eval_dev()
    print(f"[grpo-rl s={seed}] base={base_ckpt} arch={model.cfg.arch} preset={preset} tasks={len(unique_eval_tasks)} "
          f"steps={steps} P={prompts_per_step} G={group_size} T={temperature} lr={lr} kl={kl_beta} | "
          f"init_dev_acc={best_dev:.3f} init_ok_len={best_len:.1f}", flush=True)
    save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
        regime="grpo_rl", step=0, dev_acc=best_dev, dev_ok_len=best_len,
    ))

    t0 = time.perf_counter()
    curve: list[dict[str, float]] = []
    win: list[dict[str, float]] = []
    for step in range(1, steps + 1):
        items = [_sample_rl_item(rng.choice(rl_tasks), rng, tcfg, split="train") for _ in range(prompts_per_step)]
        m = grpo_step(
            model, ref_model, opt, items, dev,
            group_size=group_size, temperature=temperature, kl_beta=kl_beta,
            parsimony_bonus=parsimony_bonus,
        )
        win.append(m)
        if use_cuda and step % 25 == 0:
            torch.cuda.empty_cache()
        if step % 10 == 0 or step == steps:
            el = time.perf_counter() - t0
            avg = {k: sum(w[k] for w in win) / len(win) for k in m}
            win.clear()
            curve.append(dict(step=step, **{k: round(v, 4) for k, v in avg.items()}, seconds=round(el, 1)))
            print(f"[grpo-rl s={seed}] step {step}/{steps} acc={avg['acc']:.3f} rew={avg['reward']:.3f} "
                  f"len={avg['mean_len']:.1f} kl={avg['kl']:.4f} active={avg['active_rollouts']:.1f}/{prompts_per_step*group_size} ({el:.0f}s)", flush=True)
        if eval_every > 0 and (step % eval_every == 0 or step == steps):
            d_acc, d_len = _eval_dev()
            improved = (d_acc > best_dev + 1e-6) or (abs(d_acc - best_dev) <= 1e-6 and d_len <= best_len)
            if improved:
                best_dev = d_acc
                best_len = d_len
                save_checkpoint(out_dir / "model.pt", model, tcfg, extra=dict(
                    regime="grpo_rl", base_ckpt=str(base_ckpt), step=step,
                    dev_acc=best_dev, dev_ok_len=best_len, seed=seed,
                ))
            print(f"  [grpo-rl eval step {step}] dev_acc={d_acc:.3f} ok_len={d_len:.1f} "
                  f"(best={best_dev:.3f} len={best_len:.1f}, saved={improved})", flush=True)

    del ref_model
    if use_cuda:
        torch.cuda.empty_cache()
    # Reload best dev checkpoint for final exam!
    best_model, _, _ = load_checkpoint(out_dir / "model.pt", device=dev)
    exam = full_exam(best_model, tcfg, dev, n_seen=exam_n, n_ood=exam_n) if run_final_exam else {}
    report = dict(
        regime="grpo_rl", base_ckpt=str(base_ckpt), seed=seed, steps=steps,
        rl_tasks=list(unique_eval_tasks), best_dev_acc=best_dev, best_dev_ok_len=best_len,
        train_seconds=round(time.perf_counter() - t0, 1),
        model_cfg=best_model.cfg.to_dict(), task_cfg=tcfg.__dict__,
        curve=curve, exam=exam,
    )
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
