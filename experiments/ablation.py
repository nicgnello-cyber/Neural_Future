"""Controlled GPU ablations and full benchmark runner for NeuroSleep."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurosleep.models import ModelConfig
from neurosleep.tasks import TaskConfig
from neurosleep.train import (
    run_base8_transfer, train_consolidate_step7, train_continual_step4, train_continual_step5,
    train_continual_step6, train_continual_step7, train_continual_step8, train_continual_step9,
    train_continual_step10, train_distill_v4_to_v5, train_joint, train_neurosleep, train_v5_curriculum,
)
from neurosleep.train_grokking import (
    run_v5_full_roadmap, train_continual_step_advanced, train_v5_consolidate_all48,
    train_v5_grokking_3stage, train_v5_polish, train_v6_full_pipeline, train_v6_stage5b_recovery,
    train_v7_full_pipeline,
)
from neurosleep.train_v8 import train_v8_full_pipeline
from neurosleep.rl_grpo import train_grpo_rl
from neurosleep.concepts import evaluate_concept_alignment
from neurosleep.v9.dataset import generate_v9_corpus
from neurosleep.v9.train_v9 import (
    train_v9_core,
    train_v9_decoder,
    train_v9_encoder,
    train_v9_pointer_bridge,
)


ABLATION_PRESETS: dict[str, tuple[ModelConfig, TaskConfig]] = {
    # 1. Previous baseline: Causal LSTM + NoPE Transformer, direct MSB->LSB answers
    "baseline_causal_direct": (
        ModelConfig(arch="causal", width=128, depth=4, heads=4, pos="none", recurrent=True),
        TaskConfig(mode="direct"),
    ),
    # 2. Prefix-LM + BiGRU/GRU Hybrid + ALiBi, direct MSB->LSB answers (isolates architecture effect)
    "prefix_hybrid_direct": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="alibi", recurrent=True),
        TaskConfig(mode="direct"),
    ),
    # 3. Prefix-LM + BiGRU/GRU Hybrid + ALiBi, compact LSB->MSB scratchpad
    "prefix_hybrid_lsb": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb"),
    ),
    # 4. Prefix-LM + BiGRU/GRU Hybrid + ALiBi, explicit step-by-step CoT scratchpad
    "prefix_hybrid_cot": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="alibi", recurrent=True),
        TaskConfig(mode="cot"),
    ),
    # 5. Looped Prefix-Hybrid (2 unique blocks x 3 loops = 6 effective layers) + CoT
    "looped_hybrid_cot": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=2, heads=4, loops=3, pos="alibi", recurrent=True),
        TaskConfig(mode="cot"),
    ),
    # 6. Prefix-LSTM Hybrid + Half-ALiBi/Half-Global + Pure-Text Tape Reduction ("Carta e Penna")
    "prefix_lstm_tape": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="alibi", recurrent=True),
        TaskConfig(mode="tape"),
    ),
    # 7. Prefix-LSTM Hybrid + NoPE + Pure-Text Tape Reduction
    "prefix_lstm_nope_tape": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="none", recurrent=True),
        TaskConfig(mode="tape", max_digits=3, place_digits=5),
    ),
    # 8. High-Quality Inductive Curriculum (1-5 digits -> OOD 6, 7, 8, 10 digits)
    "baseline_causal_5d": (
        ModelConfig(arch="causal", width=128, depth=4, heads=4, pos="none", recurrent=True),
        TaskConfig(mode="direct", max_digits=5, place_digits=6),
    ),
    "prefix_lstm_cot_5d": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="alibi", recurrent=True),
        TaskConfig(mode="cot", max_digits=5, place_digits=6),
    ),
    "prefix_lstm_nope_cot_5d": (
        ModelConfig(arch="prefix_hybrid", width=128, depth=4, heads=4, pos="none", recurrent=True),
        TaskConfig(mode="cot", max_digits=5, place_digits=6),
    ),
    # 9. Generic Location-Aware Shift-Attention Pointer Architecture (designed for 20-digit+ OOD!)
    "prefix_pointer_lsb_5d": (
        ModelConfig(arch="prefix_pointer", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=5, place_digits=6),
    ),
    "prefix_pointer_lsb_7d": (
        ModelConfig(arch="prefix_pointer", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7),
    ),
    "prefix_pointer_cot_5d": (
        ModelConfig(arch="prefix_pointer", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="cot", max_digits=5, place_digits=6),
    ),
    # 10. Closed-Loop 5-op NTM Shift-Attention Pointer Architecture ([content, left, stay, right, anchor(t-1)] + r_{t-1})
    "prefix_pointer_v2_lsb_5d": (
        ModelConfig(arch="prefix_pointer_v2", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=5, place_digits=6),
    ),
    "prefix_pointer_v2_lsb_7d": (
        ModelConfig(arch="prefix_pointer_v2", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7),
    ),
    # 11. Full Steps 1-4 Unified Champion (10 Closed-Loop NTM Pointer Heads, head_dim=16, ~1.87M params)
    "prefix_pointer_v2_step4_7d": (
        ModelConfig(arch="prefix_pointer_v2", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True),
    ),
    # 12. Prefix-Pointer v3: Dual Closed-Loop Gated-Reset Shift-Attention (Block 0 + Block 2, 16 pointer heads, ~1.21M params!)
    "prefix_pointer_v3_s13_7d": (
        ModelConfig(arch="prefix_pointer_v3", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=False, cmp_scratchpad=True),
    ),
    "prefix_pointer_v3_step4_7d": (
        ModelConfig(arch="prefix_pointer_v3", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True),
    ),
    "prefix_pointer_v3_step5_7d": (
        ModelConfig(arch="prefix_pointer_v3", width=128, depth=4, heads=8, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True),
    ),
    # 13. Prefix-Pointer v4: Dual Closed-Loop Gated-Reset + NTM Bookmark (w=160, h=10 -> 20 Shift heads, ~1.89M params)
    "prefix_pointer_v4_s13_7d": (
        ModelConfig(arch="prefix_pointer_v4", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=False, cmp_scratchpad=True, cmp_mixed_scratchpad=False),
    ),
    "prefix_pointer_v4_step6_7d": (
        ModelConfig(arch="prefix_pointer_v4", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, cmp_mixed_scratchpad=False),
    ),
    "prefix_pointer_v4_step7_7d": (
        ModelConfig(arch="prefix_pointer_v4", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, include_step7=True, cmp_mixed_scratchpad=False),
    ),
    "prefix_pointer_v4_step8_7d": (
        ModelConfig(arch="prefix_pointer_v4", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, include_step7=True, include_step8=True, cmp_mixed_scratchpad=False),
    ),
    "prefix_pointer_v4_step9_7d": (
        ModelConfig(arch="prefix_pointer_v4", width=160, depth=4, heads=10, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, include_step7=True, include_step8=True, include_step9=True, cmp_mixed_scratchpad=False),
    ),
    # 14. Prefix-Pointer v5: 3-Level Hierarchical Dual-Bookmark Shift-Attention (w=192, d=6, h=12 -> 36 pointer heads, ~3.8M params!)
    "prefix_pointer_v5_s16_7d": (
        ModelConfig(arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, cmp_mixed_scratchpad=False),
    ),
    "prefix_pointer_v5_all_7d": (
        ModelConfig(arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi", recurrent=True),
        TaskConfig(mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True, include_step5=True, include_step6=True, include_step7=True, include_step8=True, include_step9=True, cmp_mixed_scratchpad=False),
    ),
}


def main() -> None:
    p = argparse.ArgumentParser(description="Run NeuroSleep ablations, multi-seed joint, NeuroSleep, or Base-8 transfer.")
    sub = p.add_subparsers(dest="cmd", required=True)

    ab = sub.add_parser("ablate", help="Run controlled architecture + scratchpad ablation")
    ab.add_argument("--out", type=Path, default=Path("runs/ablation"))
    ab.add_argument("--presets", nargs="+", default=list(ABLATION_PRESETS.keys()))
    ab.add_argument("--steps", type=int, default=4000)
    ab.add_argument("--batch", type=int, default=96)
    ab.add_argument("--lr", type=float, default=1e-3)
    ab.add_argument("--seed", type=int, default=1)

    jn = sub.add_parser("joint", help="Train a specific preset across one or more seeds")
    jn.add_argument("--out", type=Path, required=True)
    jn.add_argument("--preset", choices=list(ABLATION_PRESETS.keys()), required=True)
    jn.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    jn.add_argument("--steps", type=int, default=7000)
    jn.add_argument("--batch", type=int, default=96)
    jn.add_argument("--lr", type=float, default=9e-4)

    ns = sub.add_parser("neurosleep", help="Run sequential NeuroSleep (Step 1 -> Step 2 -> Step 3)")
    ns.add_argument("--out", type=Path, required=True)
    ns.add_argument("--preset", choices=list(ABLATION_PRESETS.keys()), required=True)
    ns.add_argument("--seed", type=int, default=1)
    ns.add_argument("--stage-steps", nargs=3, type=int, default=[2500, 2500, 4000])
    ns.add_argument("--batch", type=int, default=96)
    ns.add_argument("--lr", type=float, default=9e-4)

    b8 = sub.add_parser("base8", help="Run Base-8 conceptual transfer test")
    b8.add_argument("--ckpt", type=Path, required=True)
    b8.add_argument("--out", type=Path, required=True)
    b8.add_argument("--steps", type=int, default=800)
    b8.add_argument("--seed", type=int, default=77)

    ex = sub.add_parser("exam", help="Run full automated OOD (up to 20-digit) exam on any saved checkpoint")
    ex.add_argument("--ckpt", type=Path, required=True)
    ex.add_argument("--out", type=Path, default=None)
    ex.add_argument("--cases", type=int, default=32)

    s4 = sub.add_parser("step4-neurosleep", help="Continual NeuroSleep Step 4 (subtraction & negatives) onto a Steps 1-3 checkpoint")
    s4.add_argument("--ckpt", type=Path, required=True)
    s4.add_argument("--out", type=Path, required=True)
    s4.add_argument("--steps", type=int, default=4000)
    s4.add_argument("--batch", type=int, default=96)
    s4.add_argument("--lr", type=float, default=8e-4)
    s4.add_argument("--kd-start", type=float, default=1.2)
    s4.add_argument("--kd-end", type=float, default=0.15)
    s4.add_argument("--long-every", type=int, default=3)
    s4.add_argument("--seed", type=int, default=1)

    s5 = sub.add_parser("step5-neurosleep", help="Continual NeuroSleep Step 5 (multiplication) onto a Steps 1-4 checkpoint")
    s5.add_argument("--ckpt", type=Path, required=True)
    s5.add_argument("--out", type=Path, required=True)
    s5.add_argument("--steps", type=int, default=4500)
    s5.add_argument("--batch", type=int, default=96)
    s5.add_argument("--lr", type=float, default=9e-4)
    s5.add_argument("--kd-start", type=float, default=1.2)
    s5.add_argument("--kd-end", type=float, default=0.12)
    s5.add_argument("--long-every", type=int, default=3)
    s5.add_argument("--seed", type=int, default=1)

    s6 = sub.add_parser("step6-neurosleep", help="Continual NeuroSleep Step 6 (Euclidean division) onto a Steps 1-5 checkpoint")
    s6.add_argument("--ckpt", type=Path, required=True)
    s6.add_argument("--out", type=Path, required=True)
    s6.add_argument("--steps", type=int, default=4000)
    s6.add_argument("--batch", type=int, default=96)
    s6.add_argument("--lr", type=float, default=9e-4)
    s6.add_argument("--kd-start", type=float, default=1.2)
    s6.add_argument("--kd-end", type=float, default=0.12)
    s6.add_argument("--long-every", type=int, default=3)
    s6.add_argument("--seed", type=int, default=1)

    s7 = sub.add_parser("step7-neurosleep", help="Continual NeuroSleep Step 7 (Boolean logic & set theory) onto a Steps 1-6 checkpoint")
    s7.add_argument("--ckpt", type=Path, required=True)
    s7.add_argument("--out", type=Path, required=True)
    s7.add_argument("--steps", type=int, default=4500)
    s7.add_argument("--batch", type=int, default=96)
    s7.add_argument("--lr", type=float, default=8e-4)
    s7.add_argument("--kd-start", type=float, default=1.2)
    s7.add_argument("--kd-end", type=float, default=0.12)
    s7.add_argument("--long-every", type=int, default=3)
    s7.add_argument("--seed", type=int, default=1)

    c7 = sub.add_parser("consolidate-step7", help="Fase A: Targeted NeuroSleep consolidation on Steps 1-7 weak spots")
    c7.add_argument("--ckpt", type=Path, required=True)
    c7.add_argument("--out", type=Path, required=True)
    c7.add_argument("--steps", type=int, default=2500)
    c7.add_argument("--batch", type=int, default=96)
    c7.add_argument("--lr", type=float, default=6e-4)
    c7.add_argument("--kd-start", type=float, default=1.0)
    c7.add_argument("--kd-end", type=float, default=0.10)
    c7.add_argument("--long-every", type=int, default=3)
    c7.add_argument("--seed", type=int, default=1)

    s8 = sub.add_parser("step8-neurosleep", help="Fase B: Continual NeuroSleep Step 8 (Variables, Linear Algebra & Multi-Hop Deduction)")
    s8.add_argument("--ckpt", type=Path, required=True)
    s8.add_argument("--out", type=Path, required=True)
    s8.add_argument("--steps", type=int, default=4000)
    s8.add_argument("--batch", type=int, default=96)
    s8.add_argument("--lr", type=float, default=8e-4)
    s8.add_argument("--kd-start", type=float, default=1.2)
    s8.add_argument("--kd-end", type=float, default=0.12)
    s8.add_argument("--long-every", type=int, default=3)
    s8.add_argument("--seed", type=int, default=1)

    s9 = sub.add_parser("step9-neurosleep", help="Continual NeuroSleep Step 9 (Sorting, Recursive GCD & Subroutine Composition)")
    s9.add_argument("--ckpt", type=Path, required=True)
    s9.add_argument("--out", type=Path, required=True)
    s9.add_argument("--steps", type=int, default=4500)
    s9.add_argument("--batch", type=int, default=96)
    s9.add_argument("--lr", type=float, default=8e-4)
    s9.add_argument("--kd-start", type=float, default=1.2)
    s9.add_argument("--kd-end", type=float, default=0.12)
    s9.add_argument("--long-every", type=int, default=3)
    s9.add_argument("--seed", type=int, default=1)

    s10 = sub.add_parser("step10-neurosleep", help="Strada 1: O(N) anti-shortcut logic, Horn clauses, 2-sided algebra, hybrid GCD + Adaptive Replay")
    s10.add_argument("--ckpt", type=Path, required=True)
    s10.add_argument("--out", type=Path, required=True)
    s10.add_argument("--steps", type=int, default=3800)
    s10.add_argument("--batch", type=int, default=96)
    s10.add_argument("--lr", type=float, default=7e-4)
    s10.add_argument("--kd-start", type=float, default=1.1)
    s10.add_argument("--kd-end", type=float, default=0.10)
    s10.add_argument("--long-every", type=int, default=3)
    s10.add_argument("--adapt-every", type=int, default=600)
    s10.add_argument("--seed", type=int, default=1)

    v5c = sub.add_parser("v5-curriculum", help="Strada 2: Clean 2-stage Prefix-Pointer v5 (~3.6M, 3x Dual-Bookmark) + Adaptive NeuroSleep on all 37 tasks")
    v5c.add_argument("--out", type=Path, required=True)
    v5c.add_argument("--stage1-ckpt", type=Path, default=None, help="Skip Stage 1 by loading an existing Stage 1 checkpoint")
    v5c.add_argument("--resume-stage2", type=Path, default=None, help="Resume Stage 2 from a saved stage2_latest.pt checkpoint")
    v5c.add_argument("--save-every", type=int, default=500)
    v5c.add_argument("--stage1-steps", type=int, default=6500)
    v5c.add_argument("--stage2-steps", type=int, default=5500)
    v5c.add_argument("--batch", type=int, default=96)
    v5c.add_argument("--lr", type=float, default=9e-4)
    v5c.add_argument("--long-every", type=int, default=3)
    v5c.add_argument("--adapt-every", type=int, default=750)
    v5c.add_argument("--seed", type=int, default=1)

    dv5 = sub.add_parser("distill-v4-to-v5", help="Cross-architecture NeuroSleep distillation: v4 Step 10 Teacher -> Prefix-Pointer v5 (3.60M) Student")
    dv5.add_argument("--teacher", type=Path, required=True)
    dv5.add_argument("--student", type=Path, default=None, help="Optional warm v5 student checkpoint")
    dv5.add_argument("--out", type=Path, required=True)
    dv5.add_argument("--steps", type=int, default=6000)
    dv5.add_argument("--batch", type=int, default=96)
    dv5.add_argument("--lr", type=float, default=7e-4)
    dv5.add_argument("--kd-start", type=float, default=1.0)
    dv5.add_argument("--kd-end", type=float, default=0.15)
    dv5.add_argument("--long-every", type=int, default=3)
    dv5.add_argument("--adapt-every", type=int, default=750)
    dv5.add_argument("--save-every", type=int, default=1000)
    dv5.add_argument("--seed", type=int, default=1)

    v5g = sub.add_parser("v5-grokking-3stage", help="Parte 1: 3-stage Grokking (wd=0.04 + Grokfast-EMA) on Prefix-Pointer v5 (3.60M, 37 tasks)")
    v5g.add_argument("--out", type=Path, required=True)
    v5g.add_argument("--stageA-steps", type=int, default=6500)
    v5g.add_argument("--stageB-steps", type=int, default=5000)
    v5g.add_argument("--stageC-steps", type=int, default=5500)
    v5g.add_argument("--batch", type=int, default=96)
    v5g.add_argument("--lr", type=float, default=8e-4)
    v5g.add_argument("--wd", type=float, default=0.04)
    v5g.add_argument("--grok-alpha", type=float, default=0.98)
    v5g.add_argument("--grok-lamb", type=float, default=0.35)
    v5g.add_argument("--adapt-every", type=int, default=1200)
    v5g.add_argument("--save-every", type=int, default=1000)
    v5g.add_argument("--seed", type=int, default=1)

    v5p = sub.add_parser("v5-polish", help="Focused mini-polish / repair13 on under-converged primitives while KD-protecting mastered tasks")
    v5p.add_argument("--ckpt", type=Path, required=True)
    v5p.add_argument("--out", type=Path, required=True)
    v5p.add_argument("--preset", choices=("polish", "repair13"), default="polish")
    v5p.add_argument("--steps", type=int, default=2600)
    v5p.add_argument("--batch", type=int, default=96)
    v5p.add_argument("--lr", type=float, default=4.5e-4)
    v5p.add_argument("--wd", type=float, default=0.04)
    v5p.add_argument("--kd-start", type=float, default=1.1)
    v5p.add_argument("--kd-end", type=float, default=0.25)
    v5p.add_argument("--adapt-every", type=int, default=1300)
    v5p.add_argument("--save-every", type=int, default=1000)
    v5p.add_argument("--seed", type=int, default=1)

    v5u = sub.add_parser("v5-consolidate-all48", help="Unified All-48 balanced ground-truth consolidation (zero KD tug-of-war, gentle wd=0.015)")
    v5u.add_argument("--ckpt", type=Path, required=True)
    v5u.add_argument("--out", type=Path, required=True)
    v5u.add_argument("--steps", type=int, default=6000)
    v5u.add_argument("--batch", type=int, default=96)
    v5u.add_argument("--lr", type=float, default=4e-4)
    v5u.add_argument("--wd", type=float, default=0.015)
    v5u.add_argument("--long-every", type=int, default=4)
    v5u.add_argument("--adapt-every", type=int, default=1000)
    v5u.add_argument("--save-every", type=int, default=1000)
    v5u.add_argument("--seed", type=int, default=1)

    for snum, shekp, def_steps in (
        (11, "Gradino 11: Decimals, Fractions (via mcd), Powers, Sqrt, Modulo + Grokfast NeuroSleep", 4500),
        (12, "Gradino 12: Nested Arithmetic O(N), Linear Inequalities, 2x2 Systems + Grokfast NeuroSleep", 4500),
        (13, "Gradino 13: Modus Tollens, Contradiction, Mini-SAT/DPLL Backtracking, Tautology + Grokfast NeuroSleep", 5000),
        (14, "Gradino 14: FOL Quantifiers (ogni/esiste), Set Comprehension (filtra), Categorical Syllogisms", 4500),
    ):
        sp = sub.add_parser(f"step{snum}-neurosleep", help=shekp)
        sp.add_argument("--ckpt", type=Path, required=True)
        sp.add_argument("--out", type=Path, required=True)
        sp.add_argument("--steps", type=int, default=def_steps)
        sp.add_argument("--batch", type=int, default=96)
        sp.add_argument("--lr", type=float, default=6e-4)
        sp.add_argument("--wd", type=float, default=0.04)
        sp.add_argument("--grok-alpha", type=float, default=0.98)
        sp.add_argument("--grok-lamb", type=float, default=0.0)
        sp.add_argument("--adapt-every", type=int, default=1200)
        sp.add_argument("--save-every", type=int, default=1000)
        sp.add_argument("--seed", type=int, default=1)

    rm = sub.add_parser("v5-full-roadmap", help="Full resumable roadmap: Parte 1 (v5 3-stage Grokking) -> Gradino 11 -> 12 -> 13")
    rm.add_argument("--out", type=Path, required=True)
    rm.add_argument("--stageA-steps", type=int, default=6500)
    rm.add_argument("--stageB-steps", type=int, default=5000)
    rm.add_argument("--stageC-steps", type=int, default=5500)
    rm.add_argument("--step11-steps", type=int, default=4500)
    rm.add_argument("--step12-steps", type=int, default=4500)
    rm.add_argument("--step13-steps", type=int, default=5000)
    rm.add_argument("--batch", type=int, default=96)
    rm.add_argument("--lr", type=float, default=8e-4)
    rm.add_argument("--wd", type=float, default=0.04)
    rm.add_argument("--seed", type=int, default=1)

    v6p = sub.add_parser("v6-full-pipeline", help="Prefix-Pointer v6 (~7.6M, RMSNorm+QK-Norm+4xDualBookmark) 5-stage Generalization Pipeline (all 51 tasks & 51 laws)")
    v6p.add_argument("--out", type=Path, required=True)
    v6p.add_argument("--stage1-steps", type=int, default=5000)
    v6p.add_argument("--stage2-steps", type=int, default=4500)
    v6p.add_argument("--stage3-steps", type=int, default=6500)
    v6p.add_argument("--stage4-steps", type=int, default=5000)
    v6p.add_argument("--stage5-steps", type=int, default=6000)
    v6p.add_argument("--batch", type=int, default=96)
    v6p.add_argument("--lr", type=float, default=7e-4)
    v6p.add_argument("--long-every", type=int, default=3)
    v6p.add_argument("--adapt-every", type=int, default=1000)
    v6p.add_argument("--save-every", type=int, default=1000)
    v6p.add_argument("--stop-after-stage", type=int, default=None)
    v6p.add_argument("--seed", type=int, default=1)

    v6b = sub.add_parser("v6-stage5b-recovery", help="Targeted Stage 5b OOD + Generalized-Algebra recovery on Prefix-Pointer v6 (all 51 tasks, zero KD)")
    v6b.add_argument("--ckpt", type=Path, required=True)
    v6b.add_argument("--out", type=Path, required=True)
    v6b.add_argument("--steps", type=int, default=3000)
    v6b.add_argument("--batch", type=int, default=96)
    v6b.add_argument("--lr", type=float, default=2.5e-4)
    v6b.add_argument("--wd", type=float, default=0.020)
    v6b.add_argument("--long-every", type=int, default=4)
    v6b.add_argument("--adapt-every", type=int, default=750)
    v6b.add_argument("--save-every", type=int, default=1000)
    v6b.add_argument("--seed", type=int, default=2)

    v7p = sub.add_parser("v7-full-pipeline", help="Prefix-Pointer v7 (~8.05M, Hybrid QK-Norm, 61 cross-domain tasks & 56 untaught laws)")
    v7p.add_argument("--out", type=Path, required=True)
    v7p.add_argument("--stage1-steps", type=int, default=6000)
    v7p.add_argument("--stage2-steps", type=int, default=4500)
    v7p.add_argument("--stage3-steps", type=int, default=6500)
    v7p.add_argument("--stage4-steps", type=int, default=7000)
    v7p.add_argument("--stage5-steps", type=int, default=6500)
    v7p.add_argument("--batch", type=int, default=96)
    v7p.add_argument("--lr", type=float, default=7.5e-4)
    v7p.add_argument("--long-every", type=int, default=3)
    v7p.add_argument("--adapt-every", type=int, default=1000)
    v7p.add_argument("--save-every", type=int, default=1000)
    v7p.add_argument("--stop-after-stage", type=int, default=None)
    v7p.add_argument("--seed", type=int, default=1)

    v8p = sub.add_parser("v8-full-pipeline", help="Recurrent-Concept Pointer v8 (Looped Core + ACT + Sparse MoE + JEPA + NeuroSleep 2.0 Fisher/GenSleep)")
    v8p.add_argument("--out", type=Path, required=True)
    v8p.add_argument("--stage1-steps", type=int, default=6000)
    v8p.add_argument("--stage2-steps", type=int, default=4500)
    v8p.add_argument("--stage3-steps", type=int, default=6500)
    v8p.add_argument("--stage4-steps", type=int, default=7000)
    v8p.add_argument("--stage5-steps", type=int, default=6500)
    v8p.add_argument("--batch", type=int, default=96)
    v8p.add_argument("--lr", type=float, default=7.0e-4)
    v8p.add_argument("--core-loops", type=int, default=2)
    v8p.add_argument("--moe-experts", type=int, default=8)
    v8p.add_argument("--moe-top-k", type=int, default=2)
    v8p.add_argument("--moe-expert-dim", type=int, default=320)
    v8p.add_argument("--moe-weight", type=float, default=0.01)
    v8p.add_argument("--ponder-weight", type=float, default=0.001)
    v8p.add_argument("--jepa-weight", type=float, default=0.05)
    v8p.add_argument("--ewc-weight", type=float, default=0.02)
    v8p.add_argument("--sleep-mode", choices=("external", "hybrid", "verified_generative"), default="hybrid")
    v8p.add_argument("--compress-prob", type=float, default=0.0)
    v8p.add_argument("--long-every", type=int, default=3)
    v8p.add_argument("--adapt-every", type=int, default=1000)
    v8p.add_argument("--save-every", type=int, default=1000)
    v8p.add_argument("--stop-after-stage", type=int, default=None)
    v8p.add_argument("--seed", type=int, default=1)

    rlp = sub.add_parser("rl-grpo", help="Verifiable GRPO RL (DeepSeek-R1-Zero style) for autonomous strategy discovery on any v7/v8 checkpoint")
    rlp.add_argument("--ckpt", type=Path, required=True)
    rlp.add_argument("--out", type=Path, required=True)
    rlp.add_argument("--steps", type=int, default=400)
    rlp.add_argument("--prompts-per-step", type=int, default=6)
    rlp.add_argument("--group-size", type=int, default=4)
    rlp.add_argument("--lr", type=float, default=6e-5)
    rlp.add_argument("--kl-beta", type=float, default=0.04)
    rlp.add_argument("--temperature", type=float, default=0.8)
    rlp.add_argument("--parsimony-bonus", type=float, default=0.12)
    rlp.add_argument("--preset", choices=("hard", "frontier", "all"), default="hard")
    rlp.add_argument("--eval-every", type=int, default=100)
    rlp.add_argument("--exam-n", type=int, default=16)
    rlp.add_argument("--no-final-exam", action="store_true")
    rlp.add_argument("--seed", type=int, default=1)

    cep = sub.add_parser("concept-eval", help="Evaluate held-out JEPA cross-representation Concept Alignment on any v7/v8 checkpoint")
    cep.add_argument("--ckpt", type=Path, required=True)
    cep.add_argument("--out", type=Path, default=None)
    cep.add_argument("--n-per-bridge", type=int, default=64)
    cep.add_argument("--seed", type=int, default=777)

    # --- NeuroSleep v9: Dual-Stream Concept World Model (Next-Concept Prediction) ---
    v9d = sub.add_parser("v9-prepare-data", help="Generate zero-leakage Italian conceptual JSONL corpus + Hybrid BPE tokenizer + starter human_ood.jsonl")
    v9d.add_argument("--out", type=Path, default=Path("data_v9"))
    v9d.add_argument("--train-clusters", type=int, default=16000)
    v9d.add_argument("--test-clusters", type=int, default=1500)
    v9d.add_argument("--train-chains", type=int, default=16000)
    v9d.add_argument("--test-chains", type=int, default=1500)
    v9d.add_argument("--overwrite-human", action="store_true")
    v9d.add_argument("--seed", type=int, default=9001)

    v9e = sub.add_parser("v9-train-encoder", help="Phase 9.1: Train ConceptEncoder E_theta (InfoNCE + VICReg + EMA Target)")
    v9e.add_argument("--data", type=Path, default=Path("data_v9"))
    v9e.add_argument("--out", type=Path, default=Path("runs/v9_concept_wm/seed-1"))
    v9e.add_argument("--steps", type=int, default=2500)
    v9e.add_argument("--batch", type=int, default=64)
    v9e.add_argument("--lr", type=float, default=6e-4)
    v9e.add_argument("--seed", type=int, default=1)

    v9c = sub.add_parser("v9-train-core", help="Phase 9.2: Train PredictiveConceptCore W_theta (100% pure Next-Concept Flow-Matching + Slot Memory)")
    v9c.add_argument("--data", type=Path, default=Path("data_v9"))
    v9c.add_argument("--enc", type=Path, default=Path("runs/v9_concept_wm/seed-1/encoder.pt"))
    v9c.add_argument("--out", type=Path, default=Path("runs/v9_concept_wm/seed-1"))
    v9c.add_argument("--steps", type=int, default=3500)
    v9c.add_argument("--batch", type=int, default=64)
    v9c.add_argument("--lr", type=float, default=5e-4)
    v9c.add_argument("--seed", type=int, default=1)

    v9dec = sub.add_parser("v9-train-decoder", help="Phase 9.3: Train outer ConceptDecoder D_theta and evaluate end-to-end concept reasoning")
    v9dec.add_argument("--data", type=Path, default=Path("data_v9"))
    v9dec.add_argument("--enc", type=Path, default=Path("runs/v9_concept_wm/seed-1/encoder.pt"))
    v9dec.add_argument("--core", type=Path, default=Path("runs/v9_concept_wm/seed-1/core.pt"))
    v9dec.add_argument("--out", type=Path, default=Path("runs/v9_concept_wm/seed-1"))
    v9dec.add_argument("--steps", type=int, default=2500)
    v9dec.add_argument("--batch", type=int, default=64)
    v9dec.add_argument("--lr", type=float, default=4e-4)
    v9dec.add_argument("--noise", type=float, default=0.03)
    v9dec.add_argument("--seed", type=int, default=1)

    v9br = sub.add_parser("v9-train-bridge", help="Phase 9.4: Train 100% dense DensePointerBridge precision co-processor & eval Dual-Stream E2E")
    v9br.add_argument("--data", type=Path, default=Path("data_v9"))
    v9br.add_argument("--wm", type=Path, default=Path("runs/v9_concept_wm/seed-1/world_model.pt"))
    v9br.add_argument("--out", type=Path, default=Path("runs/v9_concept_wm/seed-1"))
    v9br.add_argument("--steps", type=int, default=2500)
    v9br.add_argument("--batch", type=int, default=64)
    v9br.add_argument("--lr", type=float, default=6e-4)
    v9br.add_argument("--seed", type=int, default=1)

    args = p.parse_args()

    if args.cmd == "ablate":
        summary = {}
        for name in args.presets:
            mcfg, tcfg = ABLATION_PRESETS[name]
            rep = train_joint(
                args.out / name, mcfg, tcfg,
                steps=args.steps, batch_size=args.batch, lr=args.lr, seed=args.seed,
            )
            summary[name] = dict(params=rep["params"], seconds=rep["train_seconds"], **rep["exam"]["summary"])
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("\n=== ABLATION SUMMARY ===", flush=True)
        for name, row in summary.items():
            print(f"{name:24s} | params={row['params']//1000:4d}k | seen={row['seen_mean']:.3f} | "
                  f"5+5={row['somma_seen_max_both']:.3f} 6+6={row['somma_ood_p1_both']:.3f} "
                  f"12+12={row['somma_12d_both']:.3f} 20+20={row['somma_20d_both']:.3f} | "
                  f"next20={row['next_20d']:.3f} pv20={row['pv_20d']:.3f} "
                  f"cnt40={row['count_21_40']:.3f} laws={row['laws_mean']:.3f} "
                  f"probe={row['probe_same_op_r2']:.2f}", flush=True)

    elif args.cmd == "joint":
        mcfg, tcfg = ABLATION_PRESETS[args.preset]
        summary = {}
        for s in args.seeds:
            rep = train_joint(
                args.out / f"seed-{s}", mcfg, tcfg,
                steps=args.steps, batch_size=args.batch, lr=args.lr, seed=s,
            )
            summary[f"seed-{s}"] = rep["exam"]["summary"]
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    elif args.cmd == "neurosleep":
        mcfg, tcfg = ABLATION_PRESETS[args.preset]
        train_neurosleep(
            args.out, mcfg, tcfg,
            stage_steps=tuple(args.stage_steps),
            batch_size=args.batch, lr=args.lr, seed=args.seed,
        )

    elif args.cmd == "base8":
        run_base8_transfer(args.ckpt, args.out, steps=args.steps, seed=args.seed)

    elif args.cmd == "exam":
        import torch
        from neurosleep.exam import full_exam
        from neurosleep.train import load_checkpoint
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, tcfg, _ = load_checkpoint(args.ckpt, device=dev)
        rep = full_exam(model, tcfg, dev, n_seen=args.cases, n_ood=args.cases)
        out_path = args.out or (args.ckpt.parent / "exam_20d.json")
        out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep["summary"], indent=2), flush=True)

    elif args.cmd == "step4-neurosleep":
        train_continual_step4(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step5-neurosleep":
        train_continual_step5(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step6-neurosleep":
        train_continual_step6(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step7-neurosleep":
        train_continual_step7(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "consolidate-step7":
        train_consolidate_step7(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step8-neurosleep":
        train_continual_step8(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step9-neurosleep":
        train_continual_step9(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every, seed=args.seed,
        )

    elif args.cmd == "step10-neurosleep":
        train_continual_step10(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end, long_every=args.long_every,
            adapt_every=args.adapt_every, seed=args.seed,
        )

    elif args.cmd == "v5-curriculum":
        train_v5_curriculum(
            args.out, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            batch_size=args.batch, lr=args.lr, long_every=args.long_every,
            adapt_every=args.adapt_every, seed=args.seed,
            stage1_ckpt=args.stage1_ckpt, resume_stage2=args.resume_stage2,
            save_every=args.save_every,
        )

    elif args.cmd == "distill-v4-to-v5":
        train_distill_v4_to_v5(
            args.teacher, args.out, student_ckpt=args.student,
            steps=args.steps, batch_size=args.batch, lr=args.lr,
            kd_start=args.kd_start, kd_end=args.kd_end,
            long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, seed=args.seed,
        )

    elif args.cmd == "v5-grokking-3stage":
        train_v5_grokking_3stage(
            args.out, stageA_steps=args.stageA_steps, stageB_steps=args.stageB_steps,
            stageC_steps=args.stageC_steps, batch_size=args.batch, lr=args.lr, wd=args.wd,
            grok_alpha=args.grok_alpha, grok_lamb=args.grok_lamb,
            adapt_every=args.adapt_every, save_every=args.save_every, seed=args.seed,
        )

    elif args.cmd == "v5-polish":
        train_v5_polish(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            wd=args.wd, kd_start=args.kd_start, kd_end=args.kd_end,
            adapt_every=args.adapt_every, save_every=args.save_every, seed=args.seed,
            preset=args.preset,
        )

    elif args.cmd == "v5-consolidate-all48":
        train_v5_consolidate_all48(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            wd=args.wd, long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, seed=args.seed,
        )

    elif args.cmd in ("step11-neurosleep", "step12-neurosleep", "step13-neurosleep", "step14-neurosleep"):
        snum = int(args.cmd.split("-")[0].replace("step", ""))
        train_continual_step_advanced(
            snum, args.ckpt, args.out, steps=args.steps, batch_size=args.batch,
            lr=args.lr, wd=args.wd, grok_alpha=args.grok_alpha, grok_lamb=args.grok_lamb,
            adapt_every=args.adapt_every, save_every=args.save_every, seed=args.seed,
        )

    elif args.cmd == "v5-full-roadmap":
        run_v5_full_roadmap(
            args.out, stageA_steps=args.stageA_steps, stageB_steps=args.stageB_steps,
            stageC_steps=args.stageC_steps, step11_steps=args.step11_steps,
            step12_steps=args.step12_steps, step13_steps=args.step13_steps,
            batch_size=args.batch, lr=args.lr, wd=args.wd, seed=args.seed,
        )

    elif args.cmd == "v6-full-pipeline":
        train_v6_full_pipeline(
            args.out, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            stage3_steps=args.stage3_steps, stage4_steps=args.stage4_steps,
            stage5_steps=args.stage5_steps, batch_size=args.batch, lr=args.lr,
            long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, stop_after_stage=args.stop_after_stage,
            seed=args.seed,
        )

    elif args.cmd == "v6-stage5b-recovery":
        train_v6_stage5b_recovery(
            args.ckpt, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr,
            wd=args.wd, long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, seed=args.seed,
        )

    elif args.cmd == "v7-full-pipeline":
        train_v7_full_pipeline(
            args.out, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            stage3_steps=args.stage3_steps, stage4_steps=args.stage4_steps,
            stage5_steps=args.stage5_steps, batch_size=args.batch, lr=args.lr,
            long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, stop_after_stage=args.stop_after_stage,
            seed=args.seed,
        )

    elif args.cmd == "v8-full-pipeline":
        train_v8_full_pipeline(
            args.out, stage1_steps=args.stage1_steps, stage2_steps=args.stage2_steps,
            stage3_steps=args.stage3_steps, stage4_steps=args.stage4_steps,
            stage5_steps=args.stage5_steps, batch_size=args.batch, lr=args.lr,
            core_loops=args.core_loops, moe_experts=args.moe_experts,
            moe_top_k=args.moe_top_k, moe_expert_dim=args.moe_expert_dim,
            moe_weight=args.moe_weight, ponder_weight=args.ponder_weight,
            jepa_weight=args.jepa_weight, ewc_weight=args.ewc_weight,
            sleep_mode=args.sleep_mode, stage5_compress_prob=args.compress_prob,
            long_every=args.long_every, adapt_every=args.adapt_every,
            save_every=args.save_every, stop_after_stage=args.stop_after_stage,
            seed=args.seed,
        )

    elif args.cmd == "rl-grpo":
        train_grpo_rl(
            args.ckpt, args.out, steps=args.steps,
            prompts_per_step=args.prompts_per_step, group_size=args.group_size,
            lr=args.lr, kl_beta=args.kl_beta, temperature=args.temperature,
            parsimony_bonus=args.parsimony_bonus, preset=args.preset,
            eval_every=args.eval_every, run_final_exam=not args.no_final_exam,
            exam_n=args.exam_n, seed=args.seed,
        )

    elif args.cmd == "concept-eval":
        import torch
        from neurosleep.train import load_checkpoint
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        model, _, _ = load_checkpoint(args.ckpt, device=dev)
        rep = evaluate_concept_alignment(model, dev, n_per_bridge=args.n_per_bridge, seed=args.seed)
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(json.dumps(rep, indent=2), flush=True)

    elif args.cmd == "v9-prepare-data":
        rep = generate_v9_corpus(
            args.out,
            n_train_clusters=args.train_clusters,
            n_test_clusters=args.test_clusters,
            n_train_chains=args.train_chains,
            n_test_chains=args.test_chains,
            seed=args.seed,
            overwrite_human=args.overwrite_human,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)

    elif args.cmd == "v9-train-encoder":
        train_v9_encoder(
            args.data, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr, seed=args.seed,
        )

    elif args.cmd == "v9-train-core":
        train_v9_core(
            args.data, args.enc, args.out, steps=args.steps, batch_size=args.batch, lr=args.lr, seed=args.seed,
        )

    elif args.cmd == "v9-train-decoder":
        train_v9_decoder(
            args.data, args.enc, args.core, args.out, steps=args.steps,
            batch_size=args.batch, lr=args.lr, concept_noise_std=args.noise, seed=args.seed,
        )

    elif args.cmd == "v9-train-bridge":
        train_v9_pointer_bridge(
            args.data, args.wm, args.out, steps=args.steps,
            batch_size=args.batch, lr=args.lr, seed=args.seed,
        )


if __name__ == "__main__":
    main()
