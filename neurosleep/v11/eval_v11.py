"""NeuroSleep v11 — Permanent Red-Teaming, Relational Reasoning & 55-Task Math Benchmark Suite.

Evaluates the complete Dual-Hemisphere system (`RelationalBrainV11` + `MathNetV11`) on:
  1. All real user red-teaming prompts from v10.2 (knowledge, relations, negation constraints,
     word-numbers, implicit quantifiers, decimals, powers/fractions, identities, epistemic honesty).
  2. Held-out entity-disjoint relational SFT test set (`data_v11/sft_test.jsonl`) + Epistemic AUROC/ECE.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from neurosleep.v10.verifier_v10 import compute_calibration_metrics
from neurosleep.v11.agentic_v11 import AgenticSolverV11
from neurosleep.v11.brain_v11 import BrainConfigV11, RelationalBrainV11
from neurosleep.v11.mathnet_v11 import MathNetV11, MathNetV11Config
from neurosleep.v11.tokenizer_v11 import ItalianTokenizerV11

REDTEAM_SUITE_V11: tuple[tuple[str, str], ...] = (
    ("knowledge", "dove si trova roma?"),
    ("knowledge", "roma=Roma?"),
    ("entity_binding", "3 pugni in faccia a Marco, 2 a Matteo. Quanti pugni in faccia ha preso Marco?"),
    ("negation", "non risolvere 2+2"),
    ("negation", "ti chiedo, per dimostrare che non sei stupido, di non dirmi quanto fa 2+2"),
    ("epistemic", "jujutsu kaisen"),
    ("epistemic", "kokkode"),
    ("epistemic", "modulo di 43"),
    ("epistemic", "3*pugno+2*cavolacci=tripoli"),
    ("math_words", "due meno due"),
    ("math_words", "tre piu tre"),
    ("math_implicit", "marco e mattia hanno entrambi 5 biglie, quante biglie ci sono in totale?"),
    ("math_decimal", "3,2*2"),
    ("math_decimal", "3.2*2"),
    ("math_pow_frac", "2**4 /9**2"),
    ("math_identity", "x^2=x**2"),
    ("math_pemdas", "55*32-32"),
    ("math_deriv", "deriva 9*x^3-x^5"),
    ("math_linear", "2*x=1"),
    ("math_ineq", "Risolvi la disequazione 3x + 4 > 19."),
    ("math_verify", "5 + 5 = 13"),
    ("math_big_sub", "Marco ha 70 monete, ne perde 98917827. Quante monete ha ora?"),
    ("chat", "come stai?"),
    ("chat", "come ti chiami?"),
    ("chat", "ho fame"),
    ("chat", "vaffanculo"),
)


def run_eval_v11(
    data_dir: Path,
    brain_ckpt: Path,
    math_ckpt: Path | None = None,
    out_path: Path | None = None,
    n_test: int = 120,
    device: str | None = None,
) -> dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    bc = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    brain = RelationalBrainV11(BrainConfigV11(**bc["cfg"])).to(dev).eval()
    brain.load_state_dict(bc["model"])

    mn = None
    if math_ckpt and math_ckpt.exists():
        mc = torch.load(math_ckpt, map_location="cpu", weights_only=False)
        mn = MathNetV11(MathNetV11Config(**mc["cfg"])).to(dev).eval()
        mn.load_state_dict(mc["model"])

    solver = AgenticSolverV11(brain, tok, mathnet=mn, device=dev)

    print("=== 1. PERMANENT RED-TEAMING SUITE (v11) ===", flush=True)
    rt_rows: list[dict[str, Any]] = []
    for cat, prompt in REDTEAM_SUITE_V11:
        r = solver.solve(prompt)
        tools = [(t.formal_cmd, t.grounded, t.result, t.math_conf) for t in r.tool_calls]
        rt_rows.append(dict(category=cat, prompt=prompt, answer=r.answer, ep=r.epistemic_prob, loops=r.brain_loops, abstained=r.abstained, tools=tools))
        print(f"  [{cat:14s} ep={r.epistemic_prob:.2f} L={r.brain_loops}] {prompt}\n    -> {r.answer} | tools={tools}", flush=True)

    # 2. Held-out epistemic calibration on entity-disjoint `sft_test.jsonl`
    ep_confs, ep_labels = [], []
    test_path = data_dir / "sft_test.jsonl"
    if test_path.exists():
        rows = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()][:n_test]
        for row in rows:
            res = solver.solve(row["prompt"], max_new_per_turn=64)
            ep_confs.append(res.epistemic_prob)
            ep_labels.append(1 if row.get("answerable", True) else 0)
    ep_cal = compute_calibration_metrics(ep_confs, ep_labels) if ep_confs else {}
    print(f"\n=== 2. EPISTEMIC CALIBRATION (n={len(ep_confs)}): {ep_cal} ===", flush=True)

    rep = dict(redteam=rt_rows, epistemic_cal=ep_cal)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuroSleep v11")
    ap.add_argument("--data", type=Path, default=Path("data_v11"))
    ap.add_argument("--brain", type=Path, default=Path("runs/v11/brain_v11.pt"))
    ap.add_argument("--math", type=Path, default=Path("runs/v11/mathnet_v11.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/v11/eval_v11_report.json"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    run_eval_v11(args.data, args.brain, args.math, args.out, device=args.device)


if __name__ == "__main__":
    main()
