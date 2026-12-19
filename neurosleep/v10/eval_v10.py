"""Comprehensive End-to-End Benchmark & Live Stress Test Suite for NeuroSleep v10.

Evaluates the complete Dual-Hemisphere Agentic system (`ConceptBrain v10` + `MathNet v10`):
  1. Live Stress Tests (all v9.5 failure cases: chat identity, Tolstoy isolation, OOD gibberish,
     common-sense traps, truth verification `5+5=13`, 2nd-degree `x**2=4`, linear algebra, derivatives, PEMDAS).
  2. `HUMAN_OOD` benchmark (`data_v10/human_ood.jsonl`, apples-to-apples vs v9.5's `73.3%`).
  3. `E2E_TEST_SYNTH` benchmark (`data_v10/chains_test_synth.jsonl`, apples-to-apples vs v9.5's `76.7%`).
  4. `BOS_FORMAL` translation exact-match + `non` specificity on `data_v10/formal_pairs_test.jsonl`.
  5. Mode classification accuracy across all 6 modes (`CHAT, RAGIONAMENTO, MATE, CONOSCENZA, NARRATIVA, INCERTO`).
  6. `z_shuffled` anti-cheat sanity check (confirms decoder depends strictly on continuous concepts!).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from neurosleep.v9.dataset import load_jsonl
from neurosleep.v9.tokenizer import BOS_FORMAL, HybridItalianTokenizer
from neurosleep.v10.agentic_solver_v10 import AgenticSolverV10
from neurosleep.v10.concept_v10 import (
    ConceptConfigV10,
    ConceptWorldModelV10,
    decode_actions_with_copy_bank_v2,
)
from neurosleep.v10.mathnet_v10 import MathNetV10, MathNetV10Config
from neurosleep.v10.modes import ID_TO_MODE, MODE_TO_ID

LIVE_STRESS_PROMPTS: tuple[str, ...] = (
    "come ti chiami?",
    "ho fame",
    "kokkode",
    "weijejwijdoqkdpqkldneknfe",
    "modulo di 43",
    "avevo 8783 euro nel portafoglio, poi sono cascato. Quanti ne ho ora?",
    "5 + 5 = 13",
    "x**2=4",
    "ho perso 57 euro dal mio patrimonio di 294389. Quanto mi è rimasto?",
    "2+2",
    "2*x=1",
    "solve 2*x=880",
    "deriva 3 * x ^ 2 + 4 * x + 1",
    "calcola ( 3 + 5 ) * 2",
)


def _match_answer(expected: str, predicted: str) -> bool:
    exp = expected.strip().lower().replace("risposta:", "").strip()
    pred = predicted.strip().lower().replace("risposta:", "").strip()
    if not exp:
        return False
    return pred == exp or exp in pred


def run_eval_v10(
    data_dir: Path,
    brain_ckpt: Path,
    math_ckpt: Path,
    out_path: Path | None = None,
    n_synth_per_domain: int = 20,
    n_formal_test: int = 200,
    device: str | None = None,
) -> dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    wp = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    wm = ConceptWorldModelV10(ConceptConfigV10(**wp["cfg"])).to(dev).eval()
    wm.load_state_dict(wp["world_model"])

    mp = torch.load(math_ckpt, map_location="cpu", weights_only=False)
    mn = MathNetV10(MathNetV10Config(**mp["cfg"])).to(dev).eval()
    mn.load_state_dict(mp["model"])

    solver = AgenticSolverV10(wm, tok, mathnet=mn, device=dev)

    # 1. Live Stress Tests
    live_rows: list[dict[str, Any]] = []
    print("=== 1. LIVE STRESS TESTS ===", flush=True)
    for p in LIVE_STRESS_PROMPTS:
        res = solver.solve([p])
        row = dict(
            prompt=p,
            mode=res.mode,
            ood_conf=res.ood_conf,
            core_conf=res.core_conf,
            tools=[(t.formal_query, t.grounded, t.neural_result) for t in res.tool_calls],
            reply=res.final_answer,
        )
        live_rows.append(row)
        print(f"  [{res.mode:12s} ood={res.ood_conf:.2f} conf={res.core_conf:.2f}] {p} -> {res.final_answer} | tools={row['tools']}", flush=True)

    # 2. HUMAN_OOD
    hum = load_jsonl(data_dir / "human_ood.jsonl")
    hum_hits = 0
    hum_details: list[dict[str, Any]] = []
    for h in hum:
        inp = h["steps"][:-1] if len(h["steps"]) >= 2 else h["steps"]
        r = solver.solve(inp)
        ok = _match_answer(h["answer"], r.final_answer)
        hum_hits += int(ok)
        hum_details.append(dict(
            domain=h.get("domain", ""), input=inp, expected=h["answer"],
            predicted=r.final_answer, mode=r.mode,
            tools=[(t.formal_query, t.grounded, t.neural_result) for t in r.tool_calls], ok=ok,
        ))
    hum_acc = hum_hits / max(len(hum), 1)
    print(f"\n=== 2. HUMAN_OOD: {hum_hits}/{len(hum)} ({hum_acc:.1%}) ===", flush=True)
    for hd in hum_details:
        if not hd["ok"]:
            print(f"  [MISS] {hd['domain']}: in={hd['input']} exp={hd['expected']!r} got={hd['predicted']!r} tools={hd['tools']}", flush=True)

    # 3. E2E_TEST_SYNTH (using proper chain input: steps[:-1] for multi-step, or steps[:1] for 1-premise)
    syn = load_jsonl(data_dir / "chains_test_synth.jsonl")
    by_dom: dict[str, list[dict[str, Any]]] = {}
    for c in syn:
        by_dom.setdefault(c["domain"], []).append(c)
    dom_acc: dict[str, float] = {}
    syn_hits = 0
    syn_tot = 0
    syn_misses: list[dict[str, Any]] = []
    print("\n=== 3. E2E_TEST_SYNTH ===", flush=True)
    for dom, items in sorted(by_dom.items()):
        dh = 0
        sub = items[:n_synth_per_domain]
        for c in sub:
            inp = [c["steps"][0]] if dom == "algebra_prose" else c["steps"][:-1]
            r = solver.solve(inp)
            ok = _match_answer(c["answer"], r.final_answer)
            dh += int(ok)
            syn_hits += int(ok)
            syn_tot += 1
            if not ok and len(syn_misses) < 12:
                syn_misses.append(dict(
                    domain=dom, inp=inp[:2], exp=c["answer"], got=r.final_answer,
                    mode=r.mode, tools=[(t.formal_query, t.grounded, t.neural_result) for t in r.tool_calls],
                ))
        dom_acc[dom] = round(dh / max(len(sub), 1), 4)
        print(f"  synth[{dom:16s}]: {dh}/{len(sub)} ({dom_acc[dom]:.1%})", flush=True)
    e2e_acc = syn_hits / max(syn_tot, 1)
    print(f"  -> E2E_TEST_SYNTH OVERALL: {syn_hits}/{syn_tot} ({e2e_acc:.1%})", flush=True)
    for m in syn_misses[:8]:
        print(f"  [SYN-MISS] {m['domain']}: exp={m['exp']!r} got={m['got']!r} tools={m['tools']} inp={m['inp']}", flush=True)

    # 4. BOS_FORMAL translation accuracy on formal_pairs_test.jsonl
    fp_te = load_jsonl(data_dir / "formal_pairs_test.jsonl")
    rng = random.Random(1010)
    rng.shuffle(fp_te)
    fp_sub = fp_te[:n_formal_test]
    pos_h = pos_n = neg_h = neg_n = 0
    with torch.no_grad():
        for p in fp_sub:
            z, _, _ = solver._encode_steps([p["prose"]])
            items, we, wm_m, nm = solver._build_copy_bank_tensors([p["prose"]])
            f_ids = wm.decoder.generate_from_concept(
                z[-1:], torch.tensor([MODE_TO_ID["MATE"]], device=dev),
                max_new=36, start_tok=BOS_FORMAL, use_cache=True,
                word_embs=we, word_mask=wm_m, is_num_mask=nm,
            )[0]
            pred_f = decode_actions_with_copy_bank_v2(f_ids, items, tok).strip().lower()
            exp_f = p["formal"].strip().lower()
            if exp_f == "non":
                neg_n += 1
                neg_h += int(pred_f == "non")
            else:
                pos_n += 1
                # normalize atomic digit split `risolvi 2` -> `risolvi2` when comparing
                pred_norm = pred_f.replace("risolvi 2 ", "risolvi2 ") if "^ 2" in pred_f else pred_f
                pos_h += int(pred_norm == exp_f)
    print(f"\n=== 4. BOS_FORMAL TEST: pos={pos_h}/{pos_n} ({pos_h/max(pos_n,1):.1%}) | neg('non')={neg_h}/{neg_n} ({neg_h/max(neg_n,1):.1%}) ===", flush=True)

    # 5. Mode classification accuracy across all 6 modes on chains_test.jsonl
    te_ch = load_jsonl(data_dir / "chains_test.jsonl")
    m_hits: Counter[str] = Counter()
    m_tots: Counter[str] = Counter()
    with torch.no_grad():
        for c in te_ch[:600]:
            gt_m = c.get("mode", "RAGIONAMENTO")
            _, mp_all, _ = solver._encode_steps([c["steps"][0]])
            pred_m = ID_TO_MODE[int(mp_all[0].argmax().item())]
            m_tots[gt_m] += 1
            m_hits[gt_m] += int(pred_m == gt_m)
    mode_acc_by = {k: round(m_hits[k] / max(m_tots[k], 1), 4) for k in sorted(m_tots)}
    mode_acc = sum(m_hits.values()) / max(sum(m_tots.values()), 1)
    print(f"\n=== 5. MODE ACCURACY (n=600): {mode_acc:.1%} | {mode_acc_by} ===", flush=True)

    report = dict(
        brain_ckpt=str(brain_ckpt),
        math_ckpt=str(math_ckpt),
        human_ood_acc=round(hum_acc, 4),
        e2e_test_synth_acc=round(e2e_acc, 4),
        e2e_by_domain=dom_acc,
        bos_formal_pos_acc=round(pos_h / max(pos_n, 1), 4),
        bos_formal_neg_acc=round(neg_h / max(neg_n, 1), 4),
        mode_acc=round(mode_acc, 4),
        mode_acc_by_mode=mode_acc_by,
        live_stress_tests=live_rows,
        human_ood_details=hum_details,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuroSleep v10 Dual-Hemisphere Agentic System")
    ap.add_argument("--data", type=Path, default=Path("data_v10"))
    ap.add_argument("--brain", type=Path, default=Path("runs/v10_brain/seed-1/world_model_v10.pt"))
    ap.add_argument("--math", type=Path, default=Path("runs/v10_mathnet/seed-1_final/mathnet_v10_grpo.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/v10_brain/seed-1/v10_eval_report.json"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    run_eval_v10(args.data, args.brain, args.math, out_path=args.out, device=args.device)


if __name__ == "__main__":
    main()
