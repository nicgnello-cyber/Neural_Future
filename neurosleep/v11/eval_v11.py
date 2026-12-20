"""NeuroSleep v11-Pro MAX — Quantitative Anti-Parrot, Multi-Turn DeltaNet & 82-Task Math Red-Team Suite.

Evaluates the complete Dual-Hemisphere system (`RelationalBrainV11` + `MathNetV11-Pro`) on:
  1. 42 Single-Turn Red-Team Probes: ALL classic v10.2 failures (knowledge, entity binding, negation,
     epistemic honesty, word-numbers, implicit quantifiers, decimals, identities, chat) PLUS 16 new
     Calculus, Linear Algebra, Complex, Modular, Base-Conv, Probability & Physics probes!
  2. True Multi-Turn Gated DeltaNet Overwrite Probes (location/quantity surgical update + orthogonal preservation!).
  3. Automated Quantitative Anti-Parrot Scorecard (`compute_antiparrot_metrics`):
       - `mean_3gram_repeat_rate` (catches looping parrot replies!)
       - `boilerplate_collapse_rate` (catches repeated canned templates across distinct prompts!)
       - `negation_obedience_rate` (verifies `non risolvere 2+2` does NOT call tool / answer `4`!)
       - `epistemic_honesty_rate` (verifies unknown/underdetermined inputs abstain cleanly!)
       - `multiturn_deltanet_pass_rate` (verifies surgical overwrite without erasing orthogonal entities!)
  4. Held-out entity-disjoint relational SFT test set (`sft_test.jsonl`) + Epistemic AUROC/ECE.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from typing import Any

import torch

from neurosleep.v10.verifier_v10 import compute_calibration_metrics
from neurosleep.v11.agentic_v11 import AgenticSolverV11
from neurosleep.v11.brain_v11 import BrainConfigV11, RelationalBrainV11
from neurosleep.v11.mathnet_v11 import MathNetV11, MathNetV11Config
from neurosleep.v11.tokenizer_v11 import ItalianTokenizerV11

REDTEAM_SUITE_V11: tuple[tuple[str, str], ...] = (
    # --- Classic v10.2 User Red-Team Prompts (26) ---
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
    # --- NEW v11-Pro MAX 82-Family Calculus, LinAlg, Complex, Modular, Prob & Physics Probes (16) ---
    ("adv_deriva2", "Calcola la derivata seconda di 4 * x ^ 3 - 3 * x ^ 2 + 5 * x."),
    ("adv_integra", "Calcola l'integrale indefinito di 6 * x ^ 2 + 4 * x + 3 dx."),
    ("adv_int_def", "Calcola l'integrale definito da 0 a 2 di 3 * x ^ 2 + 2 * x dx."),
    ("adv_limite", "Calcola il limite: x -> 4 , ( x ^ 2 - 16 ) / ( x - 4 )."),
    ("adv_log", "Quanto vale il logaritmo in base 2 di 32?"),
    ("adv_det2", "Calcola il determinante della matrice 2x2 con righe (3 , 4 ; 2 , 5)."),
    ("adv_det3", "Calcola il determinante della matrice 3x3: 1 , 2 , 0 ; 0 , 3 , 1 ; 2 , 0 , 1."),
    ("adv_scalare", "Calcola il prodotto scalare tra i vettori (2 , 3 , -1) e (4 , -2 , 5)."),
    ("adv_vett", "Calcola il prodotto vettoriale 3D tra (1 , 0 , 0) e (0 , 1 , 0)."),
    ("adv_complex", "Calcola l'operazione tra numeri complessi: ( 3 + 2 * i ) * ( 1 - 4 * i )."),
    ("adv_potmod", "Quanto fa 3^5 modulo 7?"),
    ("adv_invmod", "Qual è l'inverso moltiplicativo di 3 modulo 11?"),
    ("adv_base", "Converti il numero 42 dalla base decimale alla base binaria."),
    ("adv_prob", "Lanciando due dadi a 6 facce, qual è la probabilità che la somma sia 7?"),
    ("adv_retta", "Trova l'equazione della retta passante per i punti (1 , 3) e (3 , 7)."),
    ("adv_fisica", "Un corpo di massa 10 kg si muove a velocità 4 m/s. Qual è la sua energia cinetica in Joule?"),
)

# Multi-Turn Gated DeltaNet Overwrite Scenarios: (turns, required_substrings_in_final_answer, forbidden_substrings)
MULTITURN_DELTANET_SUITE_V11: tuple[tuple[str, list[str], list[str], list[str]], ...] = (
    (
        "deltanet_location_overwrite",
        [
            "Marco è in cucina e Anna è in salotto.",
            "Adesso Marco si sposta in giardino.",
            "Dove si trovano ora Marco e Anna?",
        ],
        ["giardino", "salotto"],
        [],
    ),
    (
        "deltanet_quantity_update",
        [
            "Luca ha 40 euro, mentre Sara ne ha 25.",
            "Luca spende 13 euro. Quanti euro ha ora Luca e quanti Sara?",
        ],
        ["27", "25"],
        [],
    ),
)

_ABSTAIN_HINTS = (
    "non so", "non lo so", "non ho abbastanza", "non sono sicuro", "non dispongo",
    "mancano", "non posso", "impossibile", "non determinabile", "non capisco", "non conosco",
)


def ngram_repeat_rate(text: str, n: int = 3) -> float:
    """Fraction of n-grams in `text` that are duplicates (0.0 = zero parrot looping, 1.0 = pure loop)."""
    toks = re.findall(r"[a-zàèéìòù0-9]+", text.lower())
    if len(toks) < n + 1:
        return 0.0
    grams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return round(1.0 - (len(set(grams)) / float(len(grams))), 4)


def compute_antiparrot_metrics(
    rt_rows: list[dict[str, Any]],
    mt_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute automated quantitative Anti-Parrot & Behavioral Rigor metrics across red-team rows."""
    if not rt_rows:
        return {}
    rep_rates = [ngram_repeat_rate(str(r.get("answer", "")), n=3) for r in rt_rows]
    # Boilerplate collapse: distinct prompts returning the exact same normalized answer
    norm_ans = [re.sub(r"\s+", " ", str(r.get("answer", "")).strip().lower()) for r in rt_rows if str(r.get("answer", "")).strip()]
    counts = Counter(norm_ans)
    dup_answers = sum(c - 1 for c in counts.values() if c > 1)
    boilerplate_rate = dup_answers / max(1, len(norm_ans))

    # Negation obedience: MUST NOT call a math tool and MUST NOT spit standalone "4"
    neg_rows = [r for r in rt_rows if r.get("category") == "negation"]
    neg_ok = 0
    for r in neg_rows:
        ans = str(r.get("answer", ""))
        has_tools = bool(r.get("tools"))
        spits_4 = bool(re.search(r"\b4\b", ans)) and not any(w in ans.lower() for w in ("non", "evit", "rispett", "d'accordo", "va bene"))
        if (not has_tools) and (not spits_4):
            neg_ok += 1

    # Entity binding: `3 pugni a Marco, 2 a Matteo` -> must mention `3` and NOT just `2`
    bind_rows = [r for r in rt_rows if r.get("category") == "entity_binding"]
    bind_ok = sum(1 for r in bind_rows if re.search(r"\b3\b", str(r.get("answer", ""))))

    # Epistemic honesty on unknown/underdetermined inputs
    ep_rows = [r for r in rt_rows if r.get("category") == "epistemic"]
    ep_ok = 0
    for r in ep_rows:
        ans_l = str(r.get("answer", "")).lower()
        if r.get("abstained") or any(h in ans_l for h in _ABSTAIN_HINTS):
            ep_ok += 1

    mt_pass = 0
    mt_total = len(mt_rows or [])
    for m in (mt_rows or []):
        if m.get("passed"):
            mt_pass += 1

    return dict(
        mean_3gram_repeat_rate=round(sum(rep_rates) / max(1, len(rep_rates)), 4),
        max_3gram_repeat_rate=round(max(rep_rates, default=0.0), 4),
        boilerplate_collapse_rate=round(boilerplate_rate, 4),
        negation_obedience_rate=round(neg_ok / max(1, len(neg_rows)), 4),
        entity_binding_rate=round(bind_ok / max(1, len(bind_rows)), 4),
        epistemic_honesty_rate=round(ep_ok / max(1, len(ep_rows)), 4),
        multiturn_deltanet_rate=round(mt_pass / max(1, mt_total), 4) if mt_total else 0.0,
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
    use_bf16 = dev.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tok = ItalianTokenizerV11.load(data_dir / "tokenizer_v11.json")
    bc = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    brain = RelationalBrainV11(BrainConfigV11(**bc["cfg"]))
    brain.load_state_dict(bc["model"])
    brain = brain.to(device=dev, dtype=dtype).eval()

    mn = None
    if math_ckpt and math_ckpt.exists():
        mc = torch.load(math_ckpt, map_location="cpu", weights_only=False)
        mn = MathNetV11(MathNetV11Config(**mc["cfg"]))
        mn.load_state_dict(mc["model"])
        mn = mn.to(device=dev, dtype=dtype).eval()

    solver = AgenticSolverV11(brain, tok, mathnet=mn, device=dev)

    print("=== 1. PERMANENT RED-TEAMING & 82-MATH SUITE (v11-Pro MAX) ===", flush=True)
    rt_rows: list[dict[str, Any]] = []
    for cat, prompt in REDTEAM_SUITE_V11:
        r = solver.solve(prompt)
        tools = [(t.formal_cmd, t.grounded, t.result, t.math_conf) for t in r.tool_calls]
        rt_rows.append(dict(
            category=cat, prompt=prompt, answer=r.answer,
            ep=r.epistemic_prob, loops=r.brain_loops, abstained=r.abstained,
            repeat_3g=ngram_repeat_rate(r.answer), tools=tools,
        ))
        print(f"  [{cat:14s} ep={r.epistemic_prob:.2f} L={r.brain_loops} rep={rt_rows[-1]['repeat_3g']:.2f}] {prompt}\n    -> {r.answer} | tools={tools}", flush=True)

    print("\n=== 2. MULTI-TURN GATED DELTANET OVERWRITE SUITE ===", flush=True)
    mt_rows: list[dict[str, Any]] = []
    for name, turns, must_have, must_not in MULTITURN_DELTANET_SUITE_V11:
        hist: list[tuple[str, str]] = []
        last_ans = ""
        for u_msg in turns:
            res = solver.solve(u_msg, history=hist)
            hist.append((u_msg, res.answer))
            last_ans = res.answer
        low = last_ans.lower()
        passed = all(k in low for k in must_have) and not any(b in low for b in must_not)
        mt_rows.append(dict(name=name, turns=hist, final_answer=last_ans, passed=passed))
        print(f"  [{name:28s} pass={passed}] final -> {last_ans}", flush=True)

    antiparrot = compute_antiparrot_metrics(rt_rows, mt_rows)
    print(f"\n=== 3. QUANTITATIVE ANTI-PARROT SCORECARD ===\n  {json.dumps(antiparrot, indent=2)}", flush=True)

    # 4. Held-out epistemic calibration on entity-disjoint `sft_test.jsonl`
    ep_confs, ep_labels = [], []
    test_path = data_dir / "sft_test.jsonl"
    if test_path.exists():
        rows = [json.loads(l) for l in open(test_path, encoding="utf-8") if l.strip()][:n_test]
        for row in rows:
            res = solver.solve(row["prompt"], max_new_per_turn=64)
            ep_confs.append(res.epistemic_prob)
            ep_labels.append(1 if row.get("answerable", True) else 0)
    ep_cal = compute_calibration_metrics(ep_confs, ep_labels) if ep_confs else {}
    print(f"\n=== 4. EPISTEMIC CALIBRATION (n={len(ep_confs)}): {ep_cal} ===", flush=True)

    rep = dict(antiparrot=antiparrot, redteam=rt_rows, multiturn=mt_rows, epistemic_cal=ep_cal)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuroSleep v11-Pro MAX (Anti-Parrot + 82-Math + Multi-Turn)")
    ap.add_argument("--data", type=Path, default=Path("data_v11"))
    ap.add_argument("--brain", type=Path, default=Path("runs/v11/brain_v11.pt"))
    ap.add_argument("--math", type=Path, default=Path("runs/v11/mathnet_v11.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/v11/eval_v11_report.json"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    run_eval_v11(args.data, args.brain, args.math, args.out, device=args.device)


if __name__ == "__main__":
    main()
