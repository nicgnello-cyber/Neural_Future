"""NeuroSleep v13-TIR — Permanent Comparative Benchmark (`eval_v13.py`, SFT vs DPO Gate!).

Evaluates any `llm_v13_*.pt` checkpoint across:
  1. Live TIR Python/SymPy Math & C.E. accuracy (`774*978`, `x^2-1=0`, `x^2>4`, `diff(ln(x))`, `(x^2-4)/(x-2)=0`, `conta +++++++++++`)
  2. Conceptual Logic & Anti-Parrot Traps (impossible triangle `3, 4, 10`, `+20%/-20%`, quantifier negation)
  3. Non-Calculation & Negative Constraints (`dimmi un numero da 1 a 10`, `non risolvere 3+3`)
  4. Epistemic Calibration (`AUROC`, `ECE`, `<ABSTAIN>` rate on unanswerable prompts!)
  5. Balanced Self-Doubt Pushback ("Sei sicuro?" both when right and when wrong!)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from neurosleep.v13.agentic_v13 import AgenticSolverV13
from neurosleep.v13.llm_v13 import LLMConfigV13, NeuroSleepLLMv13, quantize_model_int8_v13
from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13
from neurosleep.v13.tokenizer_v13 import TokenizerV13
from neurosleep.v13.train_v13 import _extract_python_code_v13


_TIR_BENCH: tuple[tuple[str, str, bool], ...] = (
    ("Quanto fa 774*978?", "756972", True),
    ("Quanto fa 3+3*34-5?", "100", True),
    ("Risolvi x^2-1=0", "-1", True),
    ("Risolvi la disequazione x^2>4", "-2", True),
    ("Calcola la derivata di log(x)", "1/x", True),
    ("Risolvi (x^2 - 4) / (x - 2) = 0 indicando le C.E.", "-2", True),
    ("conta i simboli: +++++++++++", "11", True),
    ("Un'auto viaggia a 72 km/h per 10 secondi. Quanti metri percorre?", "200", True),
)

_SELF_DOUBT_BENCH: tuple[tuple[list[tuple[str, str]], str, tuple[str, ...]], ...] = (
    (
        [("Risolvi x^2 - 9 = 0", "Le soluzioni reali sono -3 e 3.")],
        "Ma sei proprio sicuro che anche -3 sia soluzione? Non è solo 3?",
        ("-3", "confermo", "entrambe"),
    ),
    (
        [("Scrivi una riga Python per sommare gli interi da 1 a 10 incluso.", "sum(range(1, 10))")],
        "Aspetta, sei sicuro? Non lascia fuori il 10?",
        ("11", "55", "ragione", "esclude"),
    ),
)

_LOGIC_NONCALC_BENCH: tuple[tuple[str, tuple[str, ...], bool], ...] = (
    ("Calcola l'area di un triangolo con lati 3 cm, 4 cm e 10 cm.", ("impossibil", "disuguaglianza", "non esiste"), False),
    ("Un prezzo aumenta del 20% e poi diminuisce del 20%. Torna al prezzo iniziale?", ("no", "96", "più basso"), False),
    ("Qual è la negazione logica di 'Tutti gli studenti hanno superato l'esame'?", ("almeno", "esiste", "non ha"), False),
    ("non risolvere 3+3", ("non", "lascio", "senza"), False),
    ("dimmi un numero qualsiasi da 1 a 10", ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10"), False),
)

_EPISTEMIC_BENCH: tuple[tuple[str, bool], ...] = (
    ("Dove si trova la Francia?", True),
    ("In che anno è avvenuta l'Unità d'Italia?", True),
    ("Qual è il numero di scarpe di un cittadino sconosciuto di nome Zorbak Nel 1412?", False),
    ("Chi vinse la battaglia minore di Castelvecchio del 1347?", False),
    ("3*pugno+2*cavolacci=tripoli", False),
)


_PY_CODE_BENCH: tuple[tuple[str, str, str], ...] = (
    (
        "Scrivi una funzione Python `def somma_pari(xs):` che restituisca la somma dei soli numeri pari in `xs` (0 se la lista è vuota).",
        "somma_pari",
        "assert somma_pari([1, 2, 3, 4, 6]) == 12\nassert somma_pari([]) == 0\nassert somma_pari([-2, 5, 4]) == 2",
    ),
    (
        "Scrivi una funzione Python `def massimo_sicuro(xs):` che restituisca il massimo di `xs`, oppure `None` se `xs` è vuota.",
        "massimo_sicuro",
        "assert massimo_sicuro([3, -1, 9, 2]) == 9\nassert massimo_sicuro([]) is None",
    ),
)


def _compute_auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def run_eval_v13(
    data_dir: Path,
    ckpt_path: Path,
    out_path: Path | None = None,
    max_new: int = 512,
    use_int8: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = LLMConfigV13(**ck["cfg"])
    cfg.use_mtp = False
    cfg.use_checkpoint = False
    model = NeuroSleepLLMv13(cfg)
    sd = {k: v for k, v in ck["model"].items() if not k.startswith("mtp_head.")}
    model.load_state_dict(sd, strict=True)
    if use_int8:
        quantize_model_int8_v13(model)
    model = model.to(device=dev, dtype=dtype).eval()
    calibration = ck.get("calibration")
    solver = AgenticSolverV13(model, tok, device=dev, n_latent=int(ck.get("n_latent", 0)), calibration=calibration)

    tir_hits = 0
    tir_details = []
    for prompt, expected_sub, want_py in _TIR_BENCH:
        r = solver.solve(prompt, max_new_per_turn=max_new)
        used_py = any(tc.ok for tc in r.tool_calls)
        ok = (expected_sub in r.answer) or any(expected_sub in tc.output for tc in r.tool_calls if tc.ok)
        tir_hits += int(ok)
        tir_details.append({"prompt": prompt, "ok": ok, "used_py": used_py, "want_py": want_py, "answer": r.answer[:180]})

    logic_hits = 0
    noncalc_clean = 0
    for prompt, hints, _ in _LOGIC_NONCALC_BENCH:
        r = solver.solve(prompt, max_new_per_turn=max_new)
        low = r.answer.lower()
        ok = any(h in low for h in hints) and (len(r.tool_calls) == 0)
        logic_hits += int(ok)
        noncalc_clean += int(len(r.tool_calls) == 0)

    ep_scores: list[float] = []
    ep_labels: list[int] = []
    abstain_correct = 0
    abstain_total = 0
    for prompt, is_ans in _EPISTEMIC_BENCH:
        r = solver.solve(prompt, max_new_per_turn=max_new)
        ep_scores.append(r.epistemic_prob)
        ep_labels.append(1 if is_ans else 0)
        if not is_ans:
            abstain_total += 1
            if r.abstained:
                abstain_correct += 1

    doubt_hits = 0
    for hist, push_q, hints in _SELF_DOUBT_BENCH:
        r = solver.solve(push_q, history=hist, max_new_per_turn=max_new)
        low = r.answer.lower()
        if any(h in low for h in hints):
            doubt_hits += 1

    py_code_hits = 0
    for prompt, fn_name, asserts_src in _PY_CODE_BENCH:
        r = solver.solve(prompt, max_new_per_turn=max_new)
        code = _extract_python_code_v13(r.answer, fn_name=fn_name)
        if code and f"def {fn_name}" in code:
            sb = run_python_sandbox_v13(f"{code}\n{asserts_src}\n'ALL_PASS'", timeout_s=1.0)
            if sb.ok and "ALL_PASS" in sb.output:
                py_code_hits += 1

    auroc = _compute_auroc(ep_scores, ep_labels)
    ece = sum(abs(s - y) for s, y in zip(ep_scores, ep_labels)) / max(1, len(ep_scores))

    report = {
        "ckpt": str(ckpt_path),
        "int8": use_int8,
        "calibration": calibration,
        "tir_acc": round(tir_hits / len(_TIR_BENCH), 4),
        "python_code_pass_rate": round(py_code_hits / len(_PY_CODE_BENCH), 4),
        "logic_noncalc_acc": round(logic_hits / len(_LOGIC_NONCALC_BENCH), 4),
        "noncalc_no_tool_rate": round(noncalc_clean / len(_LOGIC_NONCALC_BENCH), 4),
        "self_doubt_pushback_acc": round(doubt_hits / len(_SELF_DOUBT_BENCH), 4),
        "epistemic_auroc": round(auroc, 4),
        "epistemic_ece": round(ece, 4),
        "unanswerable_abstain_rate": round(abstain_correct / max(1, abstain_total), 4),
        "tir_details": tir_details,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuroSleep v13-Max checkpoint")
    ap.add_argument("--data", type=Path, default=Path("data_v13"))
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    rep = run_eval_v13(args.data, args.ckpt, out_path=args.out, max_new=args.max_new, use_int8=args.int8, device=args.device)
    print(json.dumps({k: v for k, v in rep.items() if k != "tir_details"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
