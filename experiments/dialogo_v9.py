"""Interactive CLI & Dual-Stream Evaluator for NeuroSleep v9 (Concept Brain + Pretrained v7/v8 MathNet).

Examples:
  # Interactive chat in Italian (separate multi-step premises with "|")
  python -m experiments.dialogo_v9

  # One-shot query
  python -m experiments.dialogo_v9 --ask "Premessa 1: tutti i falchi sono rapaci. | Premessa 2: tutti i rapaci sono uccelli. | Premessa 3: nessun uccelli è tra i pesci."

  # Run strict held-out Dual-Stream benchmark on chains_test + human_ood
  python -m experiments.dialogo_v9 --benchmark --out runs/v9_concept_wm/seed-1_v92/dual_stream_v7_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from neurosleep.v9.dual_stream import (
    DEFAULT_MATH_CKPT,
    DEFAULT_V9_CKPT,
    DEFAULT_V9_DATA,
    DualStreamWorldModel,
    evaluate_dual_stream,
)


def _print_result(query: str, res) -> None:
    print("\n" + "=" * 72)
    print(f"INPUT: {query}")
    print("-" * 72)
    print(f"[Brain v9 (100% token-free)] thoughts={res.thought_steps} | cycles={res.core_cycles} | conf={res.concept_conf:.3f}")
    for i, th in enumerate(res.thought_verbalizations, start=1):
        print(f"   pensiero {i}: {th}")
    if res.used_coprocessor:
        src = f" [{res.formal_source}]" if getattr(res, "formal_source", None) else ""
        print(f"[Co-Processor v7/v8{src}] query='{res.formal_query}' -> final='{res.coprocessor_final}'")
        if res.coprocessor_work:
            print(f"   CoT neurale: {res.coprocessor_work}")
    print(f"--> RISPOSTA FINALE: {res.final_answer}")
    print("=" * 72)


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v9 Dual-Stream Interactive CLI & Evaluator")
    ap.add_argument("--v9-ckpt", type=Path, default=DEFAULT_V9_CKPT)
    ap.add_argument("--data", type=Path, default=DEFAULT_V9_DATA)
    ap.add_argument("--math-ckpt", type=Path, default=DEFAULT_MATH_CKPT)
    ap.add_argument("--no-coprocessor", action="store_true", help="Disable v7/v8 neural precision co-processor")
    ap.add_argument("--one-step", action="store_true", help="Run 1 concept step instead of autonomous think_until_answer")
    ap.add_argument("--ask", type=str, default=None, help="Run a single query (use '|' to separate premise sentences)")
    ap.add_argument("--benchmark", action="store_true", help="Run strict held-out benchmark on test + human_ood")
    ap.add_argument("--max-test", type=int, default=120)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    math_p = None if args.no_coprocessor else args.math_ckpt
    solver = DualStreamWorldModel(v9_ckpt=args.v9_ckpt, data_dir=args.data, math_ckpt=math_p)
    print(f"[NeuroSleep v9 Dual-Stream] device={solver.device} | v9={args.v9_ckpt.name} | "
          f"math_coproc={Path(solver.math_ckpt_path).parents[1].name + '/' + Path(solver.math_ckpt_path).parent.name if solver.math_ckpt_path else 'OFF'}",
          flush=True)

    if args.benchmark:
        rep = evaluate_dual_stream(solver, data_dir=args.data, max_test=args.max_test, out_json=args.out)
        print(json.dumps({
            "mode": rep["mode"],
            "n_test": rep["n_test"],
            "e2e_dual_stream_test_acc": rep["e2e_dual_stream_test_acc"],
            "e2e_dual_stream_by_domain": rep["e2e_dual_stream_by_domain"],
            "e2e_dual_stream_auto_test_acc": rep["e2e_dual_stream_auto_test_acc"],
            "e2e_dual_stream_auto_by_domain": rep["e2e_dual_stream_auto_by_domain"],
            "coprocessor_calls_test": rep["coprocessor_calls_test"],
            "e2e_dual_stream_human_1step_acc": rep["e2e_dual_stream_human_1step_acc"],
            "e2e_dual_stream_human_auto_acc": rep["e2e_dual_stream_human_auto_acc"],
            "free_prose_test_math_acc": rep.get("free_prose_test_math_acc", 0.0),
            "free_prose_human_math_acc": rep.get("free_prose_human_math_acc", 0.0),
            "eval_seconds": rep["eval_seconds"],
        }, indent=2, ensure_ascii=False), flush=True)
        return

    if args.ask is not None:
        steps = [p.strip() for p in args.ask.split("|") if p.strip()]
        res = solver.solve(steps, autonomous=not args.one_step, use_coprocessor=not args.no_coprocessor)
        _print_result(args.ask, res)
        return

    print("\nScrivi un problema in italiano (separa più frasi con '|', oppure 'esci' per chiudere).")
    print("Esempio 1: Premessa 1: tutti i falchi sono rapaci. | Premessa 2: tutti i rapaci sono uccelli. | Premessa 3: nessun uccelli è tra i pesci.")
    print("Esempio 2: Meccanismo: grandina causa rami spezzati. | Meccanismo: rami spezzati causa blackout. | Stato iniziale: grandina. | Intervento esterno: forziamo che i rami restano intatti.")
    print("Esempio 3: risolvi 5 * x - 29 = 51   (oppure somma 987654321098 123456789012)\n")
    while True:
        try:
            line = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nArrivederci!")
            break
        if not line:
            continue
        if line.lower() in ("esci", "quit", "exit", "q"):
            break
        steps = [p.strip() for p in line.split("|") if p.strip()]
        res = solver.solve(steps, autonomous=not args.one_step, use_coprocessor=not args.no_coprocessor)
        _print_result(line, res)


if __name__ == "__main__":
    main()
