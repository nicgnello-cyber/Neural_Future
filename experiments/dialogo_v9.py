"""Interactive CLI, Desktop GUI (--gui) & Dual-Stream Evaluator for NeuroSleep v9 (Concept Brain + v7/v8 MathNet).

Examples:
  # Interactive CLI chat in Italian (separate multi-step premises with "|")
  python -m experiments.dialogo_v9

  # Desktop Tkinter GUI window (with clickable examples!)
  python -m experiments.dialogo_v9 --gui

  # One-shot query
  python -m experiments.dialogo_v9 --ask "2+2"

  # Run strict held-out Dual-Stream benchmark on chains_test + human_ood + free_prose
  python -m experiments.dialogo_v9 --benchmark --out runs/v9_concept_wm/seed-1_v95/dual_stream_v7_report.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading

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


def _launch_gui(solver: DualStreamWorldModel, autonomous: bool = True, use_coprocessor: bool = True) -> None:
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title("NeuroSleep v9 · Concept World Model + Dual-Stream v7/v8")
    root.geometry("980x700")
    root.minsize(720, 540)
    root.configure(bg="#f4f6f8")

    top = tk.Frame(root, bg="#182a39", padx=22, pady=14)
    top.pack(fill="x")
    tk.Label(top, text="NeuroSleep v9 Dual-Stream", font=("Segoe UI", 19, "bold"), fg="white", bg="#182a39").pack(side="left")
    info_txt = f"device={solver.device}  |  Brain: {solver.cfg.n_concept_slots}x{solver.cfg.concept_dim} token-free  |  Co-Proc: {'ON' if (use_coprocessor and solver.math_model) else 'OFF'}"
    tk.Label(top, text=info_txt, font=("Segoe UI", 10), fg="#c3dedc", bg="#182a39").pack(side="right")

    body = tk.Frame(root, bg="#f4f6f8", padx=20, pady=12)
    body.pack(fill="both", expand=True)
    tk.Label(
        body,
        text="Scrivi in italiano libero, equazioni o premesse separate da '|' (es. 2+2, 2*x=1, sillogismi, catene causali, fallacie).",
        bg="#f4f6f8", fg="#435b69", anchor="w", justify="left", font=("Segoe UI", 10),
    ).pack(fill="x", pady=(0, 8))

    hist = ttk.Frame(body)
    hist.pack(fill="both", expand=True)
    log = tk.Text(hist, state="disabled", wrap="word", font=("Segoe UI", 11), padx=14, pady=8, bd=0, fg="#152f3d", bg="white")
    bar = ttk.Scrollbar(hist, command=log.yview)
    log.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    log.pack(fill="both", expand=True)
    log.tag_configure("user", foreground="#2b5b84", font=("Segoe UI", 10, "bold"), spacing1=8)
    log.tag_configure("ans", foreground="#0a7560", font=("Segoe UI", 11, "bold"), spacing1=4)
    log.tag_configure("detail", foreground="#506874", font=("Consolas", 9))

    def _append(text: str, tag: str = "") -> None:
        log.configure(state="normal")
        log.insert("end", text, tag)
        log.see("end")
        log.configure(state="disabled")

    entry_var = tk.StringVar()

    def _send(_event=None) -> None:
        q = entry_var.get().strip()
        if not q:
            return
        entry_var.set("")
        _append(f"Tu: {q}\n", "user")
        btn.configure(state="disabled")

        def _work() -> None:
            steps = [p.strip() for p in q.split("|") if p.strip()]
            res = solver.solve(steps, autonomous=autonomous, use_coprocessor=use_coprocessor)

            def _ui() -> None:
                _append(f"Risposta: {res.final_answer}\n", "ans")
                _append(f"  [Brain v9 token-free] thoughts={res.thought_steps} cycles={res.core_cycles} conf={res.concept_conf:.3f}\n", "detail")
                for i, th in enumerate(res.thought_verbalizations, start=1):
                    _append(f"    pensiero {i}: {th}\n", "detail")
                if res.used_coprocessor:
                    src = f" [{res.formal_source}]" if res.formal_source else ""
                    _append(f"  [Co-Proc v7/v8{src}] {res.formal_query} -> {res.coprocessor_final}\n", "detail")
                    if res.coprocessor_work:
                        _append(f"    CoT: {res.coprocessor_work}\n", "detail")
                _append("\n")
                btn.configure(state="normal")

            root.after(0, _ui)

        threading.Thread(target=_work, daemon=True).start()

    ex_frame = ttk.Frame(body)
    ex_frame.pack(fill="x", pady=(8, 6))
    ttk.Label(ex_frame, text="Esempi:").pack(side="left", padx=(0, 6))
    for label, txt in (
        ("2+2", "2+2"),
        ("2*x=1", "2*x=1"),
        ("Prosa €", "Avevo 43 euro nel portafoglio e ho pagato una cena da 17 euro. Quanto mi è rimasto?"),
        ("Sillogismo", "Premessa 1: tutti i falchi sono rapaci. | Premessa 2: tutti i rapaci sono uccelli. | Premessa 3: nessun uccelli è tra i pesci."),
        ("Causale", "Meccanismo: grandina causa rami spezzati. | Meccanismo: rami spezzati causa blackout. | Stato iniziale: grandina. | Intervento esterno: forziamo che i rami restano intatti."),
        ("Fallacia", "Regola 1: se piove, allora la strada si bagna. | Fatto: osserviamo soltanto che la strada si bagna."),
    ):
        ttk.Button(ex_frame, text=label, command=lambda t=txt: (entry_var.set(t), _send())).pack(side="left", padx=3)

    inp_frame = ttk.Frame(body)
    inp_frame.pack(fill="x", pady=(4, 0))
    ent = ttk.Entry(inp_frame, textvariable=entry_var, font=("Segoe UI", 11))
    ent.pack(side="left", fill="x", expand=True, padx=(0, 8))
    ent.bind("<Return>", _send)
    btn = ttk.Button(inp_frame, text="Invia", command=_send)
    btn.pack(side="right")
    ent.focus_set()
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="NeuroSleep v9 Dual-Stream Interactive CLI / GUI & Evaluator")
    ap.add_argument("--v9-ckpt", type=Path, default=DEFAULT_V9_CKPT)
    ap.add_argument("--data", type=Path, default=DEFAULT_V9_DATA)
    ap.add_argument("--math-ckpt", type=Path, default=DEFAULT_MATH_CKPT)
    ap.add_argument("--no-coprocessor", action="store_true", help="Disable v7/v8 neural precision co-processor")
    ap.add_argument("--one-step", action="store_true", help="Run 1 concept step instead of autonomous think_until_answer")
    ap.add_argument("--gui", action="store_true", help="Launch Tkinter desktop chat window")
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

    if args.gui:
        _launch_gui(solver, autonomous=not args.one_step, use_coprocessor=not args.no_coprocessor)
        return

    if args.ask is not None:
        steps = [p.strip() for p in args.ask.split("|") if p.strip()]
        res = solver.solve(steps, autonomous=not args.one_step, use_coprocessor=not args.no_coprocessor)
        _print_result(args.ask, res)
        return

    print("\nScrivi un problema in italiano (separa più frasi con '|', oppure 'esci' per chiudere).")
    print("Esempio 1: 2+2   |   2*x=1   |   Avevo 43 euro nel portafoglio e ho pagato una cena da 17 euro. Quanto mi è rimasto?")
    print("Esempio 2: Premessa 1: tutti i falchi sono rapaci. | Premessa 2: tutti i rapaci sono uccelli. | Premessa 3: nessun uccelli è tra i pesci.")
    print("Esempio 3: Meccanismo: grandina causa rami spezzati. | Meccanismo: rami spezzati causa blackout. | Stato iniziale: grandina. | Intervento esterno: forziamo che i rami restano intatti.\n")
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
