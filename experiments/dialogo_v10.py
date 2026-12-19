"""Interactive Desktop GUI (--gui) & CLI for NeuroSleep v10 (ConceptBrain v10 + MathNet v10 + Wake Buffer).

Examples:
  # Desktop Tkinter GUI window (or double-click Avvia_NeuroSleep_v10.cmd!)
  python -m experiments.dialogo_v10 --gui

  # Interactive CLI chat in Italian
  python -m experiments.dialogo_v10

  # One-shot query
  python -m experiments.dialogo_v10 --ask "5 + 5 = 13"
"""
from __future__ import annotations

import argparse
from pathlib import Path
import threading

import torch

from neurosleep.v9.tokenizer import HybridItalianTokenizer
from neurosleep.v10.agentic_solver_v10 import AgenticSolverV10, AgenticV10Result
from neurosleep.v10.concept_v10 import ConceptConfigV10, ConceptWorldModelV10
from neurosleep.v10.mathnet_v10 import MathNetV10, MathNetV10Config
from neurosleep.v10.sleep_consolidation import EpisodicConceptBuffer

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_V10_DATA = PROJECT / "data_v10"
DEFAULT_V10_BRAIN = PROJECT / "runs" / "v10_brain" / "seed-1" / "world_model_v10.pt"
DEFAULT_V10_MATH_FULL52 = PROJECT / "runs" / "v10_mathnet" / "seed-1_full52" / "mathnet_v10.pt"
DEFAULT_V10_MATH_GRPO = PROJECT / "runs" / "v10_mathnet" / "seed-1_final" / "mathnet_v10_grpo.pt"
DEFAULT_WAKE_BUF = PROJECT / "runs" / "v10_brain" / "seed-1" / "wake_buffer.pt"


def load_v10_solver(
    data_dir: Path = DEFAULT_V10_DATA,
    brain_ckpt: Path = DEFAULT_V10_BRAIN,
    math_ckpt: Path | None = None,
    device: str | None = None,
) -> tuple[AgenticSolverV10, Path | None]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
    wp = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    wm = ConceptWorldModelV10(ConceptConfigV10(**wp["cfg"])).to(dev).eval()
    wm.load_state_dict(wp["world_model"])

    eff_math = math_ckpt
    if eff_math is None:
        eff_math = DEFAULT_V10_MATH_FULL52 if DEFAULT_V10_MATH_FULL52.exists() else DEFAULT_V10_MATH_GRPO
    mn = None
    if eff_math is not None and eff_math.exists():
        mp = torch.load(eff_math, map_location="cpu", weights_only=False)
        mn = MathNetV10(MathNetV10Config(**mp["cfg"])).to(dev).eval()
        mn.load_state_dict(mp["model"])
    else:
        eff_math = None

    wake = EpisodicConceptBuffer()
    if DEFAULT_WAKE_BUF.exists():
        try:
            wake.load(DEFAULT_WAKE_BUF)
        except Exception:
            pass
    solver = AgenticSolverV10(wm, tok, mathnet=mn, wake_buffer=wake, device=dev)
    return solver, eff_math


def _print_result(query: str, res: AgenticV10Result) -> None:
    print("\n" + "=" * 74)
    print(f"INPUT: {query}")
    print("-" * 74)
    print(f"[Brain v10 token-free] mode={res.mode} | ood={res.ood_conf:.3f} | conf={res.core_conf:.3f} | thoughts={res.n_thoughts}")
    for i, th in enumerate(res.thought_verbalizations, start=1):
        print(f"   pensiero {i}: {th}")
    for tc in res.tool_calls:
        status = "OK" if tc.grounded else f"BLOCCATO ({tc.grounding_reason})"
        print(f"[MathNet v10 DENSE] '{tc.formal_query}' [{status}] -> '{tc.neural_result}' (conf={tc.math_conf:.3f})")
        if tc.neural_work:
            print(f"   CoT neurale: {tc.neural_work}")
    print(f"--> RISPOSTA FINALE: {res.final_answer}")
    print("=" * 74)


def _launch_gui(solver: AgenticSolverV10, math_path: Path | None) -> None:
    import tkinter as tk
    from tkinter import simpledialog, ttk

    root = tk.Tk()
    root.title("NeuroSleep v10 · Dual-Hemisphere Concept Brain + MathNet v10")
    root.geometry("1020x730")
    root.minsize(740, 560)
    root.configure(bg="#f4f6f8")

    top = tk.Frame(root, bg="#142330", padx=22, pady=14)
    top.pack(fill="x")
    tk.Label(top, text="NeuroSleep v10", font=("Segoe UI", 20, "bold"), fg="white", bg="#142330").pack(side="left")
    math_tag = math_path.parent.name + "/" + math_path.name if math_path else "OFF"
    info_txt = f"device={solver.device}  |  Brain v10 (43.3M token-free)  |  MathNet v10 (13.3M dense: {math_tag})"
    tk.Label(top, text=info_txt, font=("Segoe UI", 9), fg="#bfe4e0", bg="#142330").pack(side="right")

    body = tk.Frame(root, bg="#f4f6f8", padx=20, pady=12)
    body.pack(fill="both", expand=True)
    tk.Label(
        body,
        text="Parla in italiano libero, fai conti/equazioni/derivate/verifiche (es. 5+5=13, x**2=4, deriva 3*x^2+4*x+1) o separa più premesse con '|'.",
        bg="#f4f6f8", fg="#435b69", anchor="w", justify="left", font=("Segoe UI", 10),
    ).pack(fill="x", pady=(0, 8))

    hist = ttk.Frame(body)
    hist.pack(fill="both", expand=True)
    log = tk.Text(hist, state="disabled", wrap="word", font=("Segoe UI", 11), padx=14, pady=8, bd=0, fg="#152f3d", bg="white")
    bar = ttk.Scrollbar(hist, command=log.yview)
    log.configure(yscrollcommand=bar.set)
    bar.pack(side="right", fill="y")
    log.pack(fill="both", expand=True)
    log.tag_configure("user", foreground="#24537c", font=("Segoe UI", 10, "bold"), spacing1=8)
    log.tag_configure("ans", foreground="#086e5a", font=("Segoe UI", 11, "bold"), spacing1=4)
    log.tag_configure("detail", foreground="#506874", font=("Consolas", 9))
    log.tag_configure("tool", foreground="#7a4c00", font=("Consolas", 9, "bold"))
    log.tag_configure("wake", foreground="#5e3a8c", font=("Segoe UI", 9, "italic"))

    def _append(text: str, tag: str = "") -> None:
        log.configure(state="normal")
        log.insert("end", text, tag)
        log.see("end")
        log.configure(state="disabled")

    last_ctx: dict[str, object] = {"steps": None, "mode": "CHAT"}
    entry_var = tk.StringVar()

    def _send(_event=None) -> None:
        q = entry_var.get().strip()
        if not q:
            return
        entry_var.set("")
        _append(f"Tu: {q}\n", "user")
        btn.configure(state="disabled")
        corr_btn.configure(state="disabled")

        def _work() -> None:
            steps = [p.strip() for p in q.split("|") if p.strip()]
            res = solver.solve(steps)

            def _ui() -> None:
                last_ctx["steps"] = steps
                last_ctx["mode"] = res.mode
                _append(f"Risposta: {res.final_answer}\n", "ans")
                _append(
                    f"  [Brain v10 token-free] mode={res.mode} ood={res.ood_conf:.3f} conf={res.core_conf:.3f} thoughts={res.n_thoughts}\n",
                    "detail",
                )
                for i, th in enumerate(res.thought_verbalizations, start=1):
                    _append(f"    pensiero {i}: {th}\n", "detail")
                for tc in res.tool_calls:
                    tag_st = "OK" if tc.grounded else f"BLOCCATO: {tc.grounding_reason}"
                    _append(
                        f"  [MathNet v10 DENSE] {tc.formal_query} [{tag_st}] -> {tc.neural_result} (conf={tc.math_conf:.3f})\n",
                        "tool",
                    )
                    if tc.neural_work:
                        _append(f"    CoT: {tc.neural_work}\n", "detail")
                _append("\n")
                btn.configure(state="normal")
                corr_btn.configure(state="normal")

            root.after(0, _ui)

        threading.Thread(target=_work, daemon=True).start()

    def _correct_last() -> None:
        steps = last_ctx.get("steps")
        if not steps:
            return
        corr = simpledialog.askstring("Correggi NeuroSleep (Wake Buffer)", "Qual era la risposta corretta?", parent=root)
        if corr and corr.strip():
            solver.record_user_correction(list(steps), corr.strip(), mode=str(last_ctx.get("mode", "CHAT")))
            DEFAULT_WAKE_BUF.parent.mkdir(parents=True, exist_ok=True)
            solver.wake_buffer.save(DEFAULT_WAKE_BUF)
            _append(f"  [Wake Buffer] Correzione salvata ({len(solver.wake_buffer)} episodi pronti per Sleep EWC!)\n\n", "wake")

    ex_frame = ttk.Frame(body)
    ex_frame.pack(fill="x", pady=(8, 6))
    ttk.Label(ex_frame, text="Esempi v10:").pack(side="left", padx=(0, 6))
    for label, txt in (
        ("Chi sei?", "come ti chiami?"),
        ("5+5=13", "5 + 5 = 13"),
        ("x²=4", "x**2=4"),
        ("2*x=1", "2*x=1"),
        ("Deriva", "deriva 3 * x ^ 2 + 4 * x + 1"),
        ("Trappola €", "avevo 8783 euro nel portafoglio, poi sono cascato. Quanti ne ho ora?"),
        ("OOD", "kokkode"),
        ("Sillogismo", "Premessa 1: tutti i falchi sono rapaci. | Premessa 2: tutti i rapaci sono uccelli. | Premessa 3: nessun uccelli è tra i pesci."),
    ):
        ttk.Button(ex_frame, text=label, command=lambda t=txt: (entry_var.set(t), _send())).pack(side="left", padx=2)

    corr_btn = ttk.Button(ex_frame, text="Correggi (Wake)", command=_correct_last, state="disabled")
    corr_btn.pack(side="right")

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
    ap = argparse.ArgumentParser(description="NeuroSleep v10 Dual-Hemisphere Interactive CLI / GUI")
    ap.add_argument("--data", type=Path, default=DEFAULT_V10_DATA)
    ap.add_argument("--brain", type=Path, default=DEFAULT_V10_BRAIN)
    ap.add_argument("--math", type=Path, default=None)
    ap.add_argument("--gui", action="store_true", help="Launch Tkinter desktop chat window")
    ap.add_argument("--ask", type=str, default=None, help="Run a single query (use '|' to separate premises)")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    solver, eff_math = load_v10_solver(args.data, args.brain, args.math, device=args.device)
    print(f"[NeuroSleep v10] device={solver.device} | brain={args.brain.name} | math={eff_math.name if eff_math else 'OFF'}", flush=True)

    if args.gui:
        _launch_gui(solver, eff_math)
        return

    if args.ask is not None:
        steps = [p.strip() for p in args.ask.split("|") if p.strip()]
        _print_result(args.ask, solver.solve(steps))
        return

    print("\nParla con NeuroSleep v10 (separa più frasi con '|', scrivi 'esci' per chiudere).\n")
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
        _print_result(line, solver.solve(steps))


if __name__ == "__main__":
    main()
