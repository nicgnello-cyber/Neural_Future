"""Interactive Chat GUI & CLI for NeuroSleep v11 (RelationalBrainV11 + MathNetV11)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from neurosleep.v11.agentic_v11 import AgenticSolverV11
from neurosleep.v11.brain_v11 import BrainConfigV11, RelationalBrainV11
from neurosleep.v11.mathnet_v11 import MathNetV11, MathNetV11Config
from neurosleep.v11.tokenizer_v11 import ItalianTokenizerV11


def load_solver_v11(data_dir: Path, brain_ckpt: Path, math_ckpt: Path | None, device: str | None = None) -> AgenticSolverV11:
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
    return AgenticSolverV11(brain, tok, mathnet=mn, device=dev)


def run_cli(solver: AgenticSolverV11) -> None:
    print("NeuroSleep v11-Pro — scrivi '/mem' per attivare/disattivare memoria multi-turno (OFF di default), 'reset' per azzerare, 'esci' per uscire.\n")
    history: list[tuple[str, str]] = []
    use_mem = False
    while True:
        try:
            q = input("Tu: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in ("esci", "quit", "exit"):
            break
        if q.lower() == "/mem":
            use_mem = not use_mem
            if not use_mem:
                history.clear()
            print(f"[Memoria multi-turno: {'ON' if use_mem else 'OFF'}]\n")
            continue
        if q.lower() == "reset":
            history.clear()
            print("[Conversazione azzerata]\n")
            continue
        r = solver.solve(q, history=history if use_mem else None)
        if use_mem:
            history.append((q, r.answer))
        print(f"Risposta: {r.answer}")
        print(f"  [Brain v11] ep={r.epistemic_prob:.3f} loops={r.brain_loops} abstained={r.abstained} mem={'ON' if use_mem else 'OFF'} turns={len(history)}")
        for t in r.tool_calls:
            print(f"  [MathNet v11] {t.formal_cmd} -> {t.result} (conf={t.math_conf:.3f}, loops={t.math_loops})")
            if t.work:
                print(f"    CoT: {t.work}")
        print()


def run_gui(solver: AgenticSolverV11) -> None:
    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title("NeuroSleep v11-Pro — Relational World Model")
    root.geometry("920x680")

    chat = scrolledtext.ScrolledText(root, wrap=tk.WORD, font=("Consolas", 10), state=tk.DISABLED)
    chat.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
    chat.tag_config("user", foreground="#1a5fb4", font=("Consolas", 10, "bold"))
    chat.tag_config("bot", foreground="#1b7a3d", font=("Consolas", 10, "bold"))
    chat.tag_config("meta", foreground="#666666", font=("Consolas", 9))

    frm = tk.Frame(root)
    frm.pack(fill=tk.X, padx=10, pady=(0, 10))
    ent = tk.Entry(frm, font=("Consolas", 11))
    ent.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
    history: list[tuple[str, str]] = []
    use_mem_var = tk.BooleanVar(value=False)

    def _append(txt: str, tag: str) -> None:
        chat.config(state=tk.NORMAL)
        chat.insert(tk.END, txt, tag)
        chat.see(tk.END)
        chat.config(state=tk.DISABLED)

    def _reset() -> None:
        history.clear()
        _append("--- Nuova conversazione ---\n\n", "meta")

    def _toggle_mem() -> None:
        if not use_mem_var.get():
            history.clear()
        st = "ATTIVA" if use_mem_var.get() else "DISATTIVA (domande indipendenti)"
        _append(f"[Memoria multi-turno: {st}]\n\n", "meta")

    def _send(_event=None) -> None:
        q = ent.get().strip()
        if not q:
            return
        ent.delete(0, tk.END)
        _append(f"Tu: {q}\n", "user")
        use_mem = bool(use_mem_var.get())
        r = solver.solve(q, history=history if use_mem else None)
        if use_mem:
            history.append((q, r.answer))
        _append(f"Risposta: {r.answer}\n", "bot")
        mem_tag = f"mem=ON(turns={len(history)})" if use_mem else "mem=OFF"
        _append(f"  [Brain v11 token-free] ep={r.epistemic_prob:.3f} loops={r.brain_loops} abstained={r.abstained} {mem_tag}\n", "meta")
        for t in r.tool_calls:
            _append(f"  [MathNet v11 DENSE] {t.formal_cmd} -> {t.result} (conf={t.math_conf:.3f}, loops={t.math_loops})\n", "meta")
            if t.work:
                _append(f"    CoT: {t.work}\n", "meta")
        _append("\n", "meta")

    chk_mem = tk.Checkbutton(frm, text="Memoria multi-turno", variable=use_mem_var, command=_toggle_mem)
    chk_mem.pack(side=tk.RIGHT, padx=(6, 0))
    btn_rst = tk.Button(frm, text="Nuova Chat", command=_reset, width=11)
    btn_rst.pack(side=tk.RIGHT, padx=(6, 0))
    btn = tk.Button(frm, text="Invia", command=_send, width=10)
    btn.pack(side=tk.RIGHT)
    ent.bind("<Return>", _send)
    ent.focus_set()
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with NeuroSleep v11")
    ap.add_argument("--data", type=Path, default=Path("data_v11"))
    ap.add_argument("--brain", type=Path, default=Path("runs/v11/brain_v11.pt"))
    ap.add_argument("--math", type=Path, default=Path("runs/v11/mathnet_v11.pt"))
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    print("Caricamento NeuroSleep v11-Pro MAX (277.6M) in corso...", flush=True)
    solver = load_solver_v11(args.data, args.brain, args.math, device=args.device)
    print(f"Pronto su {solver.device}!", flush=True)
    if args.cli:
        run_cli(solver)
    else:
        run_gui(solver)


if __name__ == "__main__":
    main()
