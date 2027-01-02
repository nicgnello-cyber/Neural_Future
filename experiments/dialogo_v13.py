"""Interactive GUI & CLI for NeuroSleep v13-Max (`1.65B` MoE INT8 OR `733M` Dense BF16 + Hardened Python/SymPy Sandbox)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch

from neurosleep.v13.agentic_v13 import AgenticSolverV13
from neurosleep.v13.llm_v13 import LLMConfigV13, NeuroSleepLLMv13, quantize_model_int8_v13
from neurosleep.v13.tokenizer_v13 import TokenizerV13


def load_solver_v13(
    data_dir: Path,
    ckpt_path: Path,
    device: str | None = None,
    use_int8: bool | None = None,
) -> tuple[AgenticSolverV13, str]:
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
    ps = model.param_summary()

    # Auto-enable pure-PyTorch INT8 when loading a >1B MoE model on a <= 6.5 GB GPU (e.g. RTX 3050 4 GB)!
    auto_int8 = False
    if use_int8 is None and dev.type == "cuda" and ps["inference_total"] > 1_000_000_000:
        total_vram_gb = torch.cuda.get_device_properties(dev).total_memory / 1e9
        auto_int8 = total_vram_gb <= 6.5
    quantized = bool(use_int8) if use_int8 is not None else auto_int8
    if quantized:
        quantize_model_int8_v13(model)
    model = model.to(device=dev, dtype=dtype).eval()

    arch_tag = (
        f"{ps['inference_total']/1e9:.2f}B MoE ({ps['active_per_token']/1e6:.0f}M attivi)"
        if cfg.n_routed_experts > 0
        else f"{ps['inference_total']/1e6:.0f}M Dense"
    )
    prec_tag = "INT8" if quantized else ("BF16" if dev.type == "cuda" else "FP32")
    cal_tag = " | Conformal" if ck.get("calibration") else ""
    label = f"NeuroSleep v13-Max [{arch_tag} | {prec_tag}{cal_tag}]"
    return AgenticSolverV13(model, tok, device=dev, n_latent=int(ck.get("n_latent", 0)), calibration=ck.get("calibration")), label


def run_cli(solver: AgenticSolverV13) -> None:
    print("NeuroSleep v13-TIR (Unified LLM + Python/SymPy Sandbox) — scrivi 'esci' per uscire, '/reset' per nuova chat.\n")
    history: list[tuple[str, str]] = []
    while True:
        try:
            q = input("Tu: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"esci", "exit", "quit"}:
            break
        if q == "/reset":
            history.clear()
            print("--- Nuova conversazione ---\n")
            continue
        r = solver.solve(q, history=history)
        history.append((q, r.answer))
        print(f"NeuroSleep v13: {r.answer}")
        if r.thought:
            print(f"  [Pensiero] {r.thought}")
        print(f"  [LLM v13-TIR] ep={r.epistemic_prob:.3f} abstained={r.abstained} turns={len(history)}")
        for tc in r.tool_calls:
            print(f"  [Python/SymPy] {tc.code} -> {tc.output if tc.ok else 'ERR: ' + tc.error}")
        print()


def run_gui(solver: AgenticSolverV13, label: str = "NeuroSleep v13-Max") -> None:
    import tkinter as tk
    from tkinter import scrolledtext

    root = tk.Tk()
    root.title(f"{label} — Unified LLM + Python/SymPy Sandbox")
    root.geometry("940x700")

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
    use_mem_var = tk.BooleanVar(value=True)
    self_doubt_var = tk.BooleanVar(value=True)
    think_more_var = tk.BooleanVar(value=False)

    def _append(txt: str, tag: str) -> None:
        chat.config(state=tk.NORMAL)
        chat.insert(tk.END, txt, tag)
        chat.see(tk.END)
        chat.config(state=tk.DISABLED)

    def _reset() -> None:
        history.clear()
        _append("--- Nuova conversazione ---\n\n", "meta")

    def _send(_event=None) -> None:
        q = ent.get().strip()
        if not q:
            return
        ent.delete(0, tk.END)
        _append(f"Tu: {q}\n", "user")
        use_mem = bool(use_mem_var.get())
        r = solver.solve(
            q,
            history=history if use_mem else None,
            enable_self_doubt_recheck=bool(self_doubt_var.get()),
            think_more=bool(think_more_var.get()),
        )
        if use_mem:
            history.append((q, r.answer))
        _append(f"Risposta: {r.answer}\n", "bot")
        if r.thought:
            _append(f"  [Pensiero] {r.thought}\n", "meta")
        doubt_tag = " [Incerto: verifica consigliata]" if r.uncertain else ""
        chk_tag = " [Auto-verificato]" if r.self_checked else ""
        _append(f"  [LLM v13-TIR] ep={r.epistemic_prob:.3f} abstained={r.abstained}{doubt_tag}{chk_tag} turns={len(history)}\n", "meta")
        for tc in r.tool_calls:
            _append(f"  [Python/SymPy] {tc.code} -> {tc.output if tc.ok else 'ERR: ' + tc.error}\n", "meta")
        _append("\n", "meta")

    tk.Checkbutton(frm, text="Pensa di più", variable=think_more_var).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Checkbutton(frm, text="Auto-verifica", variable=self_doubt_var).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Checkbutton(frm, text="Memoria multi-turno", variable=use_mem_var).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(frm, text="Nuova Chat", command=_reset, width=11).pack(side=tk.RIGHT, padx=(6, 0))
    tk.Button(frm, text="Invia", command=_send, width=10).pack(side=tk.RIGHT)
    ent.bind("<Return>", _send)
    ent.focus_set()
    root.mainloop()


def main() -> None:
    ap = argparse.ArgumentParser(description="Chat with NeuroSleep v13-Max")
    ap.add_argument("--data", type=Path, default=Path("data_v13"))
    ap.add_argument("--ckpt", type=Path, default=Path("runs/v13/llm_v13_dpo.pt"))
    ap.add_argument("--cli", action="store_true")
    ap.add_argument("--int8", action="store_true", default=None, help="Forza quantizzazione INT8 (automatica su GPU <= 6GB per modelli > 1B)")
    ap.add_argument("--no-int8", action="store_true", help="Disabilita quantizzazione INT8 automatica")
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    int8_opt = False if args.no_int8 else args.int8
    print("Caricamento NeuroSleep v13-Max in corso...", flush=True)
    solver, label = load_solver_v13(args.data, args.ckpt, device=args.device, use_int8=int8_opt)
    print(f"Pronto: {label} su {solver.device}!", flush=True)
    if args.cli:
        run_cli(solver)
    else:
        run_gui(solver, label=label)


if __name__ == "__main__":
    main()
