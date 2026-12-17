"""Local desktop console for NeuroSleep unified models."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import torch

from neurosleep.models import MathNet, generate
from neurosleep.tasks import TaskConfig, verify_prompt
from neurosleep.train import load_checkpoint
from neurosleep.vocab import OBJ, decode_tokens, encode_prompt, extract_final

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_CKPT = PROJECT / "runs" / "v8_recurrent_concept" / "seed-1" / "stage5_unified_all62" / "model.pt"


@dataclass
class Reply:
    prompt_text: str
    raw_tokens: list[int]
    final_display: str
    work_display: str


def ask_model(model: MathNet, task_cfg: TaskConfig, device: str, text: str) -> Reply:
    q = encode_prompt(text)
    cmd = text.strip().lower().split()[0]
    if cmd == "base8" and len(text.strip().split()) > 1:
        cmd = text.strip().lower().split()[1]
    if cmd == "logica":
        max_new = max(220, len(q) * 9 + 48)
    elif cmd in ("appartiene", "cardinalita", "unione", "intersezione", "differenza", "sottoinsieme"):
        max_new = max(220, len(q) * 6 + 48)
    elif cmd in ("valuta", "risolvi", "deduci", "ordina", "mcd",
                 "decimale", "frazione", "potenza", "radice", "modulo",
                 "calcola", "disequazione", "sistema", "soddisfa", "tautologia",
                 "quantifica", "filtra", "sillogismo",
                 "espandi", "semplifica", "minimo", "massimo", "mediana", "media",
                 "mcm", "primo", "fattorizza", "sequenza"):
        max_new = max(220, len(q) * 7 + 48)
    else:
        mult = 15 if task_cfg.mode == "tape" else (8 if cmd in ("moltiplica", "dividi") else (6 if task_cfg.mode == "cot" else 4))
        max_new = max(96 if cmd in ("moltiplica", "dividi") else 64, len(q) * mult + 40)
    tokens = generate(model, [q], device, max_new=max_new)[0]
    final_str = decode_tokens(tokens, show_work=False)
    work_str = decode_tokens(tokens, show_work=True)
    return Reply(prompt_text=text, raw_tokens=tokens, final_display=final_str, work_display=work_str)


def verify_reply(reply: Reply) -> tuple[bool, str]:
    """Post-hoc independent verification using ground-truth Python calculator (never called during inference)."""
    expected = verify_prompt(reply.prompt_text)
    cleaned_cmd = reply.prompt_text.strip().lower().split()[0]
    if cleaned_cmd in ("mostra", "mostra_da"):
        finished = bool(reply.raw_tokens and reply.raw_tokens[-1] == 13)
        body = reply.raw_tokens[:-1] if finished else reply.raw_tokens
        if expected == "0":
            ok = finished and body == [0]
        else:
            ok = finished and body.count(OBJ) == len(expected) and all(t == OBJ or 0 <= t < 10 for t in body)
        return ok, f"Attesi {len(expected) if expected != '0' else 0} cerchi (●)."
    pf = extract_final(reply.raw_tokens)
    if pf is None:
        return False, f"Risposta non terminata. Atteso: {expected}"
    pred_clean = decode_tokens(pf + [13], show_work=False)
    ok = (pred_clean == expected)
    return ok, f"Risposta attesa: {expected}"


class Dialogo:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.model: MathNet | None = None
        self.task_cfg: TaskConfig | None = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.latest: Reply | None = None

        root.title("NeuroSleep · Console matematica, logica, insiemi e algebra")
        root.geometry("960x700")
        root.minsize(700, 540)
        root.configure(bg="#f4f6f8")

        top = tk.Frame(root, bg="#182a39", padx=24, pady=16)
        top.pack(fill="x")
        tk.Label(top, text="NeuroSleep", font=("Segoe UI", 21, "bold"), fg="white", bg="#182a39").pack(side="left")
        self.source = tk.StringVar(value="Caricamento checkpoint…")
        ttk.Button(top, text="Apri checkpoint…", command=self.browse).pack(side="right")
        tk.Label(top, textvariable=self.source, font=("Segoe UI", 10), fg="#c3dedc", bg="#182a39", padx=12).pack(side="right")

        body = tk.Frame(root, bg="#f4f6f8", padx=22, pady=14)
        body.pack(fill="both", expand=True)
        tk.Label(body, text="Console di dialogo con la rete", font=("Segoe UI", 15, "bold"),
                 anchor="w", bg="#f4f6f8", fg="#17313c").pack(fill="x")
        tk.Label(
            body,
            text="Aritmetica: somma, sottrai, moltiplica, dividi, mcd, successivo, precedente, cifra, valore, componi, aggiungi, conta, mostra, confronta, corrisponde.\n"
                 "Logica & Insiemi: logica, appartiene, cardinalita, unione, intersezione, differenza, sottoinsieme, ordina.\n"
                 "Algebra & Deduzione: valuta, risolvi, deduci.\n"
                 "Esempi: somma 4872 9185  |  risolvi 5 * x + 3 = 2 * x + 21  |  mcd 84 36  |  deduci b e a implica c ; c implica d ; a , b ? d",
            bg="#f4f6f8", fg="#435b69", anchor="w", justify="left",
        ).pack(fill="x", pady=(2, 10))

        history = ttk.Frame(body)
        history.pack(fill="both", expand=True)
        self.log = tk.Text(history, state="disabled", wrap="word", font=("Segoe UI", 11),
                           padx=14, pady=8, bd=0, fg="#152f3d", bg="white")
        bar = ttk.Scrollbar(history, command=self.log.yview)
        self.log.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.log.pack(fill="both", expand=True)
        for tag, color in (("user", "#436778"), ("net", "#087268"), ("ok", "#225d42"), ("bad", "#a93732")):
            self.log.tag_configure(tag, foreground=color, font=("Segoe UI", 10, "bold"), spacing1=8)
        self.log.tag_configure("detail", foreground="#455f69", font=("Consolas", 9))

        examples = ttk.Frame(body)
        examples.pack(fill="x", pady=(10, 6))
        ttk.Label(examples, text="Esempi").pack(side="left", padx=(0, 5))
        for sample in (
            "somma 4872 9185",
            "logica ( non falso ) e ( vero implica falso )",
            "mcd 84 36",
            "risolvi 5 * x + 3 = 2 * x + 21",
            "deduci b e a implica c ; c implica d ; a , b ? d",
        ):
            ttk.Button(examples, text=sample, command=lambda s=sample: self.fill_example(s)).pack(side="left", padx=2)
        self.check = ttk.Button(examples, text="Verifica risposta", command=self.check_latest, state="disabled")
        self.check.pack(side="right")

        compose = ttk.Frame(body)
        compose.pack(fill="x")
        self.message = tk.StringVar()
        self.entry = ttk.Entry(compose, textvariable=self.message, font=("Segoe UI", 13))
        self.entry.pack(side="left", fill="x", expand=True, ipady=5)
        self.entry.bind("<Return>", lambda _e: self.send())
        self.submit = ttk.Button(compose, text="Invia", command=self.send, state="disabled")
        self.submit.pack(side="right", fill="y", padx=(6, 0))

        self.status = tk.StringVar(value="")
        tk.Label(body, textvariable=self.status, bg="#f4f6f8", fg="#963828", anchor="w", wraplength=640).pack(fill="x")
        self.entry.focus_set()
        root.after(50, lambda: self.open_checkpoint(DEFAULT_CKPT))

    def append(self, label: str, message: str, tag: str, detail: str = "") -> None:
        self.log.config(state="normal")
        self.log.insert("end", label + "\n", tag)
        self.log.insert("end", message + "\n")
        if detail:
            self.log.insert("end", detail + "\n", "detail")
        self.log.config(state="disabled")
        self.log.see("end")

    def browse(self) -> None:
        path = filedialog.askopenfilename(
            parent=self.root, title="Scegli il checkpoint",
            initialdir=PROJECT / "runs", filetypes=[("Checkpoint PyTorch", "*.pt")],
        )
        if path:
            self.open_checkpoint(Path(path))

    def open_checkpoint(self, path: Path) -> None:
        try:
            model, tcfg, meta = load_checkpoint(path, device=self.device)
        except Exception as exc:
            self.status.set(f"Caricamento fallito ({path}): {exc}")
            if self.model is None:
                self.source.set("Apri un checkpoint .pt")
            return
        self.model = model
        self.task_cfg = tcfg
        regime = meta.get("regime", "allievo")
        self.source.set(f"{model.cfg.arch} ({tcfg.mode}) · {regime} · {model.count_parameters()//1000}k")
        self.status.set("")
        self.latest = None
        self.check.config(state="disabled")
        self.submit.config(state="normal")
        self.append("Checkpoint caricato", str(path), "net")
        self.entry.focus_set()

    def fill_example(self, text: str) -> None:
        self.message.set(text)
        self.entry.focus_set()
        self.entry.icursor("end")

    def send(self) -> None:
        if self.model is None or self.task_cfg is None:
            return
        text = self.message.get().strip()
        try:
            reply = ask_model(self.model, self.task_cfg, self.device, text)
        except ValueError as exc:
            self.status.set(str(exc))
            return
        self.status.set("")
        self.latest = reply
        self.append("Tu", text, "user")
        detail = f"Ragionamento: {reply.work_display}" if reply.work_display != reply.final_display else ""
        self.append("NeuroSleep", reply.final_display, "net", detail)
        self.message.set("")
        self.check.config(state="normal")
        self.entry.focus_set()

    def check_latest(self) -> None:
        if self.latest is None:
            return
        ok, detail = verify_reply(self.latest)
        self.append("Verifica indipendente", "Risposta corretta." if ok else "Risposta errata.",
                    "ok" if ok else "bad", detail)
        self.latest = None
        self.check.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    Dialogo(root)
    root.mainloop()
