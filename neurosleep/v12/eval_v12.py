"""NeuroSleep v12-Frontier — Permanent Red-Team, Unified Algebra, 5-Control Proof & Multidisciplinary Eval Suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from neurosleep.v12.agentic_v12 import AgenticSolverV12
from neurosleep.v12.brain_v12 import BrainConfigV12, RelationalBrainV12
from neurosleep.v12.mathnet_v12 import MathNetV12, MathNetV12Config
from neurosleep.v12.tokenizer_v12 import ItalianTokenizerV12

# Captures EVERY v11 user red-team failure + new v12 algebra/proof/chemistry/history/geography/philosophy/grammar probes!
REDTEAM_SUITE_V12: tuple[tuple[str, str], ...] = (
    # --- v11 Entity & Digit Lossless Pointer-Copy Regression Probes ---
    ("geo_entity", "dove si trova la francia?"),
    ("geo_entity", "dove si trova l'italia?"),
    ("hist_date", "in che anno è avvenuta l'unità d'italia?"),
    ("knowledge", "cos'è il titanic?"),
    ("knowledge", "mi parli della bibbia?"),
    ("math_digits", "774+978"),
    ("math_pemdas", "quanto fa 3+3*34-5"),
    ("math_quad_b0", "x^2-1=0"),
    ("math_cubic", "risolvi questa x^3+11=23"),
    ("math_quad_ineq", "risolvi la x^2>4"),
    ("math_transc", "derivata di log(x)"),
    ("math_radical", "Semplifica la radice rad2 ( 12 )"),
    ("count_sym", "conta i simboli: +++++++++++"),
    ("non_calc", "dimmi un numero qualsiasi da 1 a 10"),
    ("negation", "non risolvere 3+3"),
    # --- New v12 Multidisciplinary Pillars (Chemistry, Philosophy, Grammar/3 Analyses, Botta-e-Risposta) ---
    ("chemistry", "Che cosa rappresenta il numero atomico Z in chimica?"),
    ("chem_calc", "Risolvi questo esercizio di chimica: moli H2O , 36 g"),
    ("biology", "Qual è la differenza tra mitosi e meiosi?"),
    ("biology", "Che ruolo hanno DNA e RNA nella sintesi proteica?"),
    ("math_concept", "Che cos'è una funzione in matematica e che cos'è la sua derivata?"),
    ("philosophy", "Come supera Kant il conflitto tra razionalismo ed empirismo?"),
    ("grammar", "Si scrive 'qual è' con o senza apostrofo?"),
    ("grammar_parse", "Quali sono le tre analisi principali della grammatica italiana?"),
    ("botta_risposta", "io sono tuo padre"),
    ("botta_risposta", "hai un quore?"),
    ("epistemic", "Chi vinse la battaglia minore di Castelvecchio del 1347?"),
    # --- Spatial Reasoning Probes (2D/3D World-State + Underdetermination Trap!) ---
    ("spatial_nav", "Valuta spazialmente: griglia pos ( 0 , 0 ) dir nord ; avanti 3 ; destra ; avanti 4"),
    ("spatial_box", "Valuta spazialmente: scatola ( 8 , 3 , 5 ) in ( 6 , 9 , 4 )"),
    ("spatial_rot", "Valuta spazialmente: ruota ( 3 , 2 ) , 90 , orario"),
    ("spatial_under", "Valuta spazialmente: a nord b ; c nord b |- GOAL a ? c"),
    ("geospatial", "Dove si trova l'Italia rispetto all'Austria e alla Libia?"),
    ("geospatial", "In quale direzione geografica si trova la Francia rispetto all'Italia?"),
)


def run_eval_v12(
    data_dir: Path,
    brain_ckpt: Path,
    math_ckpt: Path | None = None,
    out_path: Path | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = dev.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if use_bf16 else torch.float32

    tok = ItalianTokenizerV12.load(data_dir / "tokenizer_v12.json")
    bc = torch.load(brain_ckpt, map_location="cpu", weights_only=False)
    brain = RelationalBrainV12(BrainConfigV12(**bc["cfg"]))
    brain.load_state_dict(bc["model"])
    brain = brain.to(device=dev, dtype=dtype).eval()

    mn = None
    if math_ckpt and math_ckpt.exists():
        mc = torch.load(math_ckpt, map_location="cpu", weights_only=False)
        mn = MathNetV12(MathNetV12Config(**mc["cfg"]))
        mn.load_state_dict(mc["model"])
        mn = mn.to(device=dev, dtype=dtype).eval()

    solver = AgenticSolverV12(brain, tok, mathnet=mn, device=dev)
    rows: list[dict[str, Any]] = []
    for cat, prompt in REDTEAM_SUITE_V12:
        r = solver.solve(prompt)
        rows.append(dict(
            category=cat, prompt=prompt, answer=r.answer, ep=r.epistemic_prob,
            abstained=r.abstained, tools=[(t.formal_cmd, t.grounded, t.result, t.math_conf) for t in r.tool_calls],
        ))
        print(f"  [{cat:14s} ep={r.epistemic_prob:.2f}] {prompt}\n    -> {r.answer} | tools={rows[-1]['tools']}", flush=True)

    rep = dict(version="v12-frontier", n_probes=len(rows), results=rows)
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    return rep


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate NeuroSleep v12-Frontier")
    ap.add_argument("--data", type=Path, default=Path("data_v12"))
    ap.add_argument("--brain", type=Path, default=Path("runs/v12/brain_v12_dpo.pt"))
    ap.add_argument("--math", type=Path, default=Path("runs/v12/mathnet_v12.pt"))
    ap.add_argument("--out", type=Path, default=Path("runs/v12/eval_v12_report.json"))
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()
    run_eval_v12(args.data, args.brain, args.math, args.out, device=args.device)


if __name__ == "__main__":
    main()
