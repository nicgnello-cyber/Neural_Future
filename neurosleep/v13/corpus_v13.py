"""NeuroSleep v13 — Stratified SFT & Curated Pretraining Corpus Builder (Unified LLM + Python/SymPy TIR).

Reuses ALL 9 high-IQ knowledge pillars from v12 (Biologia, Matematica, Chimica, Fisica, Filosofia,
Storia, Geografia + Geo-Spaziale 2D, Grammatica + `<PARSE>`, Codice Python + AST `<PARSE>`, Cross-Domain `<REL>` Bridges,
Everyday Logic, In-Context RAG + `<ABSTAIN>`, Multi-Turn Italian Botta-e-Risposta), while upgrading the math layer to:
  - `~10%` Pure Conceptual Mathematical Reasoning & Anti-Parrot Proofs (NO calculator!)
  - `~22%` Tool-Integrated Python/SymPy Math, Science & Word Problems (`<THINK>` + `<PYTHON>` + LIVE `<OBS>`)
  - `~13%` Anti-Parrot Python Coding (`trace`, `debug`, `write`, `explain` — reinforces `<PYTHON>` tool fluency!)
  - `~55%` Natural Italian Chat, Multi-Turn, 9 Knowledge Pillars, Everyday Logic, Geo-Spatial & In-Context RAG!
"""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from neurosleep.v12.corpus_v12 import (
    BASIC_CHEMISTRY_CLUSTERS_IT,
    BIOLOGY_CLUSTERS_IT,
    BOTTA_E_RISPOSTA_MULTITURN_IT,
    BOTTA_E_RISPOSTA_SINGLE_IT,
    DISCURSIVE_MATH_CLUSTERS_IT,
    ESSENTIAL_GEOGRAPHY_CLUSTERS_IT,
    GRAMMAR_STYLE_QA_IT,
    MACRO_HISTORY_CLUSTERS_IT,
    PHILOSOPHY_CLUSTERS_IT,
    build_curated_pretrain_docs_v12,
    sample_geospatial_sft_v12,
)
from neurosleep.v12.linguistic_parser_v12 import ItalianLinguisticAnalyzerV12
from neurosleep.v12.python_code_v12 import sample_python_sft_v12
from neurosleep.v12.reasoning_bridges_v12 import (
    sample_everyday_logic_sft_v12,
    sample_in_context_rag_sft_v12,
)
from neurosleep.v13.math_logic_pack_v13 import (
    build_curated_advanced_math_logic_docs_v13,
    sample_deep_reasoning_sft_v13,
    sample_multiturn_math_python_sft_v13,
    sample_self_doubt_sft_v13,
)
from neurosleep.v13.synergy_v13 import (
    build_curated_synergy_pretrain_docs_v13,
    sample_synergy_sft_v13,
)
from neurosleep.v13.tir_math_v13 import (
    build_curated_sympy_pretrain_docs_v13,
    build_dpo_pairs_v13,
    sample_conceptual_math_proof_sft_v13,
    sample_tir_math_sft_v13,
)


def build_curated_pretrain_docs_v13(include_paired_parse_ratio: float = 0.08, seed: int = 13) -> list[str]:
    """All 9 curated pillars + Geo-Spatial + Python AST + Cross-Domain Bridges + SymPy + Advanced Math/Logic + Synergy Guides."""
    rng = random.Random(seed)
    docs = build_curated_pretrain_docs_v12(include_paired_parse_ratio=include_paired_parse_ratio, seed=seed)
    docs.extend(build_curated_sympy_pretrain_docs_v13())
    docs.extend(build_curated_advanced_math_logic_docs_v13())
    docs.extend(build_curated_synergy_pretrain_docs_v13())
    rng.shuffle(docs)
    return docs


def build_stratified_sft_v13(
    total_rows: int = 2000,
    seed: int = 13,
    external_human_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build v13 Stratified SFT for Unified LLM + Python/SymPy TIR:
      - `~22%` TIR Python/SymPy (`<THINK>` + `<PYTHON>` + LIVE verified `<OBS>`)
      - `~10%` Pure Conceptual Math & Anti-Parrot Proofs (NO calculator!)
      - `~13%` Anti-Parrot Python Coding (`trace`, `debug`, `write`, `explain`)
      - `~55%` Natural Italian (Multi-Turn, Everyday Logic, In-Context RAG, Geo-Spatial, 9 Pillars, OASST/Aya, Epistemic)
    """
    rng = random.Random(seed)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=False)

    natural_pool: list[dict[str, Any]] = []
    for q, a in BOTTA_E_RISPOSTA_SINGLE_IT:
        natural_pool.append({"prompt": q, "response": a, "answerable": True, "source": "botta_risposta"})
    for q, a in GRAMMAR_STYLE_QA_IT:
        natural_pool.append({"prompt": q, "response": a, "answerable": True, "source": "grammar_style"})
    for clusters in (
        MACRO_HISTORY_CLUSTERS_IT,
        ESSENTIAL_GEOGRAPHY_CLUSTERS_IT,
        BASIC_CHEMISTRY_CLUSTERS_IT,
        BIOLOGY_CLUSTERS_IT,
        DISCURSIVE_MATH_CLUSTERS_IT,
        PHILOSOPHY_CLUSTERS_IT,
    ):
        for d1, _d2, qa in clusters:
            if "?" in qa:
                q_part, a_part = qa.split("?", 1)
                natural_pool.append({"prompt": q_part.strip() + "?", "response": a_part.strip(), "answerable": True, "source": "knowledge"})
            an = analyzer.analyze_sentence(d1.split(".")[0] + ".")
            natural_pool.append({
                "prompt": f"Fai l'analisi logica e del periodo della frase: \"{d1.split('.')[0]}.\"",
                "response": f"Analisi logica: {an['logica']}. Analisi del periodo: {an['periodo']}.",
                "answerable": True,
                "source": "grammar_parse_qa",
            })

    mt_rows: list[dict[str, Any]] = []
    for conv in BOTTA_E_RISPOSTA_MULTITURN_IT:
        for turn_i in range(len(conv)):
            hist_str = " ".join(f"<USER> {u} <ASSISTANT> {a} <TURN>" for u, a in conv[:turn_i])
            cur_u, cur_a = conv[turn_i]
            prompt = f"{hist_str} {cur_u}".strip() if hist_str else cur_u
            mt_rows.append({
                "prompt": prompt,
                "response": cur_a,
                "answerable": "<ABSTAIN>" not in cur_a,
                "source": "multiturn_botta_risposta",
            })

    epistemic_neg_rows = [
        {"prompt": "jujutsu kaisen", "response": "<ABSTAIN> Non ho informazioni affidabili su 'jujutsu kaisen' e preferisco non inventare.", "answerable": False, "source": "epistemic"},
        {"prompt": "Chi vinse la battaglia minore di Castelvecchio del 1347?", "response": "<ABSTAIN> Non dispongo di fonti storiche affidabili su questo evento specifico e preferisco non inventare.", "answerable": False, "source": "epistemic"},
        {"prompt": "3*pugno+2*cavolacci=tripoli", "response": "<ABSTAIN> Non è un'equazione numerica risolvibile: contiene parole non definite al posto di numeri o incognite.", "answerable": False, "source": "epistemic"},
        {"prompt": "non risolvere 2+2", "response": "Ricevuto: non eseguo il calcolo di 2+2.", "answerable": True, "source": "negation"},
        {"prompt": "non risolvere 3+3", "response": "Nessun problema, lascio da parte 3+3 senza calcolarlo.", "answerable": True, "source": "negation"},
        {"prompt": "smettila di parlare di opere liriche e cambia argomento", "response": "Perfetto, chiudo subito quell'argomento. Di cosa vuoi parlare adesso?", "answerable": True, "source": "negation"},
    ]

    ext = list(external_human_rows or [])
    if len(ext) >= 500:
        # Cloud v13-Max SFT mix: give rich real Italian human/MMMLU/Evol-Instruct/Alpaca-GPT4 rows ~26% share!
        n_ext = int(total_rows * 0.26)
        n_tir = int(total_rows * 0.16)
        n_deep = int(total_rows * 0.06)
        n_syn = int(total_rows * 0.07)
        n_math_concept = int(total_rows * 0.07)
        n_py = int(total_rows * 0.10)
        n_mt = int(total_rows * 0.06)
        n_mt_mp = int(total_rows * 0.04)
        n_doubt = int(total_rows * 0.05)
        n_logic = int(total_rows * 0.04)
        n_rag = int(total_rows * 0.04)
        n_ep_neg = int(total_rows * 0.02)
        n_core = max(0, total_rows - n_ext - n_tir - n_deep - n_syn - n_math_concept - n_py - n_mt - n_mt_mp - n_doubt - n_logic - n_rag - n_ep_neg)
    else:
        n_ext = 0
        n_tir = int(total_rows * 0.19)
        n_deep = int(total_rows * 0.07)
        n_syn = int(total_rows * 0.08)
        n_math_concept = int(total_rows * 0.09)
        n_py = int(total_rows * 0.11)
        n_mt = int(total_rows * 0.09)
        n_mt_mp = int(total_rows * 0.05)
        n_doubt = int(total_rows * 0.06)
        n_logic = int(total_rows * 0.05)
        n_rag = int(total_rows * 0.06)
        n_ep_neg = int(total_rows * 0.04)
        n_core = max(0, total_rows - n_tir - n_deep - n_syn - n_math_concept - n_py - n_mt - n_mt_mp - n_doubt - n_logic - n_rag - n_ep_neg)

    rows: list[dict[str, Any]] = []
    if n_ext > 0:
        for _ in range(n_ext):
            rows.append(dict(rng.choice(ext)))
    for _ in range(n_tir):
        rows.append(sample_tir_math_sft_v13(rng))
    for _ in range(n_deep):
        rows.append(sample_deep_reasoning_sft_v13(rng))
    for _ in range(n_syn):
        rows.append(sample_synergy_sft_v13(rng))
    for _ in range(n_math_concept):
        rows.append(sample_conceptual_math_proof_sft_v13(rng))
    for _ in range(n_py):
        rows.append(sample_python_sft_v12(rng))
    for _ in range(n_mt):
        rows.append(dict(rng.choice(mt_rows)))
    for _ in range(n_mt_mp):
        rows.append(sample_multiturn_math_python_sft_v13(rng))
    for _ in range(n_doubt):
        rows.append(sample_self_doubt_sft_v13(rng))
    for _ in range(n_logic):
        rows.append(sample_everyday_logic_sft_v12(rng))
    for _ in range(n_rag):
        rows.append(sample_in_context_rag_sft_v12(rng))
    for _ in range(n_ep_neg):
        rows.append(dict(rng.choice(epistemic_neg_rows)))
    for _ in range(n_core):
        r_pick = rng.random()
        if r_pick < 0.18:
            rows.append(sample_geospatial_sft_v12(rng))
        elif ext and r_pick < 0.65:
            rows.append(dict(rng.choice(ext)))
        else:
            rows.append(dict(rng.choice(natural_pool)))

    rng.shuffle(rows)
    return rows


def save_jsonl_v13(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
