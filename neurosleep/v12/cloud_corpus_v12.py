"""NeuroSleep v12 — Large-Scale CPU-Pod Corpus Builder (`11.5B + 1.8B = 13.3B` FineWeb2-HQ + Python-Edu Interleaved Tokens + `<PARSE>`).

Designed for **NeuroSleep v12-Frontier (`722.4M` total / `582.1M` Brain)** at ~`22.8 tok/param` (9 complete pillars!):
Runs on a cheap Runpod **CPU Pod (`~$0.15/hr`)** mounted to a Network Volume BEFORE spinning up any GPU:
  1. **Domain Tagging & Balanced Coverage across ALL 9 Pillars:**
     `[Biologia]`, `[Matematica]`, `[Chimica]`, `[Fisica]`, `[Filosofia]`, `[Storia]`, `[Geografia]`, `[Grammatica]`, `[Codice]` (Python)!
  2. **Global Anti-Attractor, Educational Web & AST-Verified Python Protection:**
     Applies `WikiTemplateCapperV12` + `passes_italian_style_quality_v12` + `passes_educational_web_quality_v12` +
     `passes_python_code_quality_v12` (100% `ast.parse`-valid Python 3, zero license walls or minified junk!).
  3. **Weighted Interleaved Streaming (Tokenizer + Packer + Anneal all balanced!):**
     Interleaves capped **Wikipedia IT**, **`epfml/FineWeb2-HQ` (`ita_Latn`)** (with automatic `FineWeb-2` fallback),
     **`HuggingFaceTB/finemath` (`finemath-4plus`)**, and **Python-Edu** (`nampdn-ai/tiny-codes` + `smollm-corpus/python-edu` + `codeparrot-clean`).
  4. **Two-Tier Paired Text/Code <-> `<PARSE>` Alignment (`20%` Train / `45%` High-IQ Anneal):**
     Italian docs -> `spaCy` **Analisi grammaticale + logica + del periodo**; Python `[Codice]` docs -> deterministic stdlib **`ast`** structural analysis inside `<PARSE>...</PARSE>`, mining real Q&A pairs for SFT!
  5. **Real Multi-Turn Italian "Botta e Risposta" + Anti-Parrot Python SFT (`400k` rows):**
     `OpenAssistant/oasst1` & `oasst2` (`<TURN>`), `CohereForAI/aya_dataset` (IT), + 4 Anti-Parrot Python families (`trace`, `debug`, `write`, `explain`), fused at **`68%` Natural/Code vs `32%` Unified Formal Tools**!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time
from typing import Any, Iterable

import numpy as np

from neurosleep.v11.cloud_corpus_v11 import RelationalGraphPackerV11
from neurosleep.v12.corpus_v12 import (
    build_curated_pretrain_docs_v12,
    build_dpo_pairs_v12,
    build_stratified_sft_v12,
    save_jsonl_v12,
)
from neurosleep.v12.linguistic_parser_v12 import (
    ItalianLinguisticAnalyzerV12,
    WikiTemplateCapperV12,
    passes_italian_style_quality_v12,
)
from neurosleep.v12.python_code_v12 import (
    analyze_python_ast_v12,
    build_paired_code_parse_document_v12,
    passes_python_code_quality_v12,
    strip_license_header_v12,
)
from neurosleep.v12.tokenizer_v12 import END_ID, REL_ID, ItalianTokenizerV12


# ---------------------------------------------------------------------------
# 1. Domain Classifier across ALL 8 v12 Pillars (incl. Biology & Discursive Math!)
# ---------------------------------------------------------------------------

_DOMAIN_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Biologia", (
        "cellula", "eucariote", "procariote", "mitocondri", "cloroplasti", "ribosomi", "dna", "rna",
        "mrna", "mitosi", "meiosi", "cromosomi", "fotosintesi", "respirazione cellulare", "genetica",
        "mendel", "darwin", "evoluzione", "selezione naturale", "proteine", "amminoacidi", "enzimi",
        "ecosistema", "sistema nervoso", "sistema immunitario", "neurone", "batteri", "virus",
    )),
    ("Matematica", (
        "teorema", "funzione", "derivata", "integrale", "equazione", "disequazione", "polinomio",
        "matrice", "determinante", "vettore", "logaritmo", "radice quadrata", "radice cubica",
        "numeri primi", "pitagora", "geometria", "algebra", "trigonometria", "probabilità", "statistica",
        "dimostrazione", "assioma", "limite", "spazio vettoriale", "numeri complessi",
    )),
    ("Chimica", (
        "atomo", "protone", "neutrone", "elettrone", "numero atomico", "tavola periodica", "molecola",
        "legame ionico", "legame covalente", "legame a idrogeno", "mole", "massa molare", "molarità",
        "stechiometria", "acido", "base", "ph", "ossidoriduzione", "redox", "reazione chimica",
        "elemento chimico", "isotopo", "soluzione acquosa", "gas perfetti",
    )),
    ("Fisica", (
        "energia cinetica", "energia potenziale", "forza", "accelerazione", "velocità", "quantità di moto",
        "termodinamica", "entropia", "elettromagnetismo", "maxwell", "coulomb", "lorentz", "ohm",
        "gravità", "gravitazione", "newton", "relatività", "einstein", "meccanica quantistica",
        "ottica", "onda", "frequenza", "pressione", "lavoro", "potenza",
    )),
    ("Filosofia", (
        "filosofia", "socrate", "platone", "aristotele", "cartesio", "spinoza", "locke", "hume",
        "kant", "hegel", "schopenhauer", "nietzsche", "popper", "kuhn", "razionalismo", "empirismo",
        "metafisica", "epistemologia", "etica", "imperativo categorico", "sillogismo", "dialettica",
        "stoicismo", "fenomenologia", "ontologia", "esistenzialismo",
    )),
    ("Grammatica", (
        "grammatica", "analisi grammaticale", "analisi logica", "analisi del periodo", "soggetto",
        "predicato", "complemento", "proposizione subordinata", "proposizione coordinata", "congiuntivo",
        "condizionale", "morfologia", "sintassi", "ortografia", "punteggiatura", "apostrofo", "elisione",
    )),
    ("Storia", (
        "impero romano", "medioevo", "rinascimento", "rivoluzione francese", "risorgimento",
        "unità d'italia", "prima guerra mondiale", "seconda guerra mondiale", "guerra fredda",
        "costituzione italiana", "repubblica italiana", "rivoluzione industriale", "illuminismo",
        "scoperta dell'america", "1861", "1789", "1945", "1948", "476",
    )),
    ("Geografia", (
        "capitale", "continente", "penisola", "oceano", "mar mediterraneo", "catena montuosa",
        "alpi", "appennini", "fiume", "confina con", "europa occidentale", "europa meridionale",
        "europa centrale", "regioni italiane", "clima", "arcipelago", "stato insulare",
    )),
    ("Codice", (
        "def ", "return ", "import ", "elif ", "python", "list comprehension", "dizionario",
        "ricorsione", "ricerca binaria", "try:", "except ", "class ", "__init__", "algoritmo",
    )),
)

# Reject obscure minor historical battles/biographies from flooding our 480M memory capacity!
_MINOR_HIST_NOISE_RE = re.compile(
    r"\b(?:fu un (?:cardinale|vescovo|abate|nobile|militare|politico minore|magistrato) del (?:XII|XIII|XIV|XV|XVI|XVII) secolo|"
    r"battaglia minore|scaramuccia del \d{4})\b",
    re.I,
)

# Reject low-IQ Italian web boilerplate (e-commerce, cookie walls, newsletter/footer spam)
_WEB_BOILERPLATE_RE = re.compile(
    r"\b(?:aggiungi al carrello|spedizione gratuita|iva inclusa|cookie policy|politica sulla privacy|"
    r"iscriviti alla newsletter|tutti i diritti riservati|accedi o registrati|termini e condizioni|"
    r"p\.?\s*iva\s*\d{8,}|codice sconto|acquista ora|vai alla cassa)\b",
    re.I,
)


def passes_educational_web_quality_v12(text: str, domain: str = "Cultura") -> bool:
    """Strict educational-prose quality gate for web crawls (`FineWeb2-HQ` / `FineWeb-2 IT`).

    Keeps dense, discursive Italian knowledge articles while rejecting e-commerce, cookie walls,
    link/hashtag spam, and fragmented menu/listicle dumps.
    """
    t = text.strip()
    min_len = 360 if domain != "Cultura" else 600
    if len(t) < min_len:
        return False
    if _WEB_BOILERPLATE_RE.search(t):
        return False
    if t.count("http://") + t.count("https://") > 3 or t.count("#") > 5:
        return False
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    if len(lines) >= 8:
        short_lines = sum(1 for ln in lines if len(ln) < 40)
        if short_lines / len(lines) > 0.55:
            return False
    if domain != "Matematica":
        digit_ratio = sum(ch.isdigit() for ch in t) / max(len(t), 1)
        if digit_ratio > 0.25:
            return False
    return True


def _yield_clean_chunks(text: str, max_chars: int = 4500, max_total_chars: int = 13_500) -> list[str]:
    """Split long encyclopedic/textbook articles on paragraph or sentence boundaries (no mid-word chopping)."""
    t = text.strip()[:max_total_chars]
    if len(t) <= max_chars:
        return [t] if t else []
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for para in re.split(r"\n{2,}|\n", t):
        p = para.strip()
        if not p:
            continue
        if len(p) > max_chars:
            # Split oversized paragraph cleanly on sentence boundaries
            for sent in re.split(r"(?<=[.!?])\s+", p):
                s = sent.strip()
                if not s:
                    continue
                if cur_len + len(s) + 1 > max_chars and cur:
                    chunks.append(" ".join(cur))
                    cur, cur_len = [s[:max_chars]], min(len(s), max_chars)
                else:
                    cur.append(s)
                    cur_len += len(s) + 1
            continue
        if cur_len + len(p) + 2 > max_chars and cur:
            chunks.append("\n".join(cur))
            cur, cur_len = [p], len(p)
        else:
            cur.append(p)
            cur_len += len(p) + 2
    if cur:
        chunks.append("\n".join(cur))
    return [c for c in chunks if len(c) >= 240]


def classify_domain_v12(text: str) -> str:
    """Classify an Italian document into one of the 8 target v12 domains or `'Cultura'`."""
    low = text[:1600].lower()
    best_dom = "Cultura"
    best_hits = 0
    for dom, kws in _DOMAIN_KEYWORDS:
        hits = sum(1 for kw in kws if kw in low)
        if hits > best_hits:
            best_hits = hits
            best_dom = dom
    return best_dom if best_hits >= 2 else "Cultura"


def annotate_paired_parse_batch(
    docs_with_domains: list[tuple[str, str]],
    analyzer: ItalianLinguisticAnalyzerV12,
    parse_ratio: float = 0.12,
    seed: int = 12,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Attach `<REL> <PARSE> Analisi grammaticale | logica | del periodo </PARSE>` to `parse_ratio` of REAL docs!

    Also returns explicit SFT linguistic-analysis Q&A rows mined from those exact real sentences.
    Uses batched spaCy `nlp.pipe` when available for high CPU throughput.
    """
    rng = random.Random(seed)
    out_docs: list[str] = []
    parse_sft_rows: list[dict[str, Any]] = []

    for dom, text in docs_with_domains:
        if dom == "Codice":
            if rng.random() < parse_ratio:
                out_docs.append(build_paired_code_parse_document_v12(text))
                if rng.random() < 0.08 and len(text) <= 900:
                    an = analyze_python_ast_v12(text)
                    parse_sft_rows.append({
                        "prompt": f"Analizza la struttura di questo codice Python:\n```python\n{text.strip()}\n```",
                        "response": an["riepilogo"] + ".",
                        "answerable": True,
                        "source": "python_ast_qa",
                    })
            else:
                out_docs.append(f"[Codice]\n{text.strip()}")
            continue

        tagged = f"[{dom}] {text.strip()}"
        if rng.random() < parse_ratio:
            paired = analyzer.build_paired_parse_document(text, domain_tag=dom)
            out_docs.append(paired)
            # Mine ~15% of parsed docs into explicit SFT analysis Q&A rows!
            if rng.random() < 0.15:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if 25 <= len(s.strip()) <= 180]
                if sents:
                    s0 = sents[0]
                    an = analyzer.analyze_sentence(s0)
                    parse_sft_rows.append({
                        "prompt": f"Fai l'analisi grammaticale, logica e del periodo della frase: \"{s0}\"",
                        "response": (
                            f"Analisi grammaticale: {an['grammaticale']}. "
                            f"Analisi logica: {an['logica']}. "
                            f"Analisi del periodo: {an['periodo']}."
                        ),
                        "answerable": True,
                        "source": "grammar_parse_qa",
                    })
        else:
            out_docs.append(tagged)
    return out_docs, parse_sft_rows


def encode_clusters_v12(tok: ItalianTokenizerV12, clusters: list[list[str]]) -> list[list[int]]:
    """Encode each relational cluster as `[doc_0, <REL>, doc_1, <REL>, ..., doc_k, <END>]`."""
    flat = [d for cl in clusters for d in cl]
    if not flat:
        return []
    enc_all = tok.encode_batch(flat)
    seqs: list[list[int]] = []
    pos = 0
    for cl in clusters:
        seq: list[int] = []
        for _ in cl:
            ids = enc_all[pos]
            pos += 1
            if not ids:
                continue
            if seq:
                seq.append(REL_ID)
            seq.extend(ids)
        if seq:
            seq.append(END_ID)
            seqs.append(seq)
    return seqs


# ---------------------------------------------------------------------------
# 2. Real HuggingFace Streaming Sources (Wikipedia IT Capped, FineWeb-Edu IT, OASST1/2, Aya IT, FineMath)
# ---------------------------------------------------------------------------

def _stream_real_italian_dialogues_hf(max_rows: int = 80_000) -> list[dict[str, Any]]:
    """Reconstruct real multi-turn Italian Botta-e-Risposta dialogues from OASST1/2 & Aya IT + MMMLU IT."""
    try:
        from datasets import load_dataset
    except Exception:
        return []

    out: list[dict[str, Any]] = []

    # 1. OpenAssistant OASST1 & OASST2 Italian (TRUE multi-turn conversation trees!)
    for ds_name in ("OpenAssistant/oasst1", "OpenAssistant/oasst2"):
        try:
            ds = load_dataset(ds_name, split="train")
            by_id: dict[str, dict[str, Any]] = {}
            children: dict[str, list[str]] = {}
            for row in ds:
                if row.get("lang") != "it" or row.get("deleted"):
                    continue
                mid = row["message_id"]
                by_id[mid] = row
                pid = row.get("parent_id")
                if pid:
                    children.setdefault(pid, []).append(mid)
            # Walk Italian chains up to 4 turns with explicit `<TURN>` separator!
            for mid, row in by_id.items():
                if row.get("role") != "assistant":
                    continue
                chain: list[tuple[str, str]] = []
                cur = row
                while cur is not None and len(chain) < 4:
                    if cur.get("role") == "assistant":
                        p_row = by_id.get(cur.get("parent_id") or "")
                        if p_row and p_row.get("role") == "prompter":
                            u_txt = (p_row.get("text") or "").strip()
                            a_txt = (cur.get("text") or "").strip()
                            if 3 <= len(u_txt) <= 450 and 5 <= len(a_txt) <= 800:
                                chain.append((u_txt, a_txt))
                            cur = by_id.get(p_row.get("parent_id") or "")
                            continue
                    break
                if not chain:
                    continue
                chain.reverse()
                hist = " ".join(f"<USER> {u} <ASSISTANT> {a} <TURN>" for u, a in chain[:-1])
                last_u, last_a = chain[-1]
                prompt = f"{hist} {last_u}".strip() if hist else last_u
                out.append({
                    "prompt": prompt,
                    "response": last_a,
                    "answerable": True,
                    "source": "oasst_it_multiturn" if len(chain) > 1 else "oasst_it",
                })
                if len(out) >= max_rows:
                    return out
        except Exception as e:
            print(f"  [WARN] Could not load {ds_name}: {e}", flush=True)

    # 2. CohereForAI/aya_dataset Italian (human-written Italian QA & conversation!)
    try:
        aya = load_dataset("CohereForAI/aya_dataset", split="train", streaming=True)
        for row in aya:
            if row.get("language") != "Italian":
                continue
            u_txt = (row.get("inputs") or "").strip()
            a_txt = (row.get("targets") or "").strip()
            if 5 <= len(u_txt) <= 500 and 10 <= len(a_txt) <= 900:
                out.append({"prompt": u_txt, "response": a_txt, "answerable": True, "source": "aya_it"})
            if len(out) >= max_rows:
                break
    except Exception as e:
        print(f"  [WARN] Could not load aya_dataset: {e}", flush=True)

    return out


def _iter_wiki_it_v12(max_wiki: int, cap_scale: float) -> Iterable[tuple[str, str, bool]]:
    from datasets import load_dataset
    capper = WikiTemplateCapperV12(cap_scale=cap_scale)
    try:
        wiki = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)
        kept_w = 0
        for row in wiki:
            txt = (row.get("text") or "").strip()
            if not passes_italian_style_quality_v12(txt, min_chars=240):
                continue
            if _MINOR_HIST_NOISE_RE.search(txt[:400]):
                continue
            if not capper.allow(txt):
                continue
            dom = classify_domain_v12(txt)
            if dom == "Cultura" and len(txt) < 1200:
                continue
            is_hq = dom in ("Biologia", "Matematica", "Chimica", "Fisica", "Filosofia", "Grammatica", "Storia", "Geografia") and len(txt) >= 500
            for chunk in _yield_clean_chunks(txt, max_chars=4500, max_total_chars=13_500):
                yield dom, chunk, is_hq
                kept_w += 1
                if kept_w >= max_wiki:
                    break
            if kept_w >= max_wiki:
                break
        print(f"  [Wiki IT Capped] kept_chunks={kept_w:,} | summary={capper.summary()}", flush=True)
    except Exception as e:
        print(f"  [WARN] Wikipedia IT stream error: {e}", flush=True)


def _iter_fineweb_hq_it_v12(max_edu: int) -> Iterable[tuple[str, str, bool]]:
    """Stream `epfml/FineWeb2-HQ` (`ita_Latn`, XLM-RoBERTa top-tier knowledge Italian!) first,
    then seamlessly continue with `HuggingFaceFW/fineweb-2` (`ita_Latn`) if more tokens are needed."""
    from datasets import load_dataset
    kept_fw = 0
    sources = (
        ("epfml/FineWeb2-HQ", "ita_Latn", True),
        ("HuggingFaceFW/fineweb-2", "ita_Latn", False),
    )
    for repo_id, cfg_name, is_model_filtered in sources:
        if kept_fw >= max_edu:
            break
        try:
            ds = load_dataset(repo_id, name=cfg_name, split="train", streaming=True)
            src_kept = 0
            for row in ds:
                txt = (row.get("text") or "").strip()
                if not passes_italian_style_quality_v12(txt, min_chars=360):
                    continue
                dom = classify_domain_v12(txt)
                if not passes_educational_web_quality_v12(txt, domain=dom):
                    continue
                is_hq = (dom != "Cultura" and len(txt) >= 600) or (is_model_filtered and len(txt) >= 1400)
                for chunk in _yield_clean_chunks(txt, max_chars=4500, max_total_chars=13_500):
                    yield dom, chunk, is_hq
                    kept_fw += 1
                    src_kept += 1
                    if kept_fw >= max_edu:
                        break
                if kept_fw >= max_edu:
                    break
            print(f"  [{repo_id} {cfg_name}] kept_chunks={src_kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] {repo_id} ({cfg_name}) stream error: {e}", flush=True)


def _iter_finemath_v12(max_math: int) -> Iterable[tuple[str, str, bool]]:
    from datasets import load_dataset
    try:
        fm = load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", streaming=True)
        kept_m = 0
        for row in fm:
            txt = (row.get("text") or "").strip()
            if len(txt) < 280:
                continue
            for chunk in _yield_clean_chunks(txt, max_chars=4000, max_total_chars=12_000):
                yield "Matematica", chunk, True
                kept_m += 1
                if kept_m >= max_math:
                    break
            if kept_m >= max_math:
                break
        print(f"  [FineMath-4plus] kept_chunks={kept_m:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] FineMath-4plus stream error: {e}", flush=True)


def _iter_python_edu_v12(max_code: int) -> Iterable[tuple[str, str, bool]]:
    """Stream AST-verified educational Python 3 code (`[Codice]`):
      1. `nampdn-ai/tiny-codes` (Python subset: textbook-quality problem + clean Python!)
      2. `HuggingFaceTB/smollm-corpus` (`python-edu` if inline `text`/`content` is available)
      3. `codeparrot/codeparrot-clean` (ungated deduplicated Python 3 files, AST-verified!)
    """
    from datasets import load_dataset
    kept_c = 0

    # 1. Textbook-quality Python (`nampdn-ai/tiny-codes`)
    try:
        ds_tc = load_dataset("nampdn-ai/tiny-codes", split="train", streaming=True)
        src_kept = 0
        for row in ds_tc:
            lang = str(row.get("programming_language") or "").lower()
            if lang != "python":
                continue
            raw = (row.get("response") or row.get("code") or "").strip()
            # Extract fenced python code block if present, else validate raw
            m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.S | re.I)
            code = m.group(1).strip() if m else raw
            if not passes_python_code_quality_v12(code):
                continue
            yield "Codice", strip_license_header_v12(code)[:4500], True
            kept_c += 1
            src_kept += 1
            if kept_c >= max_code or src_kept >= 250_000:
                break
        print(f"  [tiny-codes Python] kept={src_kept:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] nampdn-ai/tiny-codes stream error: {e}", flush=True)

    # 2. SmolLM `python-edu` (auto-skips cleanly if parquet rows only contain SWH `blob_id` without inline text!)
    if kept_c < max_code:
        try:
            ds_pe = load_dataset("HuggingFaceTB/smollm-corpus", "python-edu", split="train", streaming=True)
            src_kept = 0
            checked = 0
            for row in ds_pe:
                checked += 1
                code = (row.get("text") or row.get("content") or "").strip()
                if not code:
                    if checked >= 25 and src_kept == 0:
                        print("  [INFO] smollm-corpus/python-edu has no inline text (blob_id only); moving to codeparrot-clean.", flush=True)
                        break
                    continue
                if not passes_python_code_quality_v12(code):
                    continue
                clean = strip_license_header_v12(code)
                for chunk in _yield_clean_chunks(clean, max_chars=4500, max_total_chars=12_000):
                    yield "Codice", chunk, True
                    kept_c += 1
                    src_kept += 1
                    if kept_c >= max_code:
                        break
                if kept_c >= max_code:
                    break
            if src_kept:
                print(f"  [smollm python-edu] kept_chunks={src_kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] smollm-corpus/python-edu stream error: {e}", flush=True)

    # 3. `codeparrot/codeparrot-clean` (ungated deduplicated Python 3 files, AST-verified!)
    if kept_c < max_code:
        try:
            ds_cp = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
            src_kept = 0
            for row in ds_cp:
                code = (row.get("content") or row.get("text") or "").strip()
                if not passes_python_code_quality_v12(code):
                    continue
                clean = strip_license_header_v12(code)
                is_hq = ("def " in clean and ('"""' in clean or "'''" in clean or "class " in clean))
                for chunk in _yield_clean_chunks(clean, max_chars=4500, max_total_chars=12_000):
                    yield "Codice", chunk, is_hq
                    kept_c += 1
                    src_kept += 1
                    if kept_c >= max_code:
                        break
                if kept_c >= max_code:
                    break
            print(f"  [codeparrot-clean Python] kept_chunks={src_kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] codeparrot-clean stream error: {e}", flush=True)


def _stream_pretrain_docs_hf(
    max_wiki: int = 600_000,
    max_edu: int = 25_000_000,
    max_math: int = 1_500_000,
    max_code: int = 2_500_000,
    cap_scale: float = 1.0,
) -> Iterable[tuple[str, str, bool]]:
    """Yield `(domain, text, is_high_iq_anneal)` via **weighted interleaved streaming** across ALL 9 pillars:
      - Curated 9-domain + geo-spatial + Python seeds (yielded first into both Train & High-IQ Anneal)
      - Capped Wikipedia IT (~17%)
      - `epfml/FineWeb2-HQ` IT + `FineWeb-2` IT fallback (~54%)
      - `HuggingFaceTB/finemath` (`finemath-4plus`, ~12.5%)
      - AST-verified Python Edu (`tiny-codes` + `python-edu` + `codeparrot-clean`, ~16.5%)
    Interleaving guarantees the tokenizer, graph-packer windows, val split, and anneal split all receive a balanced mix!
    """
    # 1. Curated seed documents (all 9 domains + geo-spatial mental map + Python, always included in High-IQ!)
    for doc in build_curated_pretrain_docs_v12(include_paired_parse_ratio=0.0, seed=12):
        m = re.match(r"^\[([A-Za-z]+)\]\s*(.*)$", doc, re.S)
        if m:
            yield m.group(1), m.group(2), True
        else:
            yield "Cultura", doc, True

    # 2. Weighted round-robin interleave: 4 Wiki : 13 FineWeb2-HQ : 3 FineMath-4plus : 4 Python-Edu!
    streams: list[tuple[Any, int]] = [
        (iter(_iter_wiki_it_v12(max_wiki=max_wiki, cap_scale=cap_scale)), 4),
        (iter(_iter_fineweb_hq_it_v12(max_edu=max_edu)), 13),
        (iter(_iter_finemath_v12(max_math=max_math)), 3),
        (iter(_iter_python_edu_v12(max_code=max_code)), 4),
    ]
    alive = [True] * len(streams)
    while any(alive):
        for idx, (it, quota) in enumerate(streams):
            if not alive[idx]:
                continue
            for _ in range(quota):
                try:
                    yield next(it)
                except StopIteration:
                    alive[idx] = False
                    break


def build_cloud_corpus_v12(
    out_dir: Path,
    train_target_tokens: int = 11_500_000_000,
    anneal_target_tokens: int = 1_800_000_000,
    val_target_tokens: int = 25_000_000,
    sft_total_rows: int = 400_000,
    dpo_pairs_count: int = 12_000,
    parse_ratio: float = 0.20,
    anneal_parse_ratio: float = 0.45,
    vocab_size: int = 32768,
    pack_window: int = 12_000,
    offline_smoke: bool = False,
    seed: int = 12,
) -> dict[str, Any]:
    """Full CPU-Pod corpus builder writing `pretrain_train.bin`, `pretrain_hq_anneal.bin`, `pretrain_val.bin`,
    `sft_train_v12.jsonl`, `sft_test_v12.jsonl`, `dpo_pairs_v12.jsonl` & `tokenizer_v12.json`!
    Uses the optimal two-tier `<PARSE>` density (`20%` massive train + `45%` High-IQ Anneal, 2 diverse sentences/doc).
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=(not offline_smoke))
    print(f"[Corpus v12] Starting build -> {out_dir} | parser={analyzer.backend} | parse_ratio={parse_ratio:.0%}/{anneal_parse_ratio:.0%}", flush=True)

    # 1. Gather real human Italian dialogues (or offline seeds for smoke test)
    human_rows = [] if offline_smoke else _stream_real_italian_dialogues_hf(max_rows=100_000)

    # 2. Stream & buffer first window to train atomic v12 Rust BPE tokenizer (`vocab=32768`)
    if offline_smoke:
        raw_stream: list[tuple[str, str, bool]] = []
        for doc in build_curated_pretrain_docs_v12(include_paired_parse_ratio=0.0, seed=seed) * 12:
            m = re.match(r"^\[([A-Za-z]+)\]\s*(.*)$", doc, re.S)
            dom, body = (m.group(1), m.group(2)) if m else ("Cultura", doc)
            raw_stream.append((dom, body, True))
        doc_iter = iter(raw_stream)
    else:
        doc_iter = _stream_pretrain_docs_hf()

    tok_samples: list[str] = []
    buffered: list[tuple[str, str, bool]] = []
    tok_sample_cap = 200 if offline_smoke else 250_000
    for item in doc_iter:
        buffered.append(item)
        tok_samples.append(f"[{item[0]}] {item[1]}")
        if len(tok_samples) >= tok_sample_cap:
            break

    tok = ItalianTokenizerV12.train_from_iterator(
        tok_samples + [r["prompt"] + " " + r["response"] for r in human_rows[:20_000]],
        vocab_size=(512 if offline_smoke else vocab_size),
        min_frequency=(1 if offline_smoke else 2),
        prefer_hf=(not offline_smoke),
    )
    if not offline_smoke:
        tok.assert_hf_backend()
    tok.save(out_dir / "tokenizer_v12.json")
    print(f"[Corpus v12] Tokenizer saved: vocab={tok.vocab_size} backend={tok.backend}", flush=True)

    # 3. Graph-Pack into Train / High-IQ Anneal / Val binary shards with 12% Paired Text <-> `<PARSE>`!
    packer = RelationalGraphPackerV11(target_cluster_tokens=1950, max_docs_per_cluster=5, min_sim=0.10, max_sim=0.85)
    train_bin = out_dir / "pretrain_train.bin"
    anneal_bin = out_dir / "pretrain_hq_anneal.bin"
    val_bin = out_dir / "pretrain_val.bin"

    stats: dict[str, int] = dict(train_tokens=0, anneal_tokens=0, val_tokens=0, docs_seen=0, parsed_docs=0)
    domain_counts: dict[str, int] = {}
    mined_parse_sft: list[dict[str, Any]] = []

    def _all_items() -> Iterable[tuple[str, str, bool]]:
        yield from buffered
        yield from doc_iter

    win_train: list[tuple[str, str]] = []
    win_anneal: list[tuple[str, str]] = []

    with open(train_bin, "wb") as f_tr, open(anneal_bin, "wb") as f_an, open(val_bin, "wb") as f_va:
        def _flush_window(win: list[tuple[str, str]], fh, key: str, ratio: float, is_val_split: bool = False) -> None:
            if not win:
                return
            paired_docs, new_sft = annotate_paired_parse_batch(win, analyzer, parse_ratio=ratio, seed=seed + stats["docs_seen"])
            stats["parsed_docs"] += sum("<PARSE>" in d for d in paired_docs)
            mined_parse_sft.extend(new_sft)
            clusters, _ = packer.pack_clusters(paired_docs)
            seqs = encode_clusters_v12(tok, clusters)
            flat_ids: list[int] = []
            val_ids: list[int] = []
            for seq in seqs:
                if is_val_split and stats["val_tokens"] < val_target_tokens and (len(val_ids) < 200_000):
                    val_ids.extend(seq)
                    stats["val_tokens"] += len(seq)
                else:
                    flat_ids.extend(seq)
            if val_ids:
                np.asarray(val_ids, dtype=np.uint16).tofile(f_va)
            if flat_ids:
                np.asarray(flat_ids, dtype=np.uint16).tofile(fh)
                stats[key] += len(flat_ids)
            win.clear()

        for dom, txt, is_hq in _all_items():
            stats["docs_seen"] += 1
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            if stats["train_tokens"] < train_target_tokens:
                win_train.append((dom, txt))
            if is_hq and stats["anneal_tokens"] < anneal_target_tokens:
                win_anneal.append((dom, txt))
            if len(win_train) >= pack_window:
                _flush_window(win_train, f_tr, "train_tokens", ratio=parse_ratio, is_val_split=True)
            if len(win_anneal) >= pack_window:
                _flush_window(win_anneal, f_an, "anneal_tokens", ratio=anneal_parse_ratio, is_val_split=False)
            if stats["docs_seen"] % 50_000 == 0:
                dt = max(1.0, time.perf_counter() - t0)
                print(
                    f"  [Corpus v12] docs={stats['docs_seen']:,} | train={stats['train_tokens']/1e9:.2f}B/{train_target_tokens/1e9:.2f}B "
                    f"| anneal={stats['anneal_tokens']/1e9:.2f}B/{anneal_target_tokens/1e9:.2f}B | parsed={stats['parsed_docs']:,} "
                    f"| {stats['train_tokens']/dt:,.0f} tok/s",
                    flush=True,
                )
            if stats["train_tokens"] >= train_target_tokens and stats["anneal_tokens"] >= anneal_target_tokens:
                break

        _flush_window(win_train, f_tr, "train_tokens", ratio=parse_ratio, is_val_split=True)
        _flush_window(win_anneal, f_an, "anneal_tokens", ratio=anneal_parse_ratio, is_val_split=False)

    # 4. Build Stratified SFT (68% Natural/Multi-Turn/Botta-e-Risposta/Parse-QA vs 32% Unified Formal Tools!) + DPO
    all_ext = human_rows + mined_parse_sft
    sft_train = build_stratified_sft_v12(total_rows=sft_total_rows, seed=seed, external_human_rows=all_ext)
    sft_test = build_stratified_sft_v12(total_rows=min(1000, max(50, sft_total_rows // 20)), seed=seed + 999, external_human_rows=all_ext)
    dpo_pairs = build_dpo_pairs_v12(count=dpo_pairs_count, seed=seed + 500)

    save_jsonl_v12(sft_train, out_dir / "sft_train_v12.jsonl")
    save_jsonl_v12(sft_test, out_dir / "sft_test_v12.jsonl")
    save_jsonl_v12(dpo_pairs, out_dir / "dpo_pairs_v12.jsonl")

    manifest = dict(
        version="v12-Frontier-13.3B-FineWeb2HQ-PythonEdu-PARSE",
        vocab_size=tok.vocab_size,
        tokenizer_backend=tok.backend,
        parser_backend=analyzer.backend,
        stats=stats,
        domain_counts=domain_counts,
        sft_train_count=len(sft_train),
        sft_test_count=len(sft_test),
        dpo_pairs_count=len(dpo_pairs),
        mined_parse_sft_count=len(mined_parse_sft),
        seconds=round(time.perf_counter() - t0, 1),
    )
    (out_dir / "manifest_v12.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Corpus v12] DONE in {manifest['seconds']}s | stats={stats} | domains={domain_counts}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NeuroSleep v12-Frontier 13.3B FineWeb2-HQ + Python-Edu Graph-Packed Corpus (CPU Pod Optimized)")
    ap.add_argument("--out", type=Path, default=Path("data_v12"))
    ap.add_argument("--train-tokens", type=int, default=11_500_000_000)
    ap.add_argument("--anneal-tokens", type=int, default=1_800_000_000)
    ap.add_argument("--val-tokens", type=int, default=25_000_000)
    ap.add_argument("--sft-rows", type=int, default=400_000)
    ap.add_argument("--dpo-pairs", type=int, default=12_000)
    ap.add_argument("--parse-ratio", type=float, default=0.20)
    ap.add_argument("--anneal-parse-ratio", type=float, default=0.45)
    ap.add_argument("--offline-smoke", action="store_true")
    args = ap.parse_args()
    build_cloud_corpus_v12(
        out_dir=args.out,
        train_target_tokens=args.train_tokens,
        anneal_target_tokens=args.anneal_tokens,
        val_target_tokens=args.val_tokens,
        sft_total_rows=args.sft_rows,
        dpo_pairs_count=args.dpo_pairs,
        parse_ratio=args.parse_ratio,
        anneal_parse_ratio=args.anneal_parse_ratio,
        offline_smoke=args.offline_smoke,
    )


if __name__ == "__main__":
    main()
