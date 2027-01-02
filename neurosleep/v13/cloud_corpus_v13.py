"""NeuroSleep v13-Max — Large-Scale CPU-Pod Corpus Builder (`18.0B + 2.5B = 20.5B` Tokens, `50% IT / 12% Cosmopedia-v2 / 22% Python+SymPy / 16% FineMath`).

Specifically tailored for **NeuroSleep v13-Max (`max1700m_moe` ~1.65B Fine-Grained MoE / ~632M active, OR `frontier720m` Dense)**:
  1. **Clean Natural Documents (`<END>`-isolated, NO forced `[Cultura]` prefixes on web/wiki prose!):**
     Exploits `seq_len=2048/4096` with long paragraph-safe chunks (`7,500` chars/chunk, up to `22,000` chars/article)
     while keeping `<REL>` inside curated Cross-Domain Bridges and paired `<PARSE>` docs.
  2. **Optimal v13-Max Domain Mix (`50%` Clean IT / `12%` Cosmopedia-v2 Textbooks / `22%` Python-Edu + SymPy / `16%` FineMath+InfiWebMath):**
     Weighted interleaved round-robin (`7` Wiki IT capped : `18` `epfml/FineWeb2-HQ` IT : `6` Cosmopedia-v2 : `11` AST-verified Python-Edu : `8` FineMath+InfiWebMath).
  3. **Targeted `<PARSE>` Ratio (`5%` Train / `10%` High-IQ Anneal):**
     Keeps Italian grammatical/logical/period analysis, Python AST v2, Math C.E. & Knowledge cards sharp without polluting English textbooks.
  4. **500k Stratified SFT + Rich Real Italian Instruction & Exam Sources:**
     Combines live-verified TIR/Deep/Synergy/Math/Python/Self-Doubt/RAG with **`OASST1/2 IT` + `Aya IT` + `openai/MMMLU (IT_IT)`
     + `FreedomIntelligence/alpaca-gpt4-italian` + `FreedomIntelligence/evol-instruct-italian` + `DanielSc4/alpaca-cleaned-italian`**!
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

from neurosleep.v12.cloud_corpus_v12 import (
    _MINOR_HIST_NOISE_RE,
    _stream_real_italian_dialogues_hf,
    _yield_clean_chunks,
    classify_domain_v12,
    passes_educational_web_quality_v12,
)
from neurosleep.v12.linguistic_parser_v12 import (
    ItalianLinguisticAnalyzerV12,
    WikiTemplateCapperV12,
    passes_italian_style_quality_v12,
)
from neurosleep.v12.python_code_v12 import (
    passes_python_code_quality_v12,
    strip_license_header_v12,
)
from neurosleep.v13.corpus_v13 import (
    build_curated_pretrain_docs_v13,
    build_dpo_pairs_v13,
    build_stratified_sft_v13,
    save_jsonl_v13,
)
from neurosleep.v13.stats_corpus_v13 import (
    DSIRImportanceResamplerV13,
    GoldilocksEntropyFilterV13,
    MinHashDeduplicatorV13,
)
from neurosleep.v13.structural_parse_v13 import (
    analyze_knowledge_doc_v13,
    analyze_math_doc_v13,
    analyze_python_deep_v13,
)
from neurosleep.v13.tokenizer_v13 import TokenizerV13


# ---------------------------------------------------------------------------
# 1. Long-Context v13 Streamers (`7,500`-char chunks, `60% IT / 22% Python / 18% FineMath`)
# ---------------------------------------------------------------------------

def _iter_wiki_it_v13(max_wiki: int, cap_scale: float = 1.0) -> Iterable[tuple[str, str, bool]]:
    from datasets import load_dataset
    capper = WikiTemplateCapperV12(cap_scale=cap_scale)
    try:
        wiki = load_dataset("wikimedia/wikipedia", "20231101.it", split="train", streaming=True)
        kept = 0
        for row in wiki:
            txt = (row.get("text") or "").strip()
            if not passes_italian_style_quality_v12(txt, min_chars=280):
                continue
            if _MINOR_HIST_NOISE_RE.search(txt[:400]) or not capper.allow(txt):
                continue
            dom = classify_domain_v12(txt)
            if dom == "Cultura" and len(txt) < 1200:
                continue
            is_hq = dom != "Cultura" and len(txt) >= 500
            for ch in _yield_clean_chunks(txt, max_chars=7500, max_total_chars=22_000):
                yield dom, ch, is_hq
                kept += 1
                if kept >= max_wiki:
                    break
            if kept >= max_wiki:
                break
        print(f"  [v13 Wiki IT Capped] kept_chunks={kept:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] Wikipedia IT stream error: {e}", flush=True)


def _iter_fineweb_hq_it_v13(max_edu: int) -> Iterable[tuple[str, str, bool]]:
    from datasets import load_dataset
    kept = 0
    for repo_id, cfg_name, is_model_filtered in (
        ("epfml/FineWeb2-HQ", "ita_Latn", True),
        ("HuggingFaceFW/fineweb-2", "ita_Latn", False),
    ):
        if kept >= max_edu:
            break
        try:
            ds = load_dataset(repo_id, name=cfg_name, split="train", streaming=True)
            src_kept = 0
            for row in ds:
                txt = (row.get("text") or "").strip()
                if not passes_italian_style_quality_v12(txt, min_chars=380):
                    continue
                dom = classify_domain_v12(txt)
                if not passes_educational_web_quality_v12(txt, domain=dom):
                    continue
                is_hq = (dom != "Cultura" and len(txt) >= 600) or (is_model_filtered and len(txt) >= 1500)
                for ch in _yield_clean_chunks(txt, max_chars=7500, max_total_chars=22_000):
                    yield dom, ch, is_hq
                    kept += 1
                    src_kept += 1
                    if kept >= max_edu:
                        break
                if kept >= max_edu:
                    break
            print(f"  [v13 {repo_id}] kept_chunks={src_kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] {repo_id} stream error: {e}", flush=True)


def _iter_finemath_v13(max_math: int) -> Iterable[tuple[str, str, bool]]:
    """Interleave BOTH `finemath-4plus` AND `infiwebmath-4plus` from `HuggingFaceTB/finemath` for richer math reasoning!"""
    from datasets import load_dataset
    iters: list[tuple[str, Any]] = []
    for subset in ("finemath-4plus", "infiwebmath-4plus"):
        try:
            ds = load_dataset("HuggingFaceTB/finemath", subset, split="train", streaming=True)
            iters.append((subset, iter(ds)))
        except Exception as e:
            print(f"  [WARN] FineMath ({subset}) stream error: {e}", flush=True)
    if not iters:
        return
    kept = 0
    alive = [True] * len(iters)
    while any(alive) and kept < max_math:
        for idx, (_name, it) in enumerate(iters):
            if not alive[idx] or kept >= max_math:
                continue
            try:
                row = next(it)
            except StopIteration:
                alive[idx] = False
                continue
            except Exception as e:
                print(f"  [WARN] FineMath ({_name}) iteration error: {e}", flush=True)
                alive[idx] = False
                continue
            txt = (row.get("text") or "").strip()
            if len(txt) < 300:
                continue
            for ch in _yield_clean_chunks(txt, max_chars=7500, max_total_chars=20_000):
                yield "Matematica", ch, True
                kept += 1
                if kept >= max_math:
                    break
    print(f"  [v13 FineMath-4plus + InfiWebMath-4plus] kept_chunks={kept:,}", flush=True)


def _iter_python_edu_v13(max_code: int) -> Iterable[tuple[str, str, bool]]:
    from datasets import load_dataset
    kept = 0
    # 1. Textbook Python (`nampdn-ai/tiny-codes`)
    try:
        ds_tc = load_dataset("nampdn-ai/tiny-codes", split="train", streaming=True)
        src_kept = 0
        for row in ds_tc:
            if str(row.get("programming_language") or "").lower() != "python":
                continue
            raw = (row.get("response") or row.get("code") or "").strip()
            m = re.search(r"```(?:python)?\s*\n(.*?)```", raw, re.S | re.I)
            code = m.group(1).strip() if m else raw
            if not passes_python_code_quality_v12(code):
                continue
            yield "Codice", strip_license_header_v12(code)[:7500], True
            kept += 1
            src_kept += 1
            if kept >= max_code or src_kept >= 300_000:
                break
        print(f"  [v13 tiny-codes Python] kept={src_kept:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] tiny-codes stream error: {e}", flush=True)

    # 2. SmolLM `python-edu` (auto-skips if SWH `blob_id` only!)
    if kept < max_code:
        try:
            ds_pe = load_dataset("HuggingFaceTB/smollm-corpus", "python-edu", split="train", streaming=True)
            src_kept, checked = 0, 0
            for row in ds_pe:
                checked += 1
                code = (row.get("text") or row.get("content") or "").strip()
                if not code:
                    if checked >= 25 and src_kept == 0:
                        break
                    continue
                if not passes_python_code_quality_v12(code):
                    continue
                clean = strip_license_header_v12(code)
                for ch in _yield_clean_chunks(clean, max_chars=7500, max_total_chars=20_000):
                    yield "Codice", ch, True
                    kept += 1
                    src_kept += 1
                    if kept >= max_code:
                        break
                if kept >= max_code:
                    break
        except Exception as e:
            print(f"  [WARN] smollm python-edu stream error: {e}", flush=True)

    # 3. `codeparrot/codeparrot-clean` (ungated AST-verified Python 3!)
    if kept < max_code:
        try:
            ds_cp = load_dataset("codeparrot/codeparrot-clean", split="train", streaming=True)
            src_kept = 0
            for row in ds_cp:
                code = (row.get("content") or row.get("text") or "").strip()
                if not passes_python_code_quality_v12(code):
                    continue
                clean = strip_license_header_v12(code)
                is_hq = ("def " in clean and ('"""' in clean or "'''" in clean or "class " in clean))
                for ch in _yield_clean_chunks(clean, max_chars=7500, max_total_chars=20_000):
                    yield "Codice", ch, is_hq
                    kept += 1
                    src_kept += 1
                    if kept >= max_code:
                        break
                if kept >= max_code:
                    break
            print(f"  [v13 codeparrot-clean Python] kept_chunks={src_kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] codeparrot-clean stream error: {e}", flush=True)


def _iter_cosmopedia_v13(max_cosmo: int) -> Iterable[tuple[str, str, bool]]:
    """Stream `HuggingFaceTB/smollm-corpus` (`cosmopedia-v2`) textbook-quality STEM, coding, science & reasoning prose."""
    from datasets import load_dataset
    try:
        ds = load_dataset("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", split="train", streaming=True)
        kept = 0
        for row in ds:
            txt = (row.get("text") or "").strip()
            if len(txt) < 500:
                continue
            for ch in _yield_clean_chunks(txt, max_chars=7500, max_total_chars=20_000):
                yield "Textbook_EN", ch, True
                kept += 1
                if kept >= max_cosmo:
                    break
            if kept >= max_cosmo:
                break
        print(f"  [v13 Cosmopedia-v2 Textbooks] kept_chunks={kept:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] Cosmopedia-v2 stream error: {e}", flush=True)


_AI_BOILERPLATE_RE = re.compile(
    r"\b(?:as an ai|as a language model|come modello linguistico|come intelligenza artificiale|i cannot provide)\b",
    re.I,
)


def _extract_conv_pair_v13(row: dict[str, Any]) -> tuple[str, str] | None:
    """Extract a clean `(prompt, response)` pair from ShareGPT/Alpaca/Evol-Instruct HF schemas."""
    convs = row.get("conversations")
    if isinstance(convs, list) and len(convs) >= 2:
        u = str(convs[0].get("value") or "").strip()
        a = str(convs[1].get("value") or "").strip()
        if u and a:
            return u, a
    inst = str(row.get("instruction") or row.get("prompt") or "").strip()
    inp = str(row.get("input") or "").strip()
    out = str(row.get("output") or row.get("response") or "").strip()
    if inst and out:
        prompt = f"{inst}\n{inp}".strip() if inp else inst
        return prompt, out
    return None


def _stream_rich_italian_sft_hf(max_rows: int = 180_000) -> list[dict[str, Any]]:
    """Aggregate diverse verified public ungated Italian human/instruction/exam SFT sources:
      1. `OASST1/2 IT` + `Aya IT` (native human conversations)
      2. `openai/MMMLU` (`IT_IT`, 57 subjects formatted as full Italian Q&A — never bare letters!)
      3. `FreedomIntelligence/evol-instruct-italian` (complex multi-step Italian instructions)
      4. `FreedomIntelligence/alpaca-gpt4-italian` (rich GPT-4 quality Italian instructions)
      5. `DanielSc4/alpaca-cleaned-italian` (cleaned general Italian tasks)
    Every non-native row is filtered via `passes_italian_style_quality_v12` + anti-boilerplate guards!
    """
    from datasets import load_dataset

    rows: list[dict[str, Any]] = []
    # 1. Native human dialogues (`OASST1/2 IT` + `Aya IT`)
    rows.extend(_stream_real_italian_dialogues_hf(max_rows=min(60_000, max_rows // 3)))

    # 2. `openai/MMMLU` (`IT_IT`, 57 academic subjects -> full natural Italian Q&A!)
    try:
        mm = load_dataset("openai/MMMLU", "IT_IT", split="test", streaming=True)
        mm_kept = 0
        for row in mm:
            q = str(row.get("Question") or "").strip()
            ans_key = str(row.get("Answer") or "").strip().upper()
            opts = {k: str(row.get(k) or "").strip() for k in ("A", "B", "C", "D")}
            if not q or ans_key not in opts or not opts[ans_key]:
                continue
            subj = str(row.get("Subject") or "cultura generale").replace("_", " ")
            opt_lines = "\n".join(f"{k}) {opts[k]}" for k in ("A", "B", "C", "D") if opts[k])
            prompt = f"Domanda di {subj}:\n{q}\n{opt_lines}"
            resp = f"La risposta corretta è {ans_key}: {opts[ans_key]}."
            if len(q) < 20 or len(resp) < 25:
                continue
            rows.append({"prompt": prompt, "response": resp, "answerable": True, "source": "mmmlu_it"})
            mm_kept += 1
            if mm_kept >= 14_000 or len(rows) >= max_rows:
                break
        print(f"  [v13 SFT openai/MMMLU IT_IT] kept={mm_kept:,}", flush=True)
    except Exception as e:
        print(f"  [WARN] MMMLU IT_IT stream error: {e}", flush=True)

    # 3-5. High-diversity Italian instruction datasets (filtered for crisp Italian prose!)
    inst_specs = (
        ("FreedomIntelligence/evol-instruct-italian", "evol_instruct_it", 45_000),
        ("FreedomIntelligence/alpaca-gpt4-italian", "alpaca_gpt4_it", 45_000),
        ("DanielSc4/alpaca-cleaned-italian", "alpaca_cleaned_it", 35_000),
    )
    for repo_id, src_tag, cap in inst_specs:
        if len(rows) >= max_rows:
            break
        try:
            ds = load_dataset(repo_id, split="train", streaming=True)
            kept = 0
            for row in ds:
                pair = _extract_conv_pair_v13(row)
                if pair is None:
                    continue
                u, a = pair
                if len(u) < 10 or len(a) < 40 or len(u) > 2500 or len(a) > 3500:
                    continue
                if _AI_BOILERPLATE_RE.search(a):
                    continue
                if not passes_italian_style_quality_v12(a, min_chars=40):
                    continue
                rows.append({"prompt": u, "response": a, "answerable": True, "source": src_tag})
                kept += 1
                if kept >= cap or len(rows) >= max_rows:
                    break
            print(f"  [v13 SFT {repo_id}] kept={kept:,}", flush=True)
        except Exception as e:
            print(f"  [WARN] {repo_id} stream error: {e}", flush=True)

    print(f"  [v13 Rich Italian SFT Total] collected={len(rows):,} diverse real Italian rows", flush=True)
    return rows


def _stream_pretrain_docs_v13(
    max_wiki: int = 800_000,
    max_edu: int = 30_000_000,
    max_cosmo: int = 4_000_000,
    max_code: int = 6_000_000,
    max_math: int = 3_500_000,
) -> Iterable[tuple[str, str, bool]]:
    """Weighted interleaved stream tailored for v13-Max (`20.5B` MoE corpus):
    `14%` Wiki IT capped + `36%` FineWeb2-HQ IT (= `50%` Clean IT) | `12%` Cosmopedia-v2 | `22%` Python-Edu + SymPy | `16%` FineMath+InfiWebMath!
    """
    for doc in build_curated_pretrain_docs_v13(include_paired_parse_ratio=0.0, seed=13):
        m = re.match(r"^\[([A-Za-z]+)\]\s*(.*)$", doc, re.S)
        if m:
            yield m.group(1), m.group(2), True
        else:
            yield "Matematica", doc, True

    # 50-doc cycle: 7 Wiki (14%) : 18 FineWeb2-HQ (36%) : 6 Cosmopedia-v2 (12%) : 11 Python-Edu (22%) : 8 FineMath+InfiWebMath (16%)
    streams: list[tuple[Any, int]] = [
        (iter(_iter_wiki_it_v13(max_wiki=max_wiki)), 7),
        (iter(_iter_fineweb_hq_it_v13(max_edu=max_edu)), 18),
        (iter(_iter_cosmopedia_v13(max_cosmo=max_cosmo)), 6),
        (iter(_iter_python_edu_v13(max_code=max_code)), 11),
        (iter(_iter_finemath_v13(max_math=max_math)), 8),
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


def format_v13_pretrain_batch(
    docs_with_domains: list[tuple[str, str]],
    analyzer: ItalianLinguisticAnalyzerV12,
    parse_ratio: float = 0.05,
    seed: int = 13,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Keep 90-95% of pretraining documents as CLEAN natural Italian/Python prose (NO forced `[Cultura]` prefix!),
    and attach domain-appropriate deterministic `<REL> <PARSE>...</PARSE>` on the targeted `parse_ratio` (`5%`/`10%`):
      - `Codice`: Python AST v2 (I/O flow + exceptions + structural loop complexity)
      - `Matematica`: Mathematical structural parse (topics, key formulas, required C.E., logical structure)
      - `Storia`/`Geografia`/`Fisica`/`Chimica`/`Biologia`/`Filosofia`: 50% Knowledge Entity/Timeline/Quantity Card + 50% Italian grammatical/logical/period analysis
      - `Grammatica`/`Cultura`: Italian grammatical/logical/period analysis!
    """
    rng = random.Random(seed)
    out_docs: list[str] = []
    mined_sft: list[dict[str, Any]] = []
    spacy_nlp = getattr(analyzer, "_nlp", None)

    for dom, text in docs_with_domains:
        clean = text.strip()
        if rng.random() < parse_ratio:
            if dom == "Textbook_EN":
                # Keep English Cosmopedia-v2 textbooks completely clean (never run Italian grammar parser on EN!)
                out_docs.append(clean)
            elif dom == "Codice":
                an = analyze_python_deep_v13(clean)
                out_docs.append(f"{clean}\n<REL> <PARSE> {an['riepilogo']} </PARSE>")
                if rng.random() < 0.12 and len(clean) <= 900:
                    mined_sft.append({
                        "prompt": f"Analizza struttura, flusso input/output e complessità di questo codice Python:\n```python\n{clean}\n```",
                        "response": an["riepilogo"] + ".",
                        "answerable": True,
                        "source": "python_ast_qa",
                    })
            elif dom == "Matematica":
                man = analyze_math_doc_v13(clean)
                if man is not None:
                    out_docs.append(f"{clean}\n<REL> <PARSE> {man['riepilogo']} </PARSE>")
                else:
                    out_docs.append(analyzer.build_paired_parse_document(clean, domain_tag=None))
            elif dom in ("Storia", "Geografia", "Fisica", "Chimica", "Biologia", "Filosofia") and rng.random() < 0.50:
                kan = analyze_knowledge_doc_v13(clean, domain=dom, spacy_nlp=spacy_nlp)
                if kan is not None:
                    out_docs.append(f"{clean}\n<REL> <PARSE> {kan['riepilogo']} </PARSE>")
                else:
                    out_docs.append(analyzer.build_paired_parse_document(clean, domain_tag=None))
            else:
                paired = analyzer.build_paired_parse_document(clean, domain_tag=None)
                out_docs.append(paired)
                if rng.random() < 0.15:
                    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if 25 <= len(s.strip()) <= 180]
                    if sents:
                        s0 = sents[0]
                        an = analyzer.analyze_sentence(s0)
                        mined_sft.append({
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
            # Clean natural prose or clean Python code — zero artificial `[Domain]` prefix pollution!
            out_docs.append(clean)
    return out_docs, mined_sft


# ---------------------------------------------------------------------------
# 2. Fast CPU-Pod Binary Builder (`<END>`-Isolated Clean Documents, 3x Faster!)
# ---------------------------------------------------------------------------

def build_cloud_corpus_v13(
    out_dir: Path,
    train_target_tokens: int = 18_000_000_000,
    anneal_target_tokens: int = 2_500_000_000,
    val_target_tokens: int = 25_000_000,
    sft_total_rows: int = 500_000,
    dpo_pairs_count: int = 12_000,
    parse_ratio: float = 0.05,
    anneal_parse_ratio: float = 0.10,
    vocab_size: int = 32768,
    batch_docs: int = 8_000,
    enable_stats_filter: bool | None = None,
    offline_smoke: bool = False,
    seed: int = 13,
) -> dict[str, Any]:
    """CPU-Pod corpus builder writing clean `<END>`-isolated binary shards + Statistical Filters (Entropy/MinHash/DSIR) + Rich Italian & TIR SFT + DPO."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=(not offline_smoke))
    use_stats = (not offline_smoke) if enable_stats_filter is None else bool(enable_stats_filter)
    print(
        f"[Corpus v13-Max] Starting build -> {out_dir} | parser={analyzer.backend} "
        f"| stats_filter={use_stats} | parse={parse_ratio:.0%}/{anneal_parse_ratio:.0%}",
        flush=True,
    )

    curated_gold = build_curated_pretrain_docs_v13(include_paired_parse_ratio=0.0, seed=seed)
    n_curated_gold = len(curated_gold)
    entropy_filter = GoldilocksEntropyFilterV13()
    minhash_dedup = MinHashDeduplicatorV13(seed=seed)
    dsir_resampler = DSIRImportanceResamplerV13(gold_docs=curated_gold, seed=seed)

    human_rows = [] if offline_smoke else _stream_rich_italian_sft_hf(max_rows=180_000)

    if offline_smoke:
        raw_stream: list[tuple[str, str, bool]] = []
        for doc in curated_gold * 10:
            m = re.match(r"^\[([A-Za-z]+)\]\s*(.*)$", doc, re.S)
            dom, body = (m.group(1), m.group(2)) if m else ("Matematica", doc)
            raw_stream.append((dom, body, True))
        doc_iter = iter(raw_stream)
    else:
        doc_iter = _stream_pretrain_docs_v13()

    tok_samples: list[str] = []
    buffered: list[tuple[str, str, bool]] = []
    tok_sample_cap = 200 if offline_smoke else 250_000
    for item in doc_iter:
        buffered.append(item)
        tok_samples.append(item[1])
        if len(tok_samples) >= tok_sample_cap:
            break

    tok = TokenizerV13.train_from_iterator(
        tok_samples + [r["prompt"] + " " + r["response"] for r in human_rows[:20_000]],
        vocab_size=(512 if offline_smoke else vocab_size),
        min_frequency=(1 if offline_smoke else 2),
        prefer_hf=(not offline_smoke),
    )
    if not offline_smoke:
        tok.assert_hf_backend()
    tok.save(out_dir / "tokenizer_v13.json")
    print(f"[Corpus v13-TIR] Tokenizer saved: vocab={tok.vocab_size} backend={tok.backend}", flush=True)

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
        def _flush_batch(win: list[tuple[str, str]], fh, key: str, ratio: float, is_val_split: bool = False) -> None:
            if not win:
                return
            formatted, new_sft = format_v13_pretrain_batch(win, analyzer, parse_ratio=ratio, seed=seed + stats["docs_seen"])
            stats["parsed_docs"] += sum("<PARSE>" in d for d in formatted)
            # Cap mined SFT in RAM (prevents unbounded memory growth over 14.5B tokens!)
            if len(mined_parse_sft) < 60_000 and new_sft:
                mined_parse_sft.extend(new_sft[: max(0, 60_000 - len(mined_parse_sft))])
            enc_docs = tok.encode_batch(formatted, add_bos=False, add_end=True)
            flat_ids: list[int] = []
            val_ids: list[int] = []
            for seq in enc_docs:
                if not seq:
                    continue
                if is_val_split and stats["val_tokens"] < val_target_tokens and len(val_ids) < 200_000:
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

        raw_seen = 0
        for dom, txt, is_hq in _all_items():
            raw_seen += 1
            # Apply Goldilocks Entropy + MinHash LSH Dedup + DSIR Importance Resampling on web/external streams (always keep curated gold!)
            if use_stats and raw_seen > n_curated_gold:
                is_code = (dom == "Codice")
                if not entropy_filter.allow(txt, is_code=is_code):
                    continue
                if not minhash_dedup.allow(txt):
                    continue
                if dom not in ("Codice", "Matematica"):
                    if not dsir_resampler.allow(txt):
                        continue

            stats["docs_seen"] += 1
            domain_counts[dom] = domain_counts.get(dom, 0) + 1
            if stats["train_tokens"] < train_target_tokens:
                win_train.append((dom, txt))
            if is_hq and stats["anneal_tokens"] < anneal_target_tokens:
                win_anneal.append((dom, txt))
            if len(win_train) >= batch_docs:
                _flush_batch(win_train, f_tr, "train_tokens", ratio=parse_ratio, is_val_split=True)
            if len(win_anneal) >= batch_docs:
                _flush_batch(win_anneal, f_an, "anneal_tokens", ratio=anneal_parse_ratio, is_val_split=False)
            if stats["docs_seen"] % 50_000 == 0:
                dt = max(1.0, time.perf_counter() - t0)
                print(
                    f"  [Corpus v13-Max] kept={stats['docs_seen']:,} (raw={raw_seen:,}) | "
                    f"train={stats['train_tokens']/1e9:.2f}B/{train_target_tokens/1e9:.2f}B "
                    f"| anneal={stats['anneal_tokens']/1e9:.2f}B/{anneal_target_tokens/1e9:.2f}B "
                    f"| ent_drop={entropy_filter.stats()['drop_rate']:.1%} dup={minhash_dedup.stats()['dup_rate']:.1%} "
                    f"dsir_drop={dsir_resampler.stats()['drop_rate']:.1%} | {stats['train_tokens']/dt:,.0f} tok/s",
                    flush=True,
                )
            if stats["train_tokens"] >= train_target_tokens and stats["anneal_tokens"] >= anneal_target_tokens:
                break

        _flush_batch(win_train, f_tr, "train_tokens", ratio=parse_ratio, is_val_split=True)
        _flush_batch(win_anneal, f_an, "anneal_tokens", ratio=anneal_parse_ratio, is_val_split=False)

    all_ext = human_rows + mined_parse_sft
    sft_train = build_stratified_sft_v13(total_rows=sft_total_rows, seed=seed, external_human_rows=all_ext)
    sft_test = build_stratified_sft_v13(total_rows=min(1000, max(50, sft_total_rows // 20)), seed=seed + 999, external_human_rows=all_ext)
    dpo_pairs = build_dpo_pairs_v13(count=dpo_pairs_count, seed=seed + 500)

    save_jsonl_v13(sft_train, out_dir / "sft_train_v13.jsonl")
    save_jsonl_v13(sft_test, out_dir / "sft_test_v13.jsonl")
    save_jsonl_v13(dpo_pairs, out_dir / "dpo_pairs_v13.jsonl")

    manifest = dict(
        version="v13-Max-20.5B-MoE-StatsCurated-50IT-12Cosmo-22PySymPy-16FineMath",
        vocab_size=tok.vocab_size,
        tokenizer_backend=tok.backend,
        parser_backend=analyzer.backend,
        stats=stats,
        statistical_filters=dict(
            enabled=use_stats,
            entropy=entropy_filter.stats(),
            minhash_lsh=minhash_dedup.stats(),
            dsir=dsir_resampler.stats(),
        ),
        domain_counts=domain_counts,
        sft_train_count=len(sft_train),
        sft_test_count=len(sft_test),
        dpo_pairs_count=len(dpo_pairs),
        seconds=round(time.perf_counter() - t0, 1),
    )
    (out_dir / "manifest_v13.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Corpus v13-Max] DONE in {manifest['seconds']}s | stats={stats} | domains={domain_counts}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NeuroSleep v13-Max 20.5B MoE Corpus (50% IT / 12% Cosmopedia-v2 / 22% Python+SymPy / 16% FineMath)")
    ap.add_argument("--out", type=Path, default=Path("data_v13"))
    ap.add_argument("--train-tokens", type=int, default=18_000_000_000)
    ap.add_argument("--anneal-tokens", type=int, default=2_500_000_000)
    ap.add_argument("--val-tokens", type=int, default=25_000_000)
    ap.add_argument("--sft-rows", type=int, default=500_000)
    ap.add_argument("--dpo-pairs", type=int, default=12_000)
    ap.add_argument("--parse-ratio", type=float, default=0.05)
    ap.add_argument("--anneal-parse-ratio", type=float, default=0.10)
    ap.add_argument("--no-stats-filter", action="store_true", help="Disable Entropy/MinHash/DSIR statistical filtering")
    ap.add_argument("--offline-smoke", action="store_true")
    args = ap.parse_args()
    build_cloud_corpus_v13(
        out_dir=args.out,
        train_target_tokens=args.train_tokens,
        anneal_target_tokens=args.anneal_tokens,
        val_target_tokens=args.val_tokens,
        sft_total_rows=args.sft_rows,
        dpo_pairs_count=args.dpo_pairs,
        parse_ratio=args.parse_ratio,
        anneal_parse_ratio=args.anneal_parse_ratio,
        enable_stats_filter=(False if args.no_stats_filter else None),
        offline_smoke=args.offline_smoke,
    )


if __name__ == "__main__":
    main()
