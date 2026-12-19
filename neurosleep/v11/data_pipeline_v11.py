"""NeuroSleep v11 — High-Quality 400M+ Token Italian Data Pipeline (Quality-Filtered + Cross-Fact Relational + uint16 Memmap).

Downloads, filters (Phi / FineWeb-Edu quality gate), deduplicates, builds Cross-Fact Encyclopedic Synthesis
pairs, trains the `16,384` atomic-digit Italian BPE tokenizer, and writes zero-RAM `numpy.memmap` `uint16` shards!

Sources:
  1. `HuggingFaceFW/fineweb-2` (`ita_Latn`) — strictly filtered for educational/explanatory Italian quality.
  2. `wikimedia/wikipedia` (`20231101.it`) — ONLY long, rich articles (`>= 1500` chars, ZERO municipality/frazione stubs!)
     + **Cross-Fact Synthesis**: pairs related Wikipedia articles (`Roma` + `Lazio` + `Italia`) with `<FACT>/<REL>`!
  3. Local `data_raw_it/` curated books & conoscenza PDFs/TXTs.
  4. `relational_compiler_v11.py` — Compositional Relational Graph/AST dataset (entity binding, transitivity,
     causality, word-numbers, implicit quantifiers, decimals, negated instructions, epistemic honesty, multi-tool).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import requests

from neurosleep.v11.relational_compiler_v11 import build_relational_dataset_v11
from neurosleep.v11.tokenizer_v11 import END_ID, ItalianTokenizerV11, normalize_input_v11

# Strict anti-stub & anti-boilerplate patterns (FineWeb-Edu + Wikipedia Quality Gate)
_WIKI_STUB_RE = re.compile(
    r"\b(?:è un comune italiano|è una frazione|è un comune francese|è un comune spagnolo|"
    r"è un comune tedesco|è un comune svizzero|è una località|è un census-designated|"
    r"è un asteroide della fascia principale|può riferirsi a:)\b",
    flags=re.IGNORECASE,
)
_WEB_BOILERPLATE_RE = re.compile(
    r"\b(?:cookie policy|privacy policy|tutti i diritti riservati|accetta tutti i cookie|"
    r"iscriviti alla newsletter|aggiungi al carrello|accedi o registrati|termini e condizioni|"
    r"questo sito utilizza cookie|clicca qui per|visualizza carrello|spedizione gratuita)\b",
    flags=re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ]+")


def passes_educational_quality_filter(text: str, min_chars: int = 420, max_chars: int = 18000) -> bool:
    """Phi / FineWeb-Edu inspired quality filter for clean, dense, modern Italian prose."""
    if not text:
        return False
    t = text.strip()
    n = len(t)
    if n < min_chars or n > max_chars:
        return False
    # Reject web/commerce/cookie junk
    if len(_WEB_BOILERPLATE_RE.findall(t)) >= 1:
        return False
    if len(_URL_RE.findall(t)) >= 3:
        return False
    # Reject tables / code dumps / symbol soup
    alpha = sum(1 for ch in t if ch.isalpha())
    if alpha / max(1, n) < 0.72:
        return False
    # Reject all-caps shouting
    upper = sum(1 for ch in t if ch.isupper())
    if upper / max(1, alpha) > 0.18:
        return False
    # Require real multi-sentence structure
    sentences = [s for s in re.split(r"[.!?]+", t) if len(s.strip()) >= 20]
    if len(sentences) < 4:
        return False
    words = _WORD_RE.findall(t.lower())
    if len(words) < 65:
        return False
    # Lexical diversity check (kills repetitive spam / SEO keyword stuffing!)
    uniq_ratio = len(set(words[:250])) / min(len(words), 250)
    if uniq_ratio < 0.36:
        return False
    # Italian language signal check (common Italian function words)
    it_stops = {"che", "di", "il", "la", "per", "con", "una", "del", "della", "sono", "nel", "nella", "anche", "come", "questo"}
    it_hits = sum(1 for w in words[:200] if w in it_stops)
    if it_hits < 12:
        return False
    return True


def passes_wiki_quality_filter(title: str, text: str, min_chars: int = 1500) -> bool:
    """Keep ONLY rich, deep encyclopedic Italian Wikipedia articles (ZERO municipality stubs / asteroid stubs / lists!)."""
    if not title or not text:
        return False
    low_title = title.strip().lower()
    if any(low_title.startswith(p) for p in ("lista di", "elenco di", "categoria:", "disambigua", "nati nel", "morti nel", "anni ")):
        return False
    if "(disambigua)" in low_title:
        return False
    t = text.strip()
    if len(t) < min_chars:
        return False
    # Check lead paragraph for stub patterns
    if _WIKI_STUB_RE.search(t[:500]):
        return False
    return passes_educational_quality_filter(t[:12000], min_chars=min_chars, max_chars=20000)


def clean_wiki_article(title: str, text: str) -> str:
    """Clean raw Wikipedia text removing reference sections while preserving dense encyclopedic paragraphs."""
    # Cut trailing bibliography/notes sections
    cut = re.split(r"\n(?:Note|Bibliografia|Voci correlate|Altri progetti|Collegamenti esterni)\n", text, maxsplit=1)[0]
    cut = re.sub(r"\n{3,}", "\n\n", cut).strip()
    return f"{title.strip()}.\n{cut}"


def build_cross_fact_pairs(wiki_articles: list[tuple[str, str]], max_pairs: int = 20000, seed: int = 11) -> list[str]:
    """Connect related Wikipedia articles into `<FACT> ... <FACT> ... <REL> ...` synthesis documents!
    Directly trains RelationalBrain v11 to put distinct pieces of encyclopedic knowledge in relation
    (e.g. `Roma` mentions `Lazio` and `Italia` -> linked multi-fact context!).
    """
    rng = random.Random(seed)
    by_title: dict[str, str] = {}
    for title, body in wiki_articles:
        t_clean = title.strip()
        if 3 <= len(t_clean) <= 32 and "(" not in t_clean:
            by_title[t_clean] = body

    # Prioritize core titles (1-2 words, capitalized nouns like Roma, Italia, Fisica, Cellula, Energia...)
    core_titles = [t for t in by_title if 1 <= len(t.split()) <= 2 and t[0].isupper()]
    rng.shuffle(core_titles)
    # Build inverted index from title -> short lead paragraph
    leads: dict[str, str] = {}
    for t, b in by_title.items():
        paras = [p.strip() for p in b.split("\n") if len(p.strip()) >= 120]
        leads[t] = " ".join(paras[:2])[:900] if paras else b[:900]

    # Sample candidate hub titles and search for mentions in other leads
    search_titles = set(core_titles[:6000])
    pairs_out: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()

    for t1 in core_titles:
        if len(pairs_out) >= max_pairs:
            break
        l1 = leads.get(t1, "")
        if not l1:
            continue
        # Find capitalized words in l1 that are ALSO valid Wikipedia articles!
        mentions = re.findall(r"\b[A-ZÀ-Ý][a-zà-ÿ]{2,20}\b", l1)
        linked = [m for m in dict.fromkeys(mentions) if m != t1 and m in search_titles]
        if not linked:
            continue
        t2 = linked[0]
        key = (min(t1, t2), max(t1, t2))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        l2 = leads[t2]
        # Try 3-hop chain if t2 also links to t3!
        mentions2 = re.findall(r"\b[A-ZÀ-Ý][a-zà-ÿ]{2,20}\b", l2)
        linked2 = [m for m in dict.fromkeys(mentions2) if m not in (t1, t2) and m in search_titles]
        if linked2:
            t3 = linked2[0]
            l3 = leads[t3]
            doc = (
                f"<FACT> {t1}: {l1}\n"
                f"<FACT> {t2}: {l2}\n"
                f"<FACT> {t3}: {l3}\n"
                f"<REL> Relazione enciclopedica: {t1} è collegato a {t2}, che a sua volta si relaziona con {t3}."
            )
        else:
            doc = (
                f"<FACT> {t1}: {l1}\n"
                f"<FACT> {t2}: {l2}\n"
                f"<REL> Relazione enciclopedica: {t1} e {t2} sono collegati direttamente nel contesto descritto."
            )
        pairs_out.append(doc)
    return pairs_out


def build_wiki_qa_sft(wiki_articles: list[tuple[str, str]], max_qa: int = 25000, seed: int = 11) -> list[dict[str, Any]]:
    """Build natural, varied encyclopedic Q&A (`dove si trova X?`, `cos'è X?`, `parlami di X`, `chi era X?`)."""
    rng = random.Random(seed + 77)
    rows: list[dict[str, Any]] = []
    shuffled = list(wiki_articles)
    rng.shuffle(shuffled)
    for title, body in shuffled:
        if len(rows) >= max_qa:
            break
        t = title.strip()
        if "(" in t or len(t) > 40:
            continue
        paras = [p.strip() for p in body.split("\n") if len(p.strip()) >= 100 and p.strip() != f"{t}."]
        if not paras:
            continue
        lead = paras[0][:520]
        low_lead = lead.lower()
        # Choose question phrasing that genuinely matches the article's semantic type!
        if any(k in low_lead for k in ("capitale", "città", "regione", "stato", "fiume", "monte", "isola", "lago", "provincia", "nazione")):
            q = rng.choice([f"dove si trova {t}?", f"parlami di {t}", f"cos'è {t}?"])
        elif any(k in low_lead for k in ("è stato un", "è stata una", "fu un", "fu una", "scrittore", "scienziato", "fisico", "filosofo", "pittore", "imperatore")):
            q = rng.choice([f"chi era {t}?", f"chi è stato {t}?", f"parlami di {t}"])
        else:
            q = rng.choice([f"cos'è {t}?", f"che cos'è {t}?", f"parlami di {t}", f"spiegami {t}"])
        rows.append(dict(family="wiki_knowledge_qa", prompt=q, response=lead, answerable=True))
    return rows


def list_hf_parquet_urls(repo_id: str, prefix: str) -> list[str]:
    """Query HuggingFace tree API for parquet shard URLs (zero `datasets` bloat!)."""
    api = f"https://huggingface.co/api/datasets/{repo_id}/tree/main/{prefix}"
    r = requests.get(api, timeout=30)
    r.raise_for_status()
    items = r.json()
    urls: list[str] = []
    for it in items:
        p = it.get("path", "")
        if p.endswith(".parquet"):
            urls.append(f"https://huggingface.co/datasets/{repo_id}/resolve/main/{p}")
    return sorted(urls)


def download_parquet_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
    tmp.replace(dest)
    return dest


def iter_parquet_rows(parquet_path: Path, columns: list[str]) -> Iterator[dict[str, Any]]:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(parquet_path)
    for batch in pf.iter_batches(batch_size=2048, columns=columns):
        cols = {c: batch.column(i).to_pylist() for i, c in enumerate(columns)}
        n = len(cols[columns[0]])
        for idx in range(n):
            yield {c: cols[c][idx] for c in columns}


def _text_hash64(text: str) -> int:
    h = hashlib.blake2b(text[:512].encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(h, "little")


def build_v11_corpus(
    out_dir: Path,
    cache_dir: Path,
    target_total_tokens: int = 410_000_000,
    wiki_token_budget: int = 95_000_000,
    fineweb_token_budget: int = 275_000_000,
    relational_sft_count: int = 120_000,
    vocab_size: int = 16384,
    raw_local_dir: Path | None = None,
    cleanup_parquet_cache: bool = True,
    seed: int = 11,
) -> dict[str, Any]:
    """End-to-end 400M+ token high-quality Italian corpus builder for NeuroSleep v11!"""
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    seen_hashes: set[int] = set()
    wiki_articles: list[tuple[str, str]] = []
    tok_train_sample: list[str] = []

    # ------------------------------------------------------------------
    # 1. Stream & Filter High-Depth Wikipedia IT (`wikimedia/wikipedia`)
    # ------------------------------------------------------------------
    print("[v11 Data] 1/5 Fetching & quality-filtering Wikipedia IT (zero stubs!)...", flush=True)
    wiki_urls = list_hf_parquet_urls("wikimedia/wikipedia", "20231101.it")
    wiki_docs_path = cache_dir / "wiki_clean.jsonl"
    wiki_char_budget = wiki_token_budget * 5  # ~4.5-5 chars per BPE token
    wiki_chars = 0
    wiki_scanned = 0

    with open(wiki_docs_path, "w", encoding="utf-8") as wf:
        for idx, url in enumerate(wiki_urls):
            if wiki_chars >= wiki_char_budget:
                break
            pq_file = download_parquet_file(url, cache_dir / "parquet" / f"wiki_{idx:03d}.parquet")
            for row in iter_parquet_rows(pq_file, ["title", "text"]):
                wiki_scanned += 1
                title = str(row.get("title") or "")
                text = str(row.get("text") or "")
                if not passes_wiki_quality_filter(title, text, min_chars=1500):
                    continue
                cleaned = clean_wiki_article(title, text)
                h64 = _text_hash64(cleaned)
                if h64 in seen_hashes:
                    continue
                seen_hashes.add(h64)
                wf.write(json.dumps({"text": cleaned}, ensure_ascii=False) + "\n")
                wiki_chars += len(cleaned)
                if len(wiki_articles) < 85_000:
                    wiki_articles.append((title, cleaned))
                if len(tok_train_sample) < 12_000:
                    tok_train_sample.append(cleaned[:2500])
                if wiki_chars >= wiki_char_budget:
                    break
            if cleanup_parquet_cache and pq_file.exists():
                pq_file.unlink(missing_ok=True)
            print(f"  [Wiki shard {idx+1}/{len(wiki_urls)}] kept={len(wiki_articles)} scanned={wiki_scanned} chars={wiki_chars/1e6:.1f}M", flush=True)

    # Cross-Fact Synthesis + Encyclopedic Q&A SFT
    print("[v11 Data] 2/5 Building Cross-Fact Relational Synthesis & Wiki Q&A...", flush=True)
    cross_fact_docs = build_cross_fact_pairs(wiki_articles, max_pairs=24_000, seed=seed)
    wiki_qa_rows = build_wiki_qa_sft(wiki_articles, max_qa=30_000, seed=seed)
    for d in cross_fact_docs[:2000]:
        tok_train_sample.append(d)

    # ------------------------------------------------------------------
    # 2. Build Compositional Relational Graph/AST Dataset (Train & Test)
    # ------------------------------------------------------------------
    print(f"[v11 Data] 3/5 Compiling {relational_sft_count:,} Compositional Relational Graph samples...", flush=True)
    rel_train = build_relational_dataset_v11(relational_sft_count, seed=seed, split="train")
    rel_test = build_relational_dataset_v11(2500, seed=seed + 999, split="test")
    for r in rel_train[:4000]:
        tok_train_sample.append(f"<USER> {r['prompt']} <ASSISTANT> {r['response']}")

    # Save unified curated SFT train & held-out test JSONLs
    all_sft_train = rel_train + wiki_qa_rows
    rng = random.Random(seed)
    rng.shuffle(all_sft_train)
    with open(out_dir / "sft_train.jsonl", "w", encoding="utf-8") as sf:
        for row in all_sft_train:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(out_dir / "sft_test.jsonl", "w", encoding="utf-8") as sf:
        for row in rel_test:
            sf.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------
    # 3. Stream & Edu-Filter FineWeb-2 (`ita_Latn`) Sample for Tokenizer + Pretrain
    # ------------------------------------------------------------------
    print("[v11 Data] 4/5 Fetching & Edu-filtering FineWeb-2 (ita_Latn) + training 16,384 BPE tokenizer...", flush=True)
    fw_urls = list_hf_parquet_urls("HuggingFaceFW/fineweb-2", "data/ita_Latn/train")
    # Grab first shard to seed tokenizer sample with modern conversational/web Italian
    fw_first = download_parquet_file(fw_urls[0], cache_dir / "parquet" / "fw_000.parquet")
    fw_tok_added = 0
    for row in iter_parquet_rows(fw_first, ["text"]):
        t = str(row.get("text") or "")
        if passes_educational_quality_filter(t, min_chars=500, max_chars=12000):
            tok_train_sample.append(t[:2500])
            fw_tok_added += 1
            if fw_tok_added >= 15_000:
                break

    # Train 16,384 Rust BPE tokenizer with atomic digits `0..9` + `.` + protocol tokens!
    tok_path = out_dir / "tokenizer_v11.json"
    tok = ItalianTokenizerV11.train_from_iterator(tok_train_sample, vocab_size=vocab_size, min_frequency=3)
    tok.save(tok_path)
    print(f"  [Tokenizer v11] Trained vocab={tok.vocab_size} ({tok.backend}) -> {tok_path}", flush=True)

    # ------------------------------------------------------------------
    # 4. Tokenize ALL Sources Directly Into `uint16` Binary Shards (Zero-RAM Memmap!)
    # ------------------------------------------------------------------
    print(f"[v11 Data] 5/5 Tokenizing {target_total_tokens/1e6:.0f}M+ tokens into uint16 memmap...", flush=True)
    train_bin = out_dir / "pretrain_train.bin"
    val_bin = out_dir / "pretrain_val.bin"
    val_target_tokens = 4_000_000
    stats = dict(wiki_tokens=0, cross_fact_tokens=0, local_tokens=0, relational_tokens=0, fineweb_tokens=0, val_tokens=0, train_tokens=0)

    def _write_batch(docs: list[str], f_tr, f_val, key: str) -> None:
        if not docs:
            return
        enc_batch = tok.encode_batch(docs)
        tr_buf: list[int] = []
        va_buf: list[int] = []
        for ids in enc_batch:
            if not ids:
                continue
            # 1% deterministic validation split until val_target_tokens reached
            if stats["val_tokens"] < val_target_tokens and (len(ids) % 97 == 0):
                va_buf.extend(ids)
                va_buf.append(END_ID)
                stats["val_tokens"] += len(ids) + 1
            else:
                tr_buf.extend(ids)
                tr_buf.append(END_ID)
                stats["train_tokens"] += len(ids) + 1
            stats[key] += len(ids) + 1
        if tr_buf:
            np.asarray(tr_buf, dtype=np.uint16).tofile(f_tr)
        if va_buf:
            np.asarray(va_buf, dtype=np.uint16).tofile(f_val)

    with open(train_bin, "wb") as f_tr, open(val_bin, "wb") as f_val:
        # A. Wikipedia Clean
        buf: list[str] = []
        with open(wiki_docs_path, "r", encoding="utf-8") as wf:
            for line in wf:
                buf.append(json.loads(line)["text"])
                if len(buf) >= 256:
                    _write_batch(buf, f_tr, f_val, "wiki_tokens")
                    buf.clear()
        _write_batch(buf, f_tr, f_val, "wiki_tokens")
        buf.clear()
        wiki_docs_path.unlink(missing_ok=True)
        print(f"  [Tokenized Wiki] {stats['wiki_tokens']/1e6:.2f}M tokens", flush=True)

        # B. Cross-Fact Encyclopedic Synthesis
        for i in range(0, len(cross_fact_docs), 256):
            _write_batch(cross_fact_docs[i : i + 256], f_tr, f_val, "cross_fact_tokens")
        print(f"  [Tokenized Cross-Fact] {stats['cross_fact_tokens']/1e6:.2f}M tokens", flush=True)

        # C. Curated Local Raw Texts (`data_raw_it/`)
        if raw_local_dir and raw_local_dir.exists():
            local_buf: list[str] = []
            for fp in sorted(raw_local_dir.rglob("*.txt")):
                try:
                    raw_t = fp.read_text(encoding="utf-8", errors="ignore").strip()
                except Exception:
                    continue
                for chunk_i in range(0, len(raw_t), 4000):
                    seg = raw_t[chunk_i : chunk_i + 4000].strip()
                    if len(seg) >= 300:
                        local_buf.append(seg)
                        if len(local_buf) >= 128:
                            _write_batch(local_buf, f_tr, f_val, "local_tokens")
                            local_buf.clear()
            _write_batch(local_buf, f_tr, f_val, "local_tokens")
            print(f"  [Tokenized Local] {stats['local_tokens']/1e6:.2f}M tokens", flush=True)

        # D. Relational Graph & Q&A Curriculum (2x epochs in pretrain so protocol tokens are native!)
        rel_docs = [f"<USER> {r['prompt']} <ASSISTANT> {r['response']}" for r in all_sft_train]
        for _ in range(2):
            rng.shuffle(rel_docs)
            for i in range(0, len(rel_docs), 512):
                _write_batch(rel_docs[i : i + 512], f_tr, f_val, "relational_tokens")
        print(f"  [Tokenized Relational+QA] {stats['relational_tokens']/1e6:.2f}M tokens", flush=True)

        # E. FineWeb-2 (`ita_Latn`) Edu-Filtered Streaming until `target_total_tokens` reached!
        fw_kept = 0
        fw_scanned = 0
        fw_buf: list[str] = []
        for idx, url in enumerate(fw_urls):
            if stats["train_tokens"] >= target_total_tokens or stats["fineweb_tokens"] >= fineweb_token_budget:
                break
            pq_file = download_parquet_file(url, cache_dir / "parquet" / f"fw_{idx:03d}.parquet")
            for row in iter_parquet_rows(pq_file, ["text"]):
                fw_scanned += 1
                t = str(row.get("text") or "")
                if not passes_educational_quality_filter(t, min_chars=450, max_chars=16000):
                    continue
                h64 = _text_hash64(t)
                if h64 in seen_hashes:
                    continue
                seen_hashes.add(h64)
                fw_buf.append(t.strip())
                fw_kept += 1
                if len(fw_buf) >= 256:
                    _write_batch(fw_buf, f_tr, f_val, "fineweb_tokens")
                    fw_buf.clear()
                    if stats["train_tokens"] >= target_total_tokens or stats["fineweb_tokens"] >= fineweb_token_budget:
                        break
            _write_batch(fw_buf, f_tr, f_val, "fineweb_tokens")
            fw_buf.clear()
            if cleanup_parquet_cache and pq_file.exists():
                pq_file.unlink(missing_ok=True)
            print(
                f"  [FineWeb-2 shard {idx+1}] kept={fw_kept:,}/{fw_scanned:,} ({100*fw_kept/max(1,fw_scanned):.1f}%) "
                f"fw_toks={stats['fineweb_tokens']/1e6:.1f}M total_train={stats['train_tokens']/1e6:.1f}M",
                flush=True,
            )

    elapsed = round(time.perf_counter() - t0, 1)
    manifest = dict(
        version="v11",
        vocab_size=tok.vocab_size,
        tokenizer_backend=tok.backend,
        sft_train_count=len(all_sft_train),
        sft_test_count=len(rel_test),
        wiki_articles_kept=len(wiki_articles),
        cross_fact_pairs=len(cross_fact_docs),
        stats=stats,
        train_bin_mb=round(train_bin.stat().st_size / 1e6, 2),
        val_bin_mb=round(val_bin.stat().st_size / 1e6, 2),
        build_seconds=elapsed,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v11 Data COMPLETE] {stats['train_tokens']/1e6:.2f}M train tokens + {stats['val_tokens']/1e6:.2f}M val tokens in {elapsed:.0f}s!", flush=True)
    return manifest


def expand_v11_corpus(
    out_dir: Path,
    cache_dir: Path,
    target_total_tokens: int = 1_050_000_000,
    wiki_extra_tokens: int = 240_000_000,
    relational_sft_count: int = 250_000,
    wiki_start_shard: int = 1,
    fw_start_shard: int = 1,
    cleanup_parquet_cache: bool = True,
    seed: int = 111,
) -> dict[str, Any]:
    """Expand an existing `data_v11/` corpus (`410M` -> `1.05B+` tokens!) reusing `tokenizer_v11.json`
    and streaming ONLY untouched Wikipedia IT (`1..9`) & FineWeb-2 (`1..N`) shards with zero re-download!
    """
    import shutil

    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    tok = ItalianTokenizerV11.load(out_dir / "tokenizer_v11.json")
    prev_manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    stats = dict(prev_manifest["stats"])
    train_bin = out_dir / "pretrain_train.bin"
    val_bin = out_dir / "pretrain_val.bin"
    val_target_tokens = 10_000_000

    seen_hashes: set[int] = set()
    wiki_articles: list[tuple[str, str]] = []
    rng = random.Random(seed)

    def _append_batch(docs: list[str], f_tr, f_val, key: str) -> None:
        if not docs:
            return
        enc_batch = tok.encode_batch(docs)
        tr_buf: list[int] = []
        va_buf: list[int] = []
        for ids in enc_batch:
            if not ids:
                continue
            if stats["val_tokens"] < val_target_tokens and (len(ids) % 97 == 0):
                va_buf.extend(ids)
                va_buf.append(END_ID)
                stats["val_tokens"] += len(ids) + 1
            else:
                tr_buf.extend(ids)
                tr_buf.append(END_ID)
                stats["train_tokens"] += len(ids) + 1
            stats[key] = stats.get(key, 0) + len(ids) + 1
        if tr_buf:
            np.asarray(tr_buf, dtype=np.uint16).tofile(f_tr)
        if va_buf:
            np.asarray(va_buf, dtype=np.uint16).tofile(f_val)

    print(f"[v11 Expand -> 1B+] Starting from {stats['train_tokens']/1e6:.1f}M train tokens -> target {target_total_tokens/1e6:.0f}M!", flush=True)

    with open(train_bin, "ab") as f_tr, open(val_bin, "ab") as f_val:
        # 1. Stream untouched Wikipedia IT shards 1..9!
        print(f"[v11 Expand] 1/3 Streaming Wikipedia IT shards {wiki_start_shard}..end (zero stubs!)...", flush=True)
        wiki_urls = list_hf_parquet_urls("wikimedia/wikipedia", "20231101.it")
        wiki_added = 0
        wiki_scanned = 0
        buf: list[str] = []
        for idx in range(wiki_start_shard, len(wiki_urls)):
            if wiki_added >= wiki_extra_tokens or stats["train_tokens"] >= target_total_tokens:
                break
            pq_file = download_parquet_file(wiki_urls[idx], cache_dir / "parquet" / f"wiki_{idx:03d}.parquet")
            for row in iter_parquet_rows(pq_file, ["title", "text"]):
                wiki_scanned += 1
                title = str(row.get("title") or "")
                text = str(row.get("text") or "")
                if not passes_wiki_quality_filter(title, text, min_chars=1500):
                    continue
                cleaned = clean_wiki_article(title, text)
                h64 = _text_hash64(cleaned)
                if h64 in seen_hashes:
                    continue
                seen_hashes.add(h64)
                buf.append(cleaned)
                if len(wiki_articles) < 120_000:
                    wiki_articles.append((title, cleaned))
                if len(buf) >= 256:
                    before = stats["wiki_tokens"]
                    _append_batch(buf, f_tr, f_val, "wiki_tokens")
                    wiki_added += stats["wiki_tokens"] - before
                    buf.clear()
                    if wiki_added >= wiki_extra_tokens:
                        break
            if buf:
                before = stats["wiki_tokens"]
                _append_batch(buf, f_tr, f_val, "wiki_tokens")
                wiki_added += stats["wiki_tokens"] - before
                buf.clear()
            if cleanup_parquet_cache and pq_file.exists():
                pq_file.unlink(missing_ok=True)
            print(
                f"  [Wiki shard {idx+1}/{len(wiki_urls)}] kept_new={len(wiki_articles):,} scanned={wiki_scanned:,} "
                f"wiki_added={wiki_added/1e6:.1f}M total_train={stats['train_tokens']/1e6:.1f}M",
                flush=True,
            )

        # 2. Cross-Fact Synthesis on new Wiki articles + Upgraded 250k Relational/Multi-Step Math SFT!
        print(f"[v11 Expand] 2/3 Building Cross-Fact Synthesis + {relational_sft_count:,} Upgraded Relational/Math SFT...", flush=True)
        cross_docs = build_cross_fact_pairs(wiki_articles, max_pairs=28_000, seed=seed)
        for i in range(0, len(cross_docs), 256):
            _append_batch(cross_docs[i : i + 256], f_tr, f_val, "cross_fact_tokens")

        new_wiki_qa = build_wiki_qa_sft(wiki_articles, max_qa=50_000, seed=seed)
        rel_train = build_relational_dataset_v11(relational_sft_count, seed=seed, split="train")
        rel_test = build_relational_dataset_v11(3500, seed=seed + 999, split="test")

        # Merge previous Wiki Q&A + new Wiki Q&A + upgraded 250k Relational/Multi-step Math SFT
        prev_sft_path = out_dir / "sft_train.jsonl"
        prev_wiki_qa: list[dict[str, Any]] = []
        if prev_sft_path.exists():
            with open(prev_sft_path, encoding="utf-8") as pf:
                for line in pf:
                    if line.strip():
                        r = json.loads(line)
                        if r.get("family") == "wiki_knowledge_qa":
                            prev_wiki_qa.append(r)
        all_sft_train = rel_train + prev_wiki_qa + new_wiki_qa
        rng.shuffle(all_sft_train)
        with open(out_dir / "sft_train.jsonl", "w", encoding="utf-8") as sf:
            for row in all_sft_train:
                sf.write(json.dumps(row, ensure_ascii=False) + "\n")
        with open(out_dir / "sft_test.jsonl", "w", encoding="utf-8") as sf:
            for row in rel_test:
                sf.write(json.dumps(row, ensure_ascii=False) + "\n")

        # Inject upgraded relational/multi-step math curriculum into pretrain stream too!
        rel_docs = [f"<USER> {r['prompt']} <ASSISTANT> {r['response']}" for r in rel_train]
        rng.shuffle(rel_docs)
        for i in range(0, len(rel_docs), 512):
            _append_batch(rel_docs[i : i + 512], f_tr, f_val, "relational_tokens")
        print(
            f"  [Upgraded SFT+CrossFact] sft_train={len(all_sft_train):,} cross_new={len(cross_docs):,} "
            f"total_train={stats['train_tokens']/1e6:.1f}M",
            flush=True,
        )

        # 3. Stream untouched FineWeb-2 (`ita_Latn`) shards 1, 2, 3... until >= 1.05B train tokens!
        print(f"[v11 Expand] 3/3 Streaming FineWeb-2 (ita_Latn) shards {fw_start_shard}..N -> {target_total_tokens/1e6:.0f}M...", flush=True)
        fw_urls = list_hf_parquet_urls("HuggingFaceFW/fineweb-2", "data/ita_Latn/train")
        fw_kept = 0
        fw_scanned = 0
        fw_buf: list[str] = []
        for idx in range(fw_start_shard, len(fw_urls)):
            if stats["train_tokens"] >= target_total_tokens:
                break
            pq_file = download_parquet_file(fw_urls[idx], cache_dir / "parquet" / f"fw_{idx:03d}.parquet")
            for row in iter_parquet_rows(pq_file, ["text"]):
                fw_scanned += 1
                t = str(row.get("text") or "")
                if not passes_educational_quality_filter(t, min_chars=450, max_chars=16000):
                    continue
                h64 = _text_hash64(t)
                if h64 in seen_hashes:
                    continue
                seen_hashes.add(h64)
                fw_buf.append(t.strip())
                fw_kept += 1
                if len(fw_buf) >= 256:
                    _append_batch(fw_buf, f_tr, f_val, "fineweb_tokens")
                    fw_buf.clear()
                    if stats["train_tokens"] >= target_total_tokens:
                        break
            if fw_buf:
                _append_batch(fw_buf, f_tr, f_val, "fineweb_tokens")
                fw_buf.clear()
            if cleanup_parquet_cache and pq_file.exists():
                pq_file.unlink(missing_ok=True)
            print(
                f"  [FineWeb-2 shard {idx+1}/{len(fw_urls)}] kept={fw_kept:,}/{fw_scanned:,} ({100*fw_kept/max(1,fw_scanned):.1f}%) "
                f"fw_total={stats['fineweb_tokens']/1e6:.1f}M total_train={stats['train_tokens']/1e6:.1f}M",
                flush=True,
            )

    if cleanup_parquet_cache and cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 1)
    manifest = dict(
        version="v11-1B",
        vocab_size=tok.vocab_size,
        tokenizer_backend=tok.backend,
        sft_train_count=len(all_sft_train),
        sft_test_count=len(rel_test),
        wiki_articles_kept=int(prev_manifest.get("wiki_articles_kept", 0)) + len(wiki_articles),
        cross_fact_pairs=int(prev_manifest.get("cross_fact_pairs", 0)) + len(cross_docs),
        stats=stats,
        train_bin_mb=round(train_bin.stat().st_size / 1e6, 2),
        val_bin_mb=round(val_bin.stat().st_size / 1e6, 2),
        expand_seconds=elapsed,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[v11 Expand COMPLETE] {stats['train_tokens']/1e6:.2f}M train tokens + {stats['val_tokens']/1e6:.2f}M val tokens ({manifest['train_bin_mb']:.1f} MB) in {elapsed:.0f}s!", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build or Expand NeuroSleep v11 High-Quality Italian Corpus (up to 1B+ tokens!)")
    ap.add_argument("--out", type=Path, default=Path("data_v11"))
    ap.add_argument("--cache", type=Path, default=Path("data_v11_cache"))
    ap.add_argument("--raw-local", type=Path, default=Path("data_raw_it"))
    ap.add_argument("--expand", action="store_true", help="Expand existing data_v11/ to 1B+ reusing tokenizer & untouched shards!")
    ap.add_argument("--target-tokens", type=int, default=410_000_000)
    ap.add_argument("--wiki-tokens", type=int, default=95_000_000)
    ap.add_argument("--fineweb-tokens", type=int, default=275_000_000)
    ap.add_argument("--relational-sft", type=int, default=120_000)
    ap.add_argument("--vocab-size", type=int, default=16384)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.expand:
        expand_v11_corpus(
            out_dir=args.out,
            cache_dir=args.cache,
            target_total_tokens=args.target_tokens,
            wiki_extra_tokens=args.wiki_tokens,
            relational_sft_count=args.relational_sft,
            cleanup_parquet_cache=not args.keep_cache,
            seed=args.seed,
        )
    else:
        build_v11_corpus(
            out_dir=args.out,
            cache_dir=args.cache,
            target_total_tokens=args.target_tokens,
            wiki_token_budget=args.wiki_tokens,
            fineweb_token_budget=args.fineweb_tokens,
            relational_sft_count=args.relational_sft,
            vocab_size=args.vocab_size,
            raw_local_dir=args.raw_local,
            cleanup_parquet_cache=not args.keep_cache,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
