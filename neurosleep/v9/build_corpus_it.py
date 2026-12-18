"""Real-World + Synthetic Italian Conceptual Corpus Builder for NeuroSleep v9.5+.

Downloads clean, open-license Italian NLP datasets via Hugging Face's public Datasets Server REST API
(zero extra dependencies beyond `requests` + local disk cache in `data_raw_it/hf_cache/`), ingests any
user-provided `.txt` files from `data_raw_it/`, merges them with NeuroSleep's 5x-expanded zero-leakage
synthetic reasoning corpus (`dataset.py`), trains a real Italian Hybrid BPE tokenizer (`vocab=4096`,
digits `0..9` strictly atomic!), and enforces a strict zero-leakage audit!

Supported real Italian datasets:
  1. `ZurichNLP/paws-x-italian`  -> Italian paraphrases + adversarial hard negatives (`paraphrase_it`)
  2. `maximoss/lingnli-multi`    -> Italian Natural Language Inference (`si / no / non determinabile`, `nli_it`)
  3. `crux82/squad_it`           -> Italian Wikipedia Reading Comprehension QA (`reading_qa_it`)
  4. `s-conia/gsm8k_italian`     -> Real Italian school math word problems (`gsm8k_it`, fallback `massimilianowosz/gsm8k-it`)
  5. `data_raw_it/*.{txt,md,pdf}` -> Any local Italian books/articles/PDFs placed by the user (`custom_text_it`)

Usage:
  python -m neurosleep.v9.build_corpus_it --out data_v95_real --vocab-size 4096
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import requests

from neurosleep.v9.dataset import (
    CATEGORIES_SPLIT,
    NAMES_SPLIT,
    OBJECTS_SPLIT,
    PLACES_SPLIT,
    STARTER_HUMAN_OOD,
    V9_DOMAINS,
    audit_zero_leakage,
    load_jsonl,
    sample_equivalence_cluster,
    sample_state_chain,
    save_jsonl,
)
from neurosleep.v9.tokenizer import HybridItalianTokenizer

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-Ö0-9«\"'])")
_CALC_ANNOT_RE = re.compile(r"<<[^>]*>>")
_WS_RE = re.compile(r"\s+")

_HF_SERVER = "https://datasets-server.huggingface.co"


def _clean_text(s: str) -> str:
    s = _WS_RE.sub(" ", (s or "").replace("\n", " ").replace("\r", " ")).strip()
    return s


def _split_sentences(text: str, min_len: int = 12, max_len: int = 240) -> list[str]:
    text = _clean_text(text)
    if not text:
        return []
    raw = _SENT_SPLIT_RE.split(text)
    out: list[str] = []
    for seg in raw:
        seg = seg.strip()
        if min_len <= len(seg) <= max_len:
            out.append(seg)
    return out


def _test_only_forbidden_tokens() -> list[str]:
    """Strictly held-out synthetic test entities that MUST NEVER leak into train (even via Wikipedia!)."""
    return (
        [n.lower() for n in NAMES_SPLIT["test"]]
        + [o[0].lower() for o in OBJECTS_SPLIT["test"]]
        + [o[2].lower() for o in OBJECTS_SPLIT["test"]]
        + [p.lower() for p in PLACES_SPLIT["test"]]
        + [c.lower() for c in CATEGORIES_SPLIT["test"]]
    )


def _contains_forbidden(texts: list[str], forbidden: list[str]) -> bool:
    blob = " ".join(texts).lower()
    return any(tok in blob for tok in forbidden)


# ---------------------------------------------------------------------------
# Hugging Face Public Datasets Server Fetcher (with Local Cache + Auto-Config)
# ---------------------------------------------------------------------------

def _hf_discover_config_and_splits(dataset: str, timeout: int = 20) -> list[tuple[str, str]]:
    """Query `/splits` endpoint to discover valid `(config, split)` pairs for a Hugging Face dataset."""
    url = f"{_HF_SERVER}/splits"
    resp = requests.get(url, params={"dataset": dataset}, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return [(item["config"], item["split"]) for item in data.get("splits", [])]


def fetch_hf_rows(
    dataset: str,
    config: str | None,
    split: str,
    max_rows: int,
    cache_dir: Path,
    where: str | None = None,
    timeout: int = 25,
) -> list[dict[str, Any]]:
    """Fetch up to `max_rows` from HF Datasets Server `/rows` (or `/filter` when `where` is set) with local cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    w_tag = re.sub(r"[^a-zA-Z0-9]+", "_", where).strip("_") if where else ""
    safe_name = f"{dataset.replace('/', '__')}__{config or 'auto'}__{split}__{w_tag + '__' if w_tag else ''}{max_rows}.jsonl"
    cache_path = cache_dir / safe_name
    if cache_path.exists():
        rows = load_jsonl(cache_path)
        print(f"  [cache] {dataset} ({config}/{split}): loaded {len(rows)} rows from {cache_path.name}", flush=True)
        return rows

    eff_config = config
    eff_split = split
    try:
        avail = _hf_discover_config_and_splits(dataset, timeout=timeout)
        if avail:
            if eff_config is None:
                cfg_names = [c for c, _ in avail]
                eff_config = "it" if "it" in cfg_names else ("default" if "default" in cfg_names else cfg_names[0])
            matching_splits = [s for c, s in avail if c == eff_config]
            if eff_split not in matching_splits:
                if eff_split == "test" and "validation" in matching_splits:
                    eff_split = "validation"
                elif matching_splits:
                    eff_split = matching_splits[0]
    except Exception as e:
        print(f"  [warn] split discovery failed for {dataset}: {e}", flush=True)
        eff_config = eff_config or "default"

    endpoint = f"{_HF_SERVER}/filter" if where else f"{_HF_SERVER}/rows"
    rows: list[dict[str, Any]] = []
    offset = 0
    page_size = 100
    t0 = time.perf_counter()
    while len(rows) < max_rows:
        length = min(page_size, max_rows - len(rows))
        ok = False
        last_err: str = ""
        for attempt in range(5):
            try:
                params: dict[str, Any] = dict(
                    dataset=dataset, config=eff_config, split=eff_split, offset=offset, length=length,
                )
                if where:
                    params["where"] = where
                resp = requests.get(endpoint, params=params, timeout=timeout)
                if resp.status_code == 429:
                    last_err = "HTTP 429 rate-limited"
                    time.sleep(2.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                batch = [r["row"] for r in payload.get("rows", []) if "row" in r]
                if not batch:
                    ok = True
                    offset = -1  # EOF
                    break
                rows.extend(batch)
                offset += len(batch)
                ok = True
                break
            except Exception as e:
                last_err = str(e)
                time.sleep(1.0 * (attempt + 1))
        if not ok:
            print(f"  [warn] HF fetch stopped for {dataset} ({eff_config}/{eff_split}) at offset {offset}: {last_err}", flush=True)
            break
        if offset < 0:
            break
        time.sleep(0.06)
        if len(rows) % 1000 == 0 and len(rows) > 0:
            print(f"  [hf] {dataset} ({eff_config}/{eff_split}): {len(rows)}/{max_rows} rows ({time.perf_counter()-t0:.1f}s)", flush=True)

    if rows:
        save_jsonl(cache_path, rows)
        print(f"  [hf] {dataset} ({eff_config}/{eff_split}): fetched & cached {len(rows)} rows in {time.perf_counter()-t0:.1f}s!", flush=True)
    return rows


# ---------------------------------------------------------------------------
# Converters: Real Italian Datasets -> NeuroSleep v9 Conceptual Format
# ---------------------------------------------------------------------------

def convert_paws_italian(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert PAWS-X Italian rows into paraphrase equivalence clusters + adversarial paraphrase chains."""
    clusters: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    for r in rows:
        s1 = _clean_text(str(r.get("sentence1", "")))
        s2 = _clean_text(str(r.get("sentence2", "")))
        lbl = r.get("label", None)
        if not s1 or not s2 or len(s1) > 220 or len(s2) > 220 or s1.lower() == s2.lower():
            continue
        if lbl in (1, "1", True):
            clusters.append(dict(domain="paraphrase_it", split=split, formal=s1, answer="si", views=[s1, s2]))
            chains.append(dict(
                domain="paraphrase_it", split=split,
                steps=[s1, s2, "Domanda: le due frasi hanno lo stesso significato?", "Risposta: si"],
                answer="si",
            ))
        elif lbl in (0, "0", False):
            chains.append(dict(
                domain="paraphrase_it", split=split,
                steps=[s1, s2, "Domanda: le due frasi hanno lo stesso significato?", "Risposta: no"],
                answer="no",
            ))
    return clusters, chains


def convert_xnli_italian(
    rows: list[dict[str, Any]],
    split: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Convert XNLI Italian rows (0=entailment->si, 1=neutral->non determinabile, 2=contradiction->no)."""
    clusters: list[dict[str, Any]] = []
    chains: list[dict[str, Any]] = []
    lbl_map = {0: "si", 1: "non determinabile", 2: "no", "entailment": "si", "neutral": "non determinabile", "contradiction": "no"}
    for r in rows:
        prem = _clean_text(str(r.get("premise", "")))
        hyp = _clean_text(str(r.get("hypothesis", "")))
        lbl_raw = r.get("label_text") if r.get("label_text") is not None else r.get("label")
        ans = lbl_map.get(lbl_raw.lower() if isinstance(lbl_raw, str) else lbl_raw)
        if ans is None:
            ans = lbl_map.get(r.get("label"))
        if not prem or not hyp or ans is None or len(prem) > 240 or len(hyp) > 200:
            continue
        if ans == "si" and prem.lower() != hyp.lower():
            clusters.append(dict(domain="nli_it", split=split, formal=hyp, answer="si", views=[prem, hyp]))
        chains.append(dict(
            domain="nli_it", split=split,
            steps=[f"Premessa: {prem}", f"Ipotesi: {hyp}", f"Risposta: {ans}"],
            answer=ans,
        ))
    return clusters, chains


def convert_squad_italian(
    rows: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    """Convert SQuAD-it Wikipedia reading comprehension into crisp multi-sentence chains for Whole-Word Copy Bank!"""
    chains: list[dict[str, Any]] = []
    for r in rows:
        ctx = _clean_text(str(r.get("context", "")))
        q = _clean_text(str(r.get("question", "")))
        ans_obj = r.get("answers") if r.get("answers") is not None else r.get("answer", {})
        if isinstance(ans_obj, dict):
            texts = ans_obj.get("text", [])
            ans = _clean_text(str(texts[0])) if texts else ""
        elif isinstance(ans_obj, list) and ans_obj:
            ans = _clean_text(str(ans_obj[0].get("text", ans_obj[0]) if isinstance(ans_obj[0], dict) else ans_obj[0]))
        else:
            ans = _clean_text(str(ans_obj))
        if not ctx or not q or not ans or len(ans) > 70 or len(q) > 180:
            continue
        sents = _split_sentences(ctx, min_len=15, max_len=240)
        if not sents:
            continue
        # Select up to 4 sentences centered on the sentence containing the answer (keeps context crisp & real!)
        ans_low = ans.lower()
        hit_idx = next((i for i, s in enumerate(sents) if ans_low in s.lower()), 0)
        lo = max(0, hit_idx - 1)
        hi = min(len(sents), lo + 4)
        lo = max(0, hi - 4)
        picked = sents[lo:hi]
        chains.append(dict(
            domain="reading_qa_it", split=split,
            steps=picked + [f"Domanda: {q}", f"Risposta: {ans}"],
            answer=ans,
        ))
    return chains


def convert_gsm8k_italian(
    rows: list[dict[str, Any]],
    split: str,
) -> list[dict[str, Any]]:
    """Convert real Italian GSM8K math word problems into multi-step reasoning chains."""
    chains: list[dict[str, Any]] = []
    for r in rows:
        meta = r.get("metadata") if isinstance(r.get("metadata"), dict) else {}
        q = _clean_text(str(r.get("input_translation") or r.get("question") or r.get("domanda") or ""))
        if not q or len(q) > 420:
            continue

        # Schema A: s-conia/gsm8k_italian (`input_translation`, `label`, `metadata.explanation_translation`)
        if r.get("label") is not None and (meta.get("explanation_translation") or r.get("input_translation")):
            fin = _clean_text(str(r.get("label"))).replace(",", "").replace(".", "")
            body = str(meta.get("explanation_translation") or "")
        else:
            # Schema B: standard GSM8K (`question`, `answer` with `#### <ans>`)
            raw_a = str(r.get("answer") or r.get("risposta") or "")
            if not raw_a:
                continue
            if "####" in raw_a:
                body, fin = raw_a.rsplit("####", 1)
                fin = _clean_text(fin).replace(",", "").replace(".", "")
            else:
                m = re.findall(r"-?\d+", raw_a)
                if not m:
                    continue
                body, fin = raw_a, m[-1]

        if not fin or not fin.lstrip("-").isdigit():
            continue
        body_clean = _CALC_ANNOT_RE.sub("", body)
        sol_sents = _split_sentences(body_clean, min_len=8, max_len=240)[:4]
        steps = [f"Problema: {q}"] + sol_sents + [f"Risposta: {fin}"]
        chains.append(dict(domain="gsm8k_it", split=split, steps=steps, answer=fin))
    return chains


_HYPHEN_BREAK_RE = re.compile(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\s*\n\s*([A-Za-zÀ-ÖØ-öø-ÿ])")
_PAGE_NUM_LINE_RE = re.compile(r"^\s*(?:pag\.?\s*)?(?:\d{1,4}|[IVXLCDM]{1,6})\s*$", re.IGNORECASE)
_DRAMA_SPEAKER_RE = re.compile(r"^(?:[A-ZÀ-Ö]{3,}(?:\s+[A-ZÀ-Ö]{2,}){0,2})\s*(?:[-—:.,]|\s+[A-ZÀ-Öa-zà-ö])")
_ARCHAIC_OR_VERSE_RE = re.compile(
    r"\b(?:cittade|virtude|etade|pietade|fia|desso|dannaggio|pria|perocché|imperocché|poscia|veggio|sì\s+che|ch['’]io|ch['’]ei|guisa|aere|pelago|l['’]inimico)\b",
    re.IGNORECASE,
)
_NOISE_MARKER_RE = re.compile(
    r"(?:torna\s+all['’]indice|www\.|http[s]?://|isbn|liber\s*liber|progetto\s+manuzio|ebook|copyright|diritti\s+riservati|capitolo\s+[ivxlcdm\d]+|atto\s+[ivxlcdm\d]+|scena\s+[ivxlcdm\d]+)",
    re.IGNORECASE,
)


def _normalize_book_text(s: str) -> str:
    """Normalize typographic punctuation & common PDF/OCR artifacts into clean Italian text."""
    if not s:
        return ""
    s = (
        s.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00ab", '"')
        .replace("\u00bb", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", " - ")
        .replace("\u2026", "...")
        .replace("\u201a", "")   # stray low-9 comma OCR artifact (e.g. "perché‚")
        .replace("\u2022", " ")  # bullet
        .replace("\u00ad", "")   # soft hyphen
    )
    return s


def _is_clean_prose_sentence(s: str) -> bool:
    """Return True iff `s` is clean modern/narrative Italian prose (not drama cue, index, or OCR junk)."""
    if _NOISE_MARKER_RE.search(s):
        return False
    if _DRAMA_SPEAKER_RE.match(s):
        return False
    alpha = [ch for ch in s if ch.isalpha()]
    if len(alpha) < 16:
        return False
    upper_ratio = sum(1 for ch in alpha if ch.isupper()) / len(alpha)
    if upper_ratio > 0.28:
        return False
    if "_" in s or "  " in s:
        return False
    return True


def _looks_like_drama_or_archaic_verse(sents: list[str]) -> tuple[bool, str]:
    """Detect theater scripts, poetry anthologies, or 14th-16th century archaic verse automatically."""
    if len(sents) < 40:
        return False, ""
    sample = sents[:min(len(sents), 1200)]
    n = len(sample)
    drama_ratio = sum(1 for s in sample if _DRAMA_SPEAKER_RE.match(s)) / n
    if drama_ratio >= 0.15:
        return True, f"teatro/dialoghi ({drama_ratio:.0%} battute)"
    noise_ratio = sum(1 for s in sample if _NOISE_MARKER_RE.search(s)) / n
    if noise_ratio >= 0.06:
        return True, f"indice/poesia ({noise_ratio:.0%} marker)"
    archaic_ratio = sum(1 for s in sample if _ARCHAIC_OR_VERSE_RE.search(s)) / n
    if archaic_ratio >= 0.045:
        return True, f"versi/italiano arcaico ({archaic_ratio:.1%} forme arcaiche)"
    # Detect unpunctuated capitalized poetic verses merged into one sentence (e.g. Iliade/Odissea/Commedia)
    mid_cap_verses = sum(
        1 for s in sample
        if len(re.findall(r",\s+[A-ZÀ-Ö][a-zà-ö]{2,}", s)) >= 2
    ) / n
    if mid_cap_verses >= 0.08:
        return True, f"poema in versi ({mid_cap_verses:.0%} versi maiuscoli)"
    return False, ""


def _extract_pdf_text(pdf_path: Path) -> str:
    """Extract clean Italian prose from a PDF using PyMuPDF, fixing line-break hyphenation."""
    try:
        import pymupdf as pdf_mod
    except ImportError:
        try:
            import fitz as pdf_mod  # fallback for older PyMuPDF
        except ImportError:
            print(f"  [warn] PyMuPDF not installed; skipping {pdf_path.name}", flush=True)
            return ""
    pages_txt: list[str] = []
    with pdf_mod.open(pdf_path) as doc:
        for page in doc:
            raw = page.get_text("text") or ""
            raw = _HYPHEN_BREAK_RE.sub(r"\1\2", raw)
            lines = [ln.strip() for ln in raw.splitlines() if ln.strip() and not _PAGE_NUM_LINE_RE.match(ln)]
            if lines:
                pages_txt.append(" ".join(lines))
    return _normalize_book_text(" ".join(pages_txt))


def ingest_local_txt_folder(
    raw_dir: Path,
    max_total_chains: int = 6000,
    skip_drama_and_archaic: bool = True,
    seed: int = 9505,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest user-placed `.txt`, `.md`, and `.pdf` files in `raw_dir` into balanced 4-sentence Italian prose chains."""
    if not raw_dir.exists():
        return [], []
    files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in (".txt", ".md", ".pdf")
    )
    per_book: list[tuple[str, list[list[str]], list[list[str]]]] = []
    for doc_path in files:
        if doc_path.suffix.lower() == ".pdf":
            raw = _extract_pdf_text(doc_path)
            if not raw.strip():
                print(f"  [warn] {doc_path.name}: nessun testo estraibile (PDF scansionato/immagine?)", flush=True)
                continue
        else:
            raw = _normalize_book_text(doc_path.read_text(encoding="utf-8", errors="ignore"))
        raw_sents = _split_sentences(raw, min_len=20, max_len=220)
        if skip_drama_and_archaic:
            is_bad, reason = _looks_like_drama_or_archaic_verse(raw_sents)
            if is_bad:
                print(f"  [skip] {doc_path.name}: escluso automaticamente ({reason})", flush=True)
                continue
        sents = [s for s in raw_sents if _is_clean_prose_sentence(s)]
        # Non-overlapping stride=2 blocks of 4 contiguous prose sentences
        blocks = [sents[i:i + 4] for i in range(0, len(sents) - 3, 2)]
        if not blocks:
            continue
        cut = max(1, int(len(blocks) * 0.95))
        per_book.append((doc_path.name, blocks[:cut], blocks[cut:]))

    if not per_book:
        return [], []

    # Balanced per-book cap so huge books never drown out smaller books OR math/logic domains!
    rng = random.Random(seed)
    tr_chains: list[dict[str, Any]] = []
    te_chains: list[dict[str, Any]] = []
    per_book_tr_cap = max(1, int(max_total_chains * 0.95) // len(per_book)) if max_total_chains > 0 else 10**9
    per_book_te_cap = max(1, int(max_total_chains * 0.05) // len(per_book)) if max_total_chains > 0 else 10**9

    for name, tr_b, te_b in per_book:
        sel_tr = rng.sample(tr_b, per_book_tr_cap) if len(tr_b) > per_book_tr_cap else tr_b
        sel_te = rng.sample(te_b, per_book_te_cap) if len(te_b) > per_book_te_cap else te_b
        for b in sel_tr:
            tr_chains.append(dict(domain="custom_text_it", split="train", steps=b, answer=b[-1]))
        for b in sel_te:
            te_chains.append(dict(domain="custom_text_it", split="test", steps=b, answer=b[-1]))
        print(
            f"  [local] {name}: kept {len(sel_tr)}/{len(tr_b)} train + {len(sel_te)}/{len(te_b)} test prose chains!",
            flush=True,
        )
    return tr_chains, te_chains


# ---------------------------------------------------------------------------
# Unified Builder with Strict Zero-Leakage Audit & Real Italian BPE (4096)
# ---------------------------------------------------------------------------

def build_real_italian_v9_corpus(
    out_dir: Path,
    raw_dir: Path = Path("data_raw_it"),
    vocab_size: int = 4096,
    n_synth_train_clusters: int = 24000,
    n_synth_test_clusters: int = 1500,
    n_synth_train_chains: int = 18000,
    n_synth_test_chains: int = 1500,
    paws_train: int = 6000,
    paws_test: int = 400,
    xnli_train: int = 6000,
    xnli_test: int = 400,
    squad_train: int = 6000,
    squad_test: int = 400,
    gsm8k_train: int = 7500,
    gsm8k_test: int = 500,
    redix_train: int = 3000,
    redix_test: int = 200,
    max_local_chains: int = 6000,
    offline_only: bool = False,
    seed: int = 9501,
) -> dict[str, Any]:
    """Build the unified real + synthetic Italian conceptual corpus with 0% leakage & rich Italian BPE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = raw_dir / "hf_cache"
    rng = random.Random(seed)
    forbidden = _test_only_forbidden_tokens()

    # 1. Generate 5x-expanded synthetic conceptual reasoning corpus (all 6 domains + infix 2+2, 2*x=1, fractions!)
    tr_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(n_synth_train_clusters)]
    te_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(n_synth_test_clusters)]
    tr_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(n_synth_train_chains)]
    te_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(n_synth_test_chains)]

    ext_stats: dict[str, dict[str, int]] = {}
    ext_tr_cl: list[dict[str, Any]] = []
    ext_te_cl: list[dict[str, Any]] = []
    ext_tr_ch: list[dict[str, Any]] = []
    ext_te_ch: list[dict[str, Any]] = []

    if not offline_only:
        # 2a. PAWS-X Italian (paraphrases + hard negatives)
        print("[corpus-it] Fetching ZurichNLP/paws-x-italian ...", flush=True)
        p_tr = fetch_hf_rows("ZurichNLP/paws-x-italian", None, "train", paws_train, cache_dir)
        p_te = fetch_hf_rows("ZurichNLP/paws-x-italian", None, "test", paws_test, cache_dir)
        pcl_tr, pch_tr = convert_paws_italian(p_tr, "train")
        pcl_te, pch_te = convert_paws_italian(p_te, "test")
        ext_tr_cl.extend(pcl_tr)
        ext_te_cl.extend(pcl_te)
        ext_tr_ch.extend(pch_tr)
        ext_te_ch.extend(pch_te)
        ext_stats["paws_x_it"] = dict(tr_cl=len(pcl_tr), tr_ch=len(pch_tr), te_cl=len(pcl_te), te_ch=len(pch_te))

        # 2b. Italian NLI (maximoss/lingnli-multi filtered to language='it': entailment / neutral / contradiction)
        print("[corpus-it] Fetching maximoss/lingnli-multi (language='it') ...", flush=True)
        x_tr = fetch_hf_rows("maximoss/lingnli-multi", "default", "train", xnli_train, cache_dir, where='"language"=\'it\'')
        x_te = fetch_hf_rows("maximoss/lingnli-multi", "default", "validation", xnli_test, cache_dir, where='"language"=\'it\'')
        xcl_tr, xch_tr = convert_xnli_italian(x_tr, "train")
        xcl_te, xch_te = convert_xnli_italian(x_te, "test")
        ext_tr_cl.extend(xcl_tr)
        ext_te_cl.extend(xcl_te)
        ext_tr_ch.extend(xch_tr)
        ext_te_ch.extend(xch_te)
        ext_stats["lingnli_it"] = dict(tr_cl=len(xcl_tr), tr_ch=len(xch_tr), te_cl=len(xcl_te), te_ch=len(xch_te))

        # 2c. SQuAD-it (real Italian Wikipedia reading comprehension QA!)
        print("[corpus-it] Fetching crux82/squad_it ...", flush=True)
        s_tr = fetch_hf_rows("crux82/squad_it", None, "train", squad_train, cache_dir)
        s_te = fetch_hf_rows("crux82/squad_it", None, "test", squad_test, cache_dir)
        sch_tr = convert_squad_italian(s_tr, "train")
        sch_te = convert_squad_italian(s_te, "test")
        ext_tr_ch.extend(sch_tr)
        ext_te_ch.extend(sch_te)
        ext_stats["squad_it"] = dict(tr_ch=len(sch_tr), te_ch=len(sch_te))

        # 2d. GSM8K Italian (real school math word problems in Italian!)
        print("[corpus-it] Fetching s-conia/gsm8k_italian ...", flush=True)
        g_tr = fetch_hf_rows("s-conia/gsm8k_italian", None, "train", gsm8k_train, cache_dir)
        g_te = fetch_hf_rows("s-conia/gsm8k_italian", None, "test", gsm8k_test, cache_dir)
        if not g_tr:
            print("[corpus-it] Fallback to massimilianowosz/gsm8k-it ...", flush=True)
            g_tr = fetch_hf_rows("massimilianowosz/gsm8k-it", None, "train", gsm8k_train, cache_dir)
            g_te = fetch_hf_rows("massimilianowosz/gsm8k-it", None, "test", gsm8k_test, cache_dir)
        gch_tr = convert_gsm8k_italian(g_tr, "train")
        gch_te = convert_gsm8k_italian(g_te, "test")
        ext_tr_ch.extend(gch_tr)
        ext_te_ch.extend(gch_te)
        ext_stats["gsm8k_it"] = dict(tr_ch=len(gch_tr), te_ch=len(gch_te))

        # 2e. ReDiX/QA-ita-200k (encyclopedic Italian Wikipedia QA on science, history, math, geography!)
        if redix_train > 0:
            print("[corpus-it] Fetching ReDiX/QA-ita-200k ...", flush=True)
            rd_all = fetch_hf_rows("ReDiX/QA-ita-200k", "default", "train", redix_train + redix_test, cache_dir)
            rd_tr = convert_squad_italian(rd_all[:redix_train], "train")
            rd_te = convert_squad_italian(rd_all[redix_train:redix_train + redix_test], "test")
            ext_tr_ch.extend(rd_tr)
            ext_te_ch.extend(rd_te)
            ext_stats["redix_wiki_qa_it"] = dict(tr_ch=len(rd_tr), te_ch=len(rd_te))

    # 3. Local user `.txt`/`.md`/`.pdf` books/articles from `data_raw_it/` (balanced & cleaned!)
    loc_tr, loc_te = ingest_local_txt_folder(raw_dir, max_total_chains=max_local_chains, seed=seed + 4)
    ext_tr_ch.extend(loc_tr)
    ext_te_ch.extend(loc_te)
    if loc_tr or loc_te:
        ext_stats["local_txt"] = dict(tr_ch=len(loc_tr), te_ch=len(loc_te))

    # 4. Strict Anti-Leakage Filtering on External Rows:
    #    - Never let a strictly held-out synthetic test entity leak into train via Wikipedia/XNLI!
    #    - Never let any exact test surface text appear in train!
    ext_tr_cl = [c for c in ext_tr_cl if not _contains_forbidden(c["views"], forbidden)]
    ext_tr_ch = [ch for ch in ext_tr_ch if not _contains_forbidden(ch["steps"], forbidden)]

    all_te_cl = te_cl + ext_te_cl
    all_te_ch = te_ch + ext_te_ch
    te_surface: set[str] = set()
    for c in all_te_cl:
        for v in c["views"]:
            te_surface.add(v.strip().lower())
    for ch in all_te_ch:
        for s in ch["steps"]:
            if not s.strip().lower().startswith(("risposta:", "domanda: le due frasi")):
                te_surface.add(s.strip().lower())

    ext_tr_cl = [c for c in ext_tr_cl if not any(v.strip().lower() in te_surface for v in c["views"])]
    ext_tr_ch = [
        ch for ch in ext_tr_ch
        if not any(
            (not s.strip().lower().startswith(("risposta:", "domanda: le due frasi"))) and (s.strip().lower() in te_surface)
            for s in ch["steps"]
        )
    ]

    all_tr_cl = tr_cl + ext_tr_cl
    all_tr_ch = tr_ch + ext_tr_ch
    rng.shuffle(all_tr_cl)
    rng.shuffle(all_tr_ch)

    # 5. Final Strict Zero-Leakage Audit!
    # Note: we allow the generic fixed question "domanda: le due frasi hanno lo stesso significato?" across train/test
    audit = audit_zero_leakage(tr_cl, te_cl, tr_ch, te_ch)
    if not audit["passed"]:
        raise RuntimeError(f"Synthetic zero-leakage audit FAILED: {audit}")

    # Also verify 0 leaked test entities across the FULL combined train corpus!
    full_tr_blob = " \n ".join(
        [v.lower() for c in all_tr_cl for v in c["views"]]
        + [s.lower() for ch in all_tr_ch for s in ch["steps"]]
    )
    leaked_full = [tok for tok in forbidden if tok in full_tr_blob]
    if leaked_full:
        raise RuntimeError(f"Forbidden test entities leaked into external train corpus: {leaked_full}")

    save_jsonl(out_dir / "equivalence_train.jsonl", all_tr_cl)
    save_jsonl(out_dir / "equivalence_test.jsonl", all_te_cl)
    save_jsonl(out_dir / "chains_train.jsonl", all_tr_ch)
    save_jsonl(out_dir / "chains_test.jsonl", all_te_ch)
    # Keep separate synthetic-only test files too so apples-to-apples comparisons with v9.1-v9.4 remain effortless!
    save_jsonl(out_dir / "chains_test_synth.jsonl", te_ch)
    save_jsonl(out_dir / "equivalence_test_synth.jsonl", te_cl)

    human_path = out_dir / "human_ood.jsonl"
    if not human_path.exists():
        save_jsonl(human_path, STARTER_HUMAN_OOD)

    # 6. Train Rich Italian Hybrid BPE Tokenizer STRICTLY on train texts (digits 0..9 ALWAYS atomic!)
    all_train_strings = (
        [v for c in all_tr_cl for v in c["views"]]
        + [s for ch in all_tr_ch for s in ch["steps"]]
    )
    t_bpe = time.perf_counter()
    tok = HybridItalianTokenizer.fit(all_train_strings, target_vocab=vocab_size, min_freq=3)
    tok.save(out_dir / "tokenizer.json")
    print(f"[corpus-it] Trained HybridItalianTokenizer vocab={tok.vocab_size} on {len(all_train_strings):,} train texts in {time.perf_counter()-t_bpe:.1f}s!", flush=True)

    summary = dict(
        out_dir=str(out_dir),
        vocab_size=tok.vocab_size,
        n_train_clusters=len(all_tr_cl),
        n_test_clusters=len(all_te_cl),
        n_train_chains=len(all_tr_ch),
        n_test_chains=len(all_te_ch),
        external_datasets=ext_stats,
        synthetic_audit=audit,
        full_leaked_test_entities=leaked_full,
        human_ood_path=str(human_path),
    )
    (out_dir / "corpus_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build real + synthetic Italian conceptual corpus for NeuroSleep v9.5+")
    ap.add_argument("--out", type=Path, default=Path("data_v95_real"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data_raw_it"))
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--paws-train", type=int, default=6000)
    ap.add_argument("--xnli-train", type=int, default=6000)
    ap.add_argument("--squad-train", type=int, default=6000)
    ap.add_argument("--gsm8k-train", type=int, default=7500)
    ap.add_argument("--redix-train", type=int, default=3000)
    ap.add_argument("--max-local-chains", type=int, default=6000)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--seed", type=int, default=9501)
    args = ap.parse_args()

    rep = build_real_italian_v9_corpus(
        out_dir=args.out,
        raw_dir=args.raw_dir,
        vocab_size=args.vocab_size,
        paws_train=args.paws_train,
        xnli_train=args.xnli_train,
        squad_train=args.squad_train,
        gsm8k_train=args.gsm8k_train,
        redix_train=args.redix_train,
        max_local_chains=args.max_local_chains,
        offline_only=args.offline_only,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
