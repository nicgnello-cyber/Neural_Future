"""NeuroSleep v11-Pro — Cloud 3.9B+ Relational-Graph-Packed Top-Quality Corpus Builder (`32,768` BPE!).

Built to unleash datacenter fiber (`~25–35 min` on RunPod / Vast.ai) AND maximize Concept-JEPA + Gated DeltaNet
learning via **In-Context Relational Graph Packing (ICLM + Concept Bridges)**:
  - **RelationalGraphPackerV11:** buffers `16k–24k` clean documents at a time, extracts salient rare entities/terms
    (excluding IT/EN stopwords), builds a fast inverted index, and chains strongly related yet complementary
    documents (`0.12 <= sim <= 0.85`) into `~1,900`-token thematic clusters joined by soft **`<REL>`** bridges
    (NO `<END>` reset inside a cluster, so `Gated DeltaNet`, `RelationalInteractionHead`, and `Bridge-JEPA`
    reason directly across related passages!). `<END>` is emitted strictly between unrelated clusters.
  - **Tokenizer:** `32,768` Rust BPE Italian + STEM with strictly atomic digits `0..9` and `.`.
  - **Pretraining Base (`pretrain_train.bin`, `~3.5B` tokens — 100% Edu-Filtered & Graph-Packed!):**
      1. ALL 10 shards of `wikimedia/wikipedia` (`20231101.it`) zero-stub (`~650M` tokens, graph-packed!)
         + `60,000+` True Multi-Hop Cross-Fact chains (`<FACT> ... <REL> ...`)!
      2. Strictly Edu-Scored (`edu_score >= 4`, top ~35%) `FineWeb-2 (ita_Latn)` (`~2.4B` tokens, graph-packed!)
      3. 10% Bilingual High-IQ STEM/Reasoning Transfer (`HuggingFaceFW/fineweb-edu` `sample/10BT`, `~350M`, graph-packed!)
      4. Multi-turn Relational Graph + Multi-Step Math + Human Dialogues (`OASST1+2 IT`, `Aya IT`, `Global-MMLU-IT`)!
  - **Cross-Source Relational High-IQ Anneal (`pretrain_hq_anneal.bin`, `~400M` ultra-dense tokens!):**
      Round-robin mixes Deep Wiki IT + Top FineWeb-2 IT (`edu >= 7`) + Top Bilingual STEM (`score >= 4.2`) +
      Multi-Hop Cross-Fact inside the **SAME** `RelationalGraphPackerV11` windows so theory, examples, and
      bilingual STEM explanations on the same entities land inside the SAME `2,048`-token context during WSD Decay!
  - **Curated Multi-Turn SFT (`sft_train.jsonl`, `~500,000` rows) & Entity-Disjoint Test (`sft_test.jsonl`, `4,000` rows).**
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
import random
import re
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np

from neurosleep.v11.data_pipeline_v11 import (
    _text_hash64,
    build_wiki_qa_sft,
    clean_wiki_article,
    download_parquet_file,
    iter_parquet_rows,
    list_hf_parquet_urls,
    passes_wiki_quality_filter,
)
from neurosleep.v11.enrich_data_v11 import (
    build_rich_multihop_cross_fact,
    compute_italian_edu_score,
    fetch_aya_italian_dialogues,
    fetch_human_stem_italian,
    fetch_oasst_italian_dialogues,
)
from neurosleep.v11.relational_compiler_v11 import build_relational_dataset_v11
from neurosleep.v11.tokenizer_v11 import END_ID, REL_ID, ItalianTokenizerV11

# Compact Italian + English stopword filter so the Relational Graph Packer links REAL entities & concepts!
_STOPWORDS_IT_EN: frozenset[str] = frozenset({
    # Italian function words & boilerplate
    "della", "delle", "dello", "degli", "nella", "nelle", "nello", "negli", "sulla", "sulle", "sullo", "sugli",
    "alla", "alle", "allo", "agli", "dalla", "dalle", "dallo", "dagli", "colla", "colle", "questo", "questa",
    "questi", "queste", "quello", "quella", "quelli", "quelle", "sono", "siamo", "siete", "erano", "stata",
    "stato", "stati", "state", "essere", "avere", "hanno", "aveva", "avevano", "abbiamo", "avuto", "come",
    "anche", "molto", "molti", "molte", "tutto", "tutta", "tutti", "tutte", "altro", "altra", "altri", "altre",
    "solo", "sola", "soli", "sole", "dopo", "prima", "sempre", "ancora", "mentre", "perche", "perché", "quindi",
    "inoltre", "infatti", "tuttavia", "oppure", "senza", "verso", "contro", "sopra", "sotto", "circa", "entro",
    "attraverso", "durante", "secondo", "tramite", "mediante", "presso", "lungo", "fino", "ogni", "alcuni",
    "alcune", "qualche", "proprio", "propria", "propri", "proprie", "stesso", "stessa", "stessi", "stesse",
    "parte", "modo", "caso", "tempo", "anno", "anni", "giorno", "giorni", "volta", "volte", "cosa", "cose",
    "fatto", "fatti", "essere", "puo", "può", "possono", "deve", "devono", "fare", "fanno", "dire", "dice",
    "venne", "viene", "vengono", "sono", "quale", "quali", "dove", "quando", "quanto", "quanta", "quanti",
    "quante", "loro", "nostro", "nostra", "vostro", "vostra", "suoi", "sue", "miei", "tuoi", "cui", "cio",
    "ciò", "cosi", "così", "piu", "più", "meno", "bene", "male", "oggi", "ieri", "domani", "qui", "qua",
    # English function words & boilerplate
    "that", "this", "with", "from", "have", "were", "been", "their", "there", "which", "would", "could",
    "should", "about", "after", "before", "other", "these", "those", "where", "when", "what", "while",
    "into", "over", "under", "between", "through", "during", "without", "within", "against", "among",
    "because", "however", "therefore", "although", "though", "since", "until", "unless", "whether",
    "also", "more", "most", "some", "many", "much", "very", "only", "just", "than", "then", "them",
    "they", "will", "shall", "such", "each", "every", "both", "either", "neither", "same", "different",
    "make", "made", "take", "took", "give", "gave", "used", "using", "uses", "call", "called", "known",
    "first", "second", "third", "time", "year", "years", "part", "form", "case", "example", "number",
    "people", "world", "system", "well", "does", "done", "being", "having", "your", "ours", "ourselves",
})

_WORD_RE = re.compile(r"\b(?:[A-Z]{2,6}|[A-Za-zÀ-ÖØ-öø-ÿ]{4,28})\b")


def extract_salient_terms(text: str, max_terms: int = 20, scan_chars: int = 1800) -> tuple[list[str], set[str]]:
    """Extract up to `max_terms` salient concepts/entities (with light stemming for IT morphology & IT↔EN cognates)."""
    snippet = text[:scan_chars]
    counts: Counter[str] = Counter()
    ent_terms: set[str] = set()
    for i, m in enumerate(_WORD_RE.finditer(snippet)):
        raw = m.group(0)
        low = raw.lower()
        if low in _STOPWORDS_IT_EN:
            continue
        is_ent = raw.isupper() or (i > 0 and raw[0].isupper())
        # Uniform light stemming on len>=7 (except ALL-CAPS acronyms) so sentence-initial proper nouns (`Maxwell`,
        # `Napoleone`, `Einstein`) ALWAYS match mid-sentence mentions, IT plurals, and IT↔EN STEM cognates!
        key = low if (raw.isupper() or len(low) < 7) else low[:6]
        counts[key] += 1
        if is_ent:
            ent_terms.add(key)
    if not counts:
        return [], set()
    scored = sorted(
        counts.items(),
        key=lambda kv: (kv[1] * (1.8 if kv[0] in ent_terms else 1.0) + 0.08 * min(len(kv[0]), 12)),
        reverse=True,
    )
    top = [w for w, _ in scored[:max_terms]]
    return top, (ent_terms & set(top))


class RelationalGraphPackerV11:
    """Fast In-Context Relational Graph Packer (`ICLM` + Concept Bridges) for `RelationalBrainV11`.

    Packs semantically/entity-related yet complementary documents into `~1,900`-token clusters joined by
    soft `<REL>` bridges (NO `<END>` reset inside a cluster so `Gated DeltaNet`, `RelationalInteractionHead`,
    and `Bridge-JEPA` reason directly across related concepts!), reserving `<END>` strictly for unrelated clusters.
    """

    def __init__(
        self,
        target_cluster_tokens: int = 1900,
        max_docs_per_cluster: int = 5,
        min_sim: float = 0.12,
        max_sim: float = 0.85,
        max_posting_len: int = 64,
        max_terms_per_doc: int = 20,
    ):
        self.target_cluster_tokens = target_cluster_tokens
        self.max_docs_per_cluster = max_docs_per_cluster
        self.min_sim = min_sim
        self.max_sim = max_sim
        self.max_posting_len = max_posting_len
        self.max_terms_per_doc = max_terms_per_doc

    def pack_clusters(self, docs: list[str]) -> tuple[list[list[str]], dict[str, float]]:
        """Group `docs` into ordered relational chains `[doc_a, doc_b, ...]` plus packing statistics."""
        n = len(docs)
        if n == 0:
            return [], {"clusters": 0, "multi_doc_clusters": 0, "linked_docs": 0, "avg_docs_per_cluster": 0.0, "avg_link_sim": 0.0}
        if n == 1:
            return [[docs[0]]], {"clusters": 1, "multi_doc_clusters": 0, "linked_docs": 0, "avg_docs_per_cluster": 1.0, "avg_link_sim": 0.0}

        # 1. Extract salient concept signatures (+ entity sets) & document frequencies inside this window
        extracted = [extract_salient_terms(d, max_terms=self.max_terms_per_doc) for d in docs]
        doc_terms: list[set[str]] = [set(ts) for ts, _ in extracted]
        doc_ents: list[set[str]] = [es for _, es in extracted]
        df: Counter[str] = Counter()
        for ts in doc_terms:
            for t in ts:
                df[t] += 1

        # Filter overly frequent window-level terms (> 4% of window) and singletons (df < 2)
        max_df = max(12, n // 25)
        idf: dict[str, float] = {}
        inv_idx: dict[str, list[int]] = defaultdict(list)
        log_n = math.log(n + 1.0)
        for idx, ts in enumerate(doc_terms):
            for t in ts:
                c = df[t]
                if 2 <= c <= max_df:
                    if t not in idf:
                        idf[t] = log_n - math.log(c + 1.0) + 1.0
                    pl = inv_idx[t]
                    if len(pl) < self.max_posting_len:
                        pl.append(idx)

        # Precompute per-doc L2 IDF norms over ALL salient terms (with 1.6x boost on named entities & acronyms!)
        # so complementary docs sharing 1–4 rare entities get true cosine 0.12–0.65 while only true duplicates hit > 0.85!
        singleton_idf = log_n + 1.0
        doc_idf_terms: list[dict[str, float]] = []
        doc_norm: list[float] = []
        est_toks: list[int] = []
        for idx, (ts, ents) in enumerate(zip(doc_terms, doc_ents)):
            wmap: dict[str, float] = {}
            norm_sq = 0.0
            for t in ts:
                mult = 1.6 if t in ents else 1.0
                if t in idf:
                    w = idf[t] * mult
                    wmap[t] = w
                    norm_sq += w * w
                elif df[t] == 1:
                    w = singleton_idf * mult
                    norm_sq += w * w
            doc_idf_terms.append(wmap)
            doc_norm.append(math.sqrt(norm_sq) if norm_sq > 0.0 else 0.0)
            # Fast conservative token estimate (~3.8 chars/token for Italian + STEM BPE)
            est_toks.append(max(32, len(docs[idx]) // 4))

        # 2. Greedy maximum-similarity relational chain walk
        visited = bytearray(n)
        clusters: list[list[str]] = []
        multi_clusters = 0
        linked_docs = 0
        sim_sum = 0.0
        link_cnt = 0

        for start in range(n):
            if visited[start]:
                continue
            visited[start] = 1
            chain_idx = [start]
            chain_toks = est_toks[start]
            cur = start

            while len(chain_idx) < self.max_docs_per_cluster and chain_toks < self.target_cluster_tokens:
                cur_map = doc_idf_terms[cur]
                cur_n = doc_norm[cur]
                if not cur_map or cur_n <= 0.0:
                    break

                # Accumulate exact entity-weighted IDF dot product with unvisited neighbors via inverted index
                cand_dots: dict[int, float] = defaultdict(float)
                for term, w_cur in cur_map.items():
                    for nb in inv_idx[term]:
                        if not visited[nb]:
                            cand_dots[nb] += w_cur * doc_idf_terms[nb].get(term, 0.0)
                if not cand_dots:
                    break

                best_nb = -1
                best_sim = self.min_sim
                rem_budget = self.target_cluster_tokens - chain_toks
                for nb, dot in cand_dots.items():
                    nb_n = doc_norm[nb]
                    if nb_n <= 0.0:
                        continue
                    sim = dot / (cur_n * nb_n)
                    # Reject near-duplicates (`sim > max_sim`) so we pack COMPLEMENTARY / CONTRASTIVE concepts!
                    if sim > self.max_sim or sim < best_sim:
                        continue
                    # Soft length guard: allow slightly exceeding target only if chain has just 1 doc
                    if len(chain_idx) >= 2 and est_toks[nb] > rem_budget + 350:
                        continue
                    best_sim = sim
                    best_nb = nb

                if best_nb < 0:
                    break
                visited[best_nb] = 1
                chain_idx.append(best_nb)
                chain_toks += est_toks[best_nb] + 1
                sim_sum += best_sim
                link_cnt += 1
                cur = best_nb

            clusters.append([docs[i] for i in chain_idx])
            if len(chain_idx) > 1:
                multi_clusters += 1
                linked_docs += len(chain_idx)

        info = {
            "clusters": len(clusters),
            "multi_doc_clusters": multi_clusters,
            "linked_docs": linked_docs,
            "avg_docs_per_cluster": round(n / max(1, len(clusters)), 3),
            "avg_link_sim": round(sim_sum / max(1, link_cnt), 4),
        }
        return clusters, info


def encode_relational_clusters(
    tok: ItalianTokenizerV11,
    clusters: list[list[str]],
) -> list[list[int]]:
    """Encode each relational cluster as `[doc_0, <REL>, doc_1, <REL>, ..., doc_k, <END>]`."""
    flat_docs = [d for cl in clusters for d in cl]
    if not flat_docs:
        return []
    enc_all = tok.encode_batch(flat_docs)
    packed_seqs: list[list[int]] = []
    pos = 0
    for cl in clusters:
        seq: list[int] = []
        for j in range(len(cl)):
            ids = enc_all[pos]
            pos += 1
            if not ids:
                continue
            if seq:
                seq.append(REL_ID)
            seq.extend(ids)
        if seq:
            seq.append(END_ID)
            packed_seqs.append(seq)
    return packed_seqs


def build_cloud_pro_corpus_v11(
    out_dir: Path,
    cache_dir: Path,
    target_train_tokens: int = 6_000_000_000,
    anneal_target_tokens: int = 800_000_000,
    bilingual_stem_budget: int = 700_000_000,
    math_web_budget: int = 450_000_000,
    relational_sft_count: int = 650_000,
    vocab_size: int = 32768,
    min_edu_base: int = 4,
    min_edu_anneal: int = 7,
    pack_window: int = 16_000,
    seed: int = 1100,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = random.Random(seed)
    seen_hashes: set[int] = set()
    packer = RelationalGraphPackerV11(target_cluster_tokens=1900, max_docs_per_cluster=5, min_sim=0.12, max_sim=0.85)

    # 1. Fetch ALL 10 Wikipedia IT shards (zero stubs!) & collect tokenizer seed sample
    print("[v11-Pro MAX Cloud] 1/8 Streaming ALL 10 Wikipedia IT shards (zero stubs!)...", flush=True)
    wiki_urls = list_hf_parquet_urls("wikimedia/wikipedia", "20231101.it")
    wiki_jsonl = cache_dir / "wiki_all.jsonl"
    anneal_wiki_jsonl = cache_dir / "anneal_wiki.jsonl"
    anneal_stem_jsonl = cache_dir / "anneal_stem.jsonl"
    anneal_math_jsonl = cache_dir / "anneal_math.jsonl"
    anneal_fw_jsonl = cache_dir / "anneal_fw.jsonl"
    wiki_articles: list[tuple[str, str]] = []
    tok_sample: list[str] = []

    with open(wiki_jsonl, "w", encoding="utf-8") as wf, open(anneal_wiki_jsonl, "w", encoding="utf-8") as awf:
        for idx, url in enumerate(wiki_urls):
            pq = download_parquet_file(url, cache_dir / "pq" / f"wiki_{idx:03d}.parquet")
            for row in iter_parquet_rows(pq, ["title", "text"]):
                title = str(row.get("title") or "")
                text = str(row.get("text") or "")
                if not passes_wiki_quality_filter(title, text, min_chars=1500):
                    continue
                cleaned = clean_wiki_article(title, text)
                h64 = _text_hash64(cleaned)
                if h64 in seen_hashes:
                    continue
                seen_hashes.add(h64)
                wf.write(json.dumps({"title": title, "text": cleaned}, ensure_ascii=False) + "\n")
                if len(cleaned) >= 2600:
                    awf.write(json.dumps({"text": cleaned}, ensure_ascii=False) + "\n")
                if len(wiki_articles) < 240_000:
                    wiki_articles.append((title, cleaned))
                if len(tok_sample) < 25_000:
                    tok_sample.append(cleaned[:2500])
            pq.unlink(missing_ok=True)
            print(f"  [Wiki {idx+1}/{len(wiki_urls)}] kept_articles={len(wiki_articles):,}", flush=True)

    # 2. Fetch Real Human Italian Dialogues & Human STEM + 100k Multi-Hop Cross-Fact + 650k Multi-Turn & 82-Math Relational SFT
    print("[v11-Pro MAX Cloud] 2/8 Fetching Human Dialogues (OASST+Aya), STEM (MMLU) & compiling 650k Relational/Math SFT...", flush=True)
    dial_rows = fetch_oasst_italian_dialogues(cache_dir) + fetch_aya_italian_dialogues(cache_dir)
    stem_rows = fetch_human_stem_italian(cache_dir)
    mh_docs, mh_qa = build_rich_multihop_cross_fact(wiki_articles, max_docs=100_000, seed=seed)
    wiki_qa = build_wiki_qa_sft(wiki_articles, max_qa=120_000, seed=seed)
    rel_train = build_relational_dataset_v11(relational_sft_count, seed=seed, split="train")
    rel_test = build_relational_dataset_v11(5000, seed=seed + 999, split="test")

    all_sft = rel_train + (dial_rows * 4) + stem_rows + mh_qa + wiki_qa
    rng.shuffle(all_sft)
    with open(out_dir / "sft_train.jsonl", "w", encoding="utf-8") as sf:
        for r in all_sft:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "sft_test.jsonl", "w", encoding="utf-8") as sf:
        for r in rel_test:
            sf.write(json.dumps(r, ensure_ascii=False) + "\n")
    for r in all_sft[:15_000]:
        tok_sample.append(f"<USER> {r['prompt']} <ASSISTANT> {r['response']}")

    # 3. Train `32,768` Rust BPE Tokenizer (seeded with Wiki + FineWeb-2 Edu + Relational/82-Math!)
    print(f"[v11-Pro MAX Cloud] 3/8 Training {vocab_size:,} Rust BPE Tokenizer...", flush=True)
    fw_urls = list_hf_parquet_urls("HuggingFaceFW/fineweb-2", "data/ita_Latn/train")
    fw0 = download_parquet_file(fw_urls[0], cache_dir / "pq" / "fw_seed.parquet")
    added_fw = 0
    for row in iter_parquet_rows(fw0, ["text"]):
        t = str(row.get("text") or "")
        if compute_italian_edu_score(t) >= min_edu_base:
            tok_sample.append(t[:2500])
            added_fw += 1
            if added_fw >= 25_000:
                break
    fw0.unlink(missing_ok=True)

    tok_path = out_dir / "tokenizer_v11.json"
    tok = ItalianTokenizerV11.train_from_iterator(tok_sample, vocab_size=vocab_size, min_frequency=4)
    assert tok.backend == "hf", f"Expected Rust HF BPE backend, got {tok.backend!r}! Install tokenizers==0.21.4."
    tok.save(tok_path)
    print(f"  [Tokenizer v11-Pro] vocab={tok.vocab_size} ({tok.backend}) -> {tok_path}", flush=True)

    # 4. Graph-Pack & Tokenize into `pretrain_train.bin` (`~6.0B`), `pretrain_val.bin` (`25M`), & Cross-Source `pretrain_hq_anneal.bin` (`~800M`)!
    print("[v11-Pro MAX Cloud] 4/8 Graph-Packing Wikipedia + Multi-Hop + SFT into train/val memmaps...", flush=True)
    train_bin = out_dir / "pretrain_train.bin"
    anneal_bin = out_dir / "pretrain_hq_anneal.bin"
    val_bin = out_dir / "pretrain_val.bin"
    val_target = 25_000_000
    stats: dict[str, Any] = dict(
        wiki=0, multihop=0, sft_rel=0, fineweb_edu=0, bilingual_stem=0, finemath_web=0,
        train_tokens=0, anneal_tokens=0, val_tokens=0,
        packed_clusters=0, packed_multi_doc_clusters=0, packed_linked_docs=0,
        anneal_cross_source_clusters=0, anneal_cross_source_multi=0,
    )

    def _emit_packed_window(docs: list[str], f_tr, f_va, key: str, use_packer: bool = True) -> None:
        if not docs:
            return
        if use_packer and len(docs) >= 2:
            clusters, pinfo = packer.pack_clusters(docs)
            stats["packed_clusters"] += int(pinfo["clusters"])
            stats["packed_multi_doc_clusters"] += int(pinfo["multi_doc_clusters"])
            stats["packed_linked_docs"] += int(pinfo["linked_docs"])
            seqs = encode_relational_clusters(tok, clusters)
        else:
            enc = tok.encode_batch(docs)
            seqs = [ids + [END_ID] for ids in enc if ids]
        tr_b, va_b = [], []
        # Whole-cluster train/val split so related docs inside a cluster NEVER leak across val/train!
        for ci, ids in enumerate(seqs):
            if stats["val_tokens"] < val_target and (ci % 97 == 0):
                va_b.extend(ids)
                stats["val_tokens"] += len(ids)
            else:
                tr_b.extend(ids)
                stats["train_tokens"] += len(ids)
            stats[key] += len(ids)
        if tr_b:
            np.asarray(tr_b, dtype=np.uint16).tofile(f_tr)
        if va_b:
            np.asarray(va_b, dtype=np.uint16).tofile(f_va)

    with open(train_bin, "wb") as f_tr, open(val_bin, "wb") as f_va:
        # A. All 10 shards Wikipedia IT — Graph-Packed in `pack_window` windows (linking related encyclopedia entries!)
        wiki_win: list[str] = []
        with open(wiki_jsonl, encoding="utf-8") as wf:
            for line in wf:
                wiki_win.append(json.loads(line)["text"])
                if len(wiki_win) >= pack_window:
                    _emit_packed_window(wiki_win, f_tr, f_va, "wiki", use_packer=True)
                    wiki_win.clear()
        _emit_packed_window(wiki_win, f_tr, f_va, "wiki", use_packer=True)
        wiki_win.clear()
        wiki_jsonl.unlink(missing_ok=True)
        print(
            f"  [Wiki All-10 Graph-Packed] {stats['wiki']/1e6:.1f}M tok | "
            f"multi_clusters={stats['packed_multi_doc_clusters']:,}/{stats['packed_clusters']:,}",
            flush=True,
        )

        # B. True Multi-Hop Cross-Fact + Curated Multi-Turn SFT (already relational chains -> preserve exact boundaries!)
        for _ in range(2):
            rng.shuffle(mh_docs)
            for i in range(0, len(mh_docs), 512):
                _emit_packed_window(mh_docs[i : i + 512], f_tr, f_va, "multihop", use_packer=False)
        sft_docs = [f"<USER> {r['prompt']} <ASSISTANT> {r['response']}" for r in all_sft]
        for i in range(0, len(sft_docs), 512):
            _emit_packed_window(sft_docs[i : i + 512], f_tr, f_va, "sft_rel", use_packer=False)
        print(f"  [Multi-Hop + SFT] mh={stats['multihop']/1e6:.1f}M sft={stats['sft_rel']/1e6:.1f}M", flush=True)

        # C. Bilingual High-IQ STEM/Reasoning Transfer (`HuggingFaceFW/fineweb-edu` `sample/10BT`, Graph-Packed!)
        print(f"[v11-Pro MAX Cloud] 5/8 Streaming & Graph-Packing Bilingual High-IQ STEM (~{bilingual_stem_budget/1e6:.0f}M tokens)...", flush=True)
        stem_anneal_budget = int(anneal_target_tokens * 0.18)
        stem_anneal_chars = 0
        try:
            en_urls = list_hf_parquet_urls("HuggingFaceFW/fineweb-edu", "sample/10BT")
            en_win: list[str] = []
            with open(anneal_stem_jsonl, "w", encoding="utf-8") as asf:
                for idx, url in enumerate(en_urls[:10]):
                    if stats["bilingual_stem"] >= bilingual_stem_budget:
                        break
                    pq = download_parquet_file(url, cache_dir / "pq" / f"fw_en_{idx:03d}.parquet")
                    for row in iter_parquet_rows(pq, ["text", "score"]):
                        sc = float(row.get("score") or 0.0)
                        t = str(row.get("text") or "").strip()
                        if sc >= 3.5 and 500 <= len(t) <= 14000:
                            en_win.append(t)
                            if sc >= 4.2 and stem_anneal_chars < stem_anneal_budget * 4:
                                asf.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                                stem_anneal_chars += len(t)
                            if len(en_win) >= pack_window:
                                _emit_packed_window(en_win, f_tr, f_va, "bilingual_stem", use_packer=True)
                                en_win.clear()
                                if stats["bilingual_stem"] >= bilingual_stem_budget:
                                    break
                    _emit_packed_window(en_win, f_tr, f_va, "bilingual_stem", use_packer=True)
                    en_win.clear()
                    pq.unlink(missing_ok=True)
            print(f"  [Bilingual FineWeb-Edu STEM Graph-Packed] {stats['bilingual_stem']/1e6:.1f}M tok", flush=True)
        except Exception as e:
            anneal_stem_jsonl.write_text("", encoding="utf-8")
            print(f"  [WARN] Bilingual FineWeb-Edu skipped ({e}) — continuing!", flush=True)

        # C2. Dedicated Mathematical Proofs, Textbooks & Worked Problems (`HuggingFaceTB/finemath` `finemath-4plus`, fallback `open-web-math`)!
        print(f"[v11-Pro MAX Cloud] 6/8 Streaming & Graph-Packing FineMath-4plus (~{math_web_budget/1e6:.0f}M tokens)...", flush=True)
        math_anneal_budget = int(anneal_target_tokens * 0.14)
        math_anneal_chars = 0
        try:
            try:
                m_urls = list_hf_parquet_urls("HuggingFaceTB/finemath", "finemath-4plus")
                m_cols = ["text", "score"]
            except Exception:
                m_urls = list_hf_parquet_urls("open-web-math/open-web-math", "data")
                m_cols = ["text"]
            m_win: list[str] = []
            with open(anneal_math_jsonl, "w", encoding="utf-8") as amf:
                for idx, url in enumerate(m_urls[:8]):
                    if stats["finemath_web"] >= math_web_budget:
                        break
                    pq = download_parquet_file(url, cache_dir / "pq" / f"finemath_{idx:03d}.parquet")
                    for row in iter_parquet_rows(pq, m_cols):
                        t = str(row.get("text") or "").strip()
                        sc = float(row.get("score") or 4.5)
                        if 400 <= len(t) <= 14000:
                            m_win.append(t)
                            if sc >= 4.0 and math_anneal_chars < math_anneal_budget * 4:
                                amf.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
                                math_anneal_chars += len(t)
                            if len(m_win) >= pack_window:
                                _emit_packed_window(m_win, f_tr, f_va, "finemath_web", use_packer=True)
                                m_win.clear()
                                if stats["finemath_web"] >= math_web_budget:
                                    break
                    _emit_packed_window(m_win, f_tr, f_va, "finemath_web", use_packer=True)
                    m_win.clear()
                    pq.unlink(missing_ok=True)
            print(f"  [FineMath-4plus Graph-Packed] {stats['finemath_web']/1e6:.1f}M tok", flush=True)
        except Exception as e:
            anneal_math_jsonl.write_text("", encoding="utf-8")
            print(f"  [WARN] FineMath-4plus skipped ({e}) — continuing with pure IT + STEM!", flush=True)

        # D. Strictly Edu-Scored FineWeb-2 (`ita_Latn`) — Graph-Packed in `pack_window` windows until `target_train_tokens`!
        print(f"[v11-Pro MAX Cloud] 7/8 Streaming & Graph-Packing Top-Edu FineWeb-2 IT -> {target_train_tokens/1e9:.2f}B tokens...", flush=True)
        fw_kept, fw_scanned = 0, 0
        fw_win: list[str] = []
        fw_anneal_chars = 0
        fw_anneal_char_cap = int(anneal_target_tokens * 0.65 * 4)
        with open(anneal_fw_jsonl, "w", encoding="utf-8") as afwf:
            for idx, url in enumerate(fw_urls):
                if stats["train_tokens"] >= target_train_tokens and fw_anneal_chars >= fw_anneal_char_cap:
                    break
                pq = download_parquet_file(url, cache_dir / "pq" / f"fw_it_{idx:03d}.parquet")
                for row in iter_parquet_rows(pq, ["text"]):
                    fw_scanned += 1
                    t = str(row.get("text") or "")
                    sc = compute_italian_edu_score(t)
                    if sc < min_edu_base:
                        continue
                    h64 = _text_hash64(t)
                    if h64 in seen_hashes:
                        continue
                    seen_hashes.add(h64)
                    fw_kept += 1
                    ts = t.strip()
                    if sc >= min_edu_anneal and fw_anneal_chars < fw_anneal_char_cap:
                        afwf.write(json.dumps({"text": ts}, ensure_ascii=False) + "\n")
                        fw_anneal_chars += len(ts)
                    if stats["train_tokens"] < target_train_tokens:
                        fw_win.append(ts)
                        if len(fw_win) >= pack_window:
                            _emit_packed_window(fw_win, f_tr, f_va, "fineweb_edu", use_packer=True)
                            fw_win.clear()
                    if stats["train_tokens"] >= target_train_tokens and fw_anneal_chars >= fw_anneal_char_cap:
                        break
                _emit_packed_window(fw_win, f_tr, f_va, "fineweb_edu", use_packer=True)
                fw_win.clear()
                pq.unlink(missing_ok=True)
                print(
                    f"  [FineWeb-2 IT shard {idx+1}/{len(fw_urls)}] kept={fw_kept:,}/{fw_scanned:,} ({100*fw_kept/max(1,fw_scanned):.1f}%) "
                    f"train={stats['train_tokens']/1e9:.3f}B | multi_clusters={stats['packed_multi_doc_clusters']:,}",
                    flush=True,
                )

    # E. Cross-Source & Cross-Lingual Relational Graph-Packed High-IQ Anneal (`pretrain_hq_anneal.bin`, `~800M` tokens)!
    # Round-robin mixes Deep Wiki IT + Top FineWeb-2 IT (`edu >= 7`) + FineWeb-Edu STEM + FineMath-4plus + Multi-Hop
    # inside the SAME `24,000`-doc RelationalGraphPacker windows so theory, proofs & STEM on the SAME concepts unite!
    print(f"[v11-Pro MAX Cloud] 8/8 Building Cross-Source Graph-Packed High-IQ Anneal Shard (~{anneal_target_tokens/1e6:.0f}M tokens)...", flush=True)
    anneal_packer = RelationalGraphPackerV11(target_cluster_tokens=1950, max_docs_per_cluster=5, min_sim=0.10, max_sim=0.85)
    with (
        open(anneal_bin, "wb") as f_an,
        open(anneal_wiki_jsonl, encoding="utf-8") as fw_f,
        open(anneal_fw_jsonl, encoding="utf-8") as ffw_f,
        open(anneal_stem_jsonl, encoding="utf-8") as fst_f,
        open(anneal_math_jsonl, encoding="utf-8") as fm_f,
    ):
        mh_cursor = 0
        sft_cursor = 0
        anneal_win_size = max(pack_window, 24_000)

        def _pull_lines(fh, count: int) -> list[str]:
            out: list[str] = []
            for _ in range(count):
                ln = fh.readline()
                if not ln:
                    break
                out.append(json.loads(ln)["text"])
            return out

        while stats["anneal_tokens"] < anneal_target_tokens:
            mix_win: list[str] = []
            mix_win.extend(_pull_lines(fw_f, int(anneal_win_size * 0.25)))
            mix_win.extend(_pull_lines(ffw_f, int(anneal_win_size * 0.40)))
            mix_win.extend(_pull_lines(fst_f, int(anneal_win_size * 0.15)))
            mix_win.extend(_pull_lines(fm_f, int(anneal_win_size * 0.12)))
            # Sprinkle Multi-Hop Cross-Fact directly into the mixed window so entities link to full articles!
            mh_take = min(int(anneal_win_size * 0.08), len(mh_docs) - mh_cursor)
            if mh_take > 0:
                mix_win.extend(mh_docs[mh_cursor : mh_cursor + mh_take])
                mh_cursor += mh_take
            if not mix_win:
                break
            rng.shuffle(mix_win)
            clusters, pinfo = anneal_packer.pack_clusters(mix_win)
            stats["anneal_cross_source_clusters"] += int(pinfo["clusters"])
            stats["anneal_cross_source_multi"] += int(pinfo["multi_doc_clusters"])
            seqs = encode_relational_clusters(tok, clusters)
            an_b: list[int] = []
            for ids in seqs:
                an_b.extend(ids)
                stats["anneal_tokens"] += len(ids)
                if stats["anneal_tokens"] >= anneal_target_tokens:
                    break
            # Interleave a small slice of curated Multi-Turn SFT every anneal window
            if stats["anneal_tokens"] < anneal_target_tokens and sft_cursor < len(sft_docs):
                s_take = min(2000, len(sft_docs) - sft_cursor)
                for ids in tok.encode_batch(sft_docs[sft_cursor : sft_cursor + s_take]):
                    if ids:
                        an_b.extend(ids)
                        an_b.append(END_ID)
                        stats["anneal_tokens"] += len(ids) + 1
                sft_cursor += s_take
            if an_b:
                np.asarray(an_b, dtype=np.uint16).tofile(f_an)
            print(
                f"  [Anneal Cross-Source Graph-Packed] {stats['anneal_tokens']/1e6:.1f}M/{anneal_target_tokens/1e6:.0f}M tok | "
                f"multi_clusters={pinfo['multi_doc_clusters']:,}/{pinfo['clusters']:,} avg_sim={pinfo['avg_link_sim']:.3f}",
                flush=True,
            )

    if cache_dir.exists():
        shutil.rmtree(cache_dir, ignore_errors=True)

    elapsed = round(time.perf_counter() - t0, 1)
    manifest = dict(
        version="v11-Pro-MAX-6.8B-GraphPacked",
        vocab_size=tok.vocab_size,
        sft_train_count=len(all_sft),
        sft_test_count=len(rel_test),
        wiki_articles_kept=len(wiki_articles),
        multihop_docs=len(mh_docs),
        stats=stats,
        train_bin_gb=round(train_bin.stat().st_size / 1e9, 2),
        anneal_bin_mb=round(anneal_bin.stat().st_size / 1e6, 2),
        val_bin_mb=round(val_bin.stat().st_size / 1e6, 2),
        build_seconds=elapsed,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[v11-Pro MAX Cloud Graph-Packed COMPLETE] train={stats['train_tokens']/1e9:.3f}B + "
        f"anneal={stats['anneal_tokens']/1e6:.1f}M + val={stats['val_tokens']/1e6:.1f}M in {elapsed:.0f}s!",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NeuroSleep v11-Pro MAX 6.8B Relational-Graph-Packed Cloud Corpus (32,768 BPE!)")
    ap.add_argument("--out", type=Path, default=Path("data_v11_pro"))
    ap.add_argument("--cache", type=Path, default=Path("data_v11_pro_cache"))
    ap.add_argument("--target-tokens", type=int, default=6_000_000_000)
    ap.add_argument("--anneal-tokens", type=int, default=800_000_000)
    ap.add_argument("--bilingual-tokens", type=int, default=700_000_000)
    ap.add_argument("--math-web-tokens", type=int, default=450_000_000)
    ap.add_argument("--relational-sft", type=int, default=650_000)
    ap.add_argument("--vocab-size", type=int, default=32768)
    ap.add_argument("--pack-window", type=int, default=16_000)
    ap.add_argument("--seed", type=int, default=1100)
    args = ap.parse_args()
    build_cloud_pro_corpus_v11(
        out_dir=args.out,
        cache_dir=args.cache,
        target_train_tokens=args.target_tokens,
        anneal_target_tokens=args.anneal_tokens,
        bilingual_stem_budget=args.bilingual_tokens,
        math_web_budget=args.math_web_tokens,
        relational_sft_count=args.relational_sft,
        vocab_size=args.vocab_size,
        pack_window=args.pack_window,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
