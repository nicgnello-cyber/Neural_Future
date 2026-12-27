"""NeuroSleep v13 — Large-Scale CPU-Pod Corpus Builder (`11.5B + 1.8B = 13.3B` Tokens + Python/SymPy TIR SFT).

Reuses the proven v12 interleaved 9-pillar streaming pipeline (`epfml/FineWeb2-HQ` IT + capped Wikipedia IT +
`FineMath-4plus` + AST-verified `Python-Edu` + `spaCy`/`ast` `<PARSE>` + Real OASST/Aya IT dialogues),
tokenized with `TokenizerV13` (`<PYTHON>...</PYTHON>`, `<THINK>...</THINK>`, `<OBS>...</OBS>`) and paired
with `build_stratified_sft_v13` (`400k` rows) + `build_dpo_pairs_v13` (`12k` pairs)!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable

import numpy as np

from neurosleep.v11.cloud_corpus_v11 import RelationalGraphPackerV11
from neurosleep.v12.cloud_corpus_v12 import (
    _stream_pretrain_docs_hf,
    _stream_real_italian_dialogues_hf,
    annotate_paired_parse_batch,
)
from neurosleep.v12.linguistic_parser_v12 import ItalianLinguisticAnalyzerV12
from neurosleep.v13.corpus_v13 import (
    build_curated_pretrain_docs_v13,
    build_dpo_pairs_v13,
    build_stratified_sft_v13,
    save_jsonl_v13,
)
from neurosleep.v13.tokenizer_v13 import END_ID, REL_ID, TokenizerV13


def _encode_clusters_v13(tok: TokenizerV13, clusters: list[list[str]]) -> list[list[int]]:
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


def build_cloud_corpus_v13(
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
    seed: int = 13,
) -> dict[str, Any]:
    """CPU-Pod corpus builder writing `pretrain_train.bin`, `pretrain_hq_anneal.bin`, `pretrain_val.bin`,
    `sft_train_v13.jsonl`, `sft_test_v13.jsonl`, `dpo_pairs_v13.jsonl` & `tokenizer_v13.json`!
    """
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=(not offline_smoke))
    print(f"[Corpus v13-TIR] Starting build -> {out_dir} | parser={analyzer.backend} | parse={parse_ratio:.0%}/{anneal_parse_ratio:.0%}", flush=True)

    human_rows = [] if offline_smoke else _stream_real_italian_dialogues_hf(max_rows=100_000)

    if offline_smoke:
        raw_stream: list[tuple[str, str, bool]] = []
        for doc in build_curated_pretrain_docs_v13(include_paired_parse_ratio=0.0, seed=seed) * 10:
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

    packer = RelationalGraphPackerV11(target_cluster_tokens=2400, max_docs_per_cluster=5, min_sim=0.10, max_sim=0.85)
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
            seqs = _encode_clusters_v13(tok, clusters)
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
                    f"  [Corpus v13-TIR] docs={stats['docs_seen']:,} | train={stats['train_tokens']/1e9:.2f}B/{train_target_tokens/1e9:.2f}B "
                    f"| anneal={stats['anneal_tokens']/1e9:.2f}B/{anneal_target_tokens/1e9:.2f}B | {stats['train_tokens']/dt:,.0f} tok/s",
                    flush=True,
                )
            if stats["train_tokens"] >= train_target_tokens and stats["anneal_tokens"] >= anneal_target_tokens:
                break

        _flush_window(win_train, f_tr, "train_tokens", ratio=parse_ratio, is_val_split=True)
        _flush_window(win_anneal, f_an, "anneal_tokens", ratio=anneal_parse_ratio, is_val_split=False)

    all_ext = human_rows + mined_parse_sft
    sft_train = build_stratified_sft_v13(total_rows=sft_total_rows, seed=seed, external_human_rows=all_ext)
    sft_test = build_stratified_sft_v13(total_rows=min(1000, max(50, sft_total_rows // 20)), seed=seed + 999, external_human_rows=all_ext)
    dpo_pairs = build_dpo_pairs_v13(count=dpo_pairs_count, seed=seed + 500)

    save_jsonl_v13(sft_train, out_dir / "sft_train_v13.jsonl")
    save_jsonl_v13(sft_test, out_dir / "sft_test_v13.jsonl")
    save_jsonl_v13(dpo_pairs, out_dir / "dpo_pairs_v13.jsonl")

    manifest = dict(
        version="v13-TIR-13.3B-UnifiedLLM-PythonSymPy",
        vocab_size=tok.vocab_size,
        tokenizer_backend=tok.backend,
        parser_backend=analyzer.backend,
        stats=stats,
        domain_counts=domain_counts,
        sft_train_count=len(sft_train),
        sft_test_count=len(sft_test),
        dpo_pairs_count=len(dpo_pairs),
        seconds=round(time.perf_counter() - t0, 1),
    )
    (out_dir / "manifest_v13.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Corpus v13-TIR] DONE in {manifest['seconds']}s | stats={stats} | domains={domain_counts}", flush=True)
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build NeuroSleep v13-TIR 13.3B Corpus (CPU Pod Optimized)")
    ap.add_argument("--out", type=Path, default=Path("data_v13"))
    ap.add_argument("--train-tokens", type=int, default=11_500_000_000)
    ap.add_argument("--anneal-tokens", type=int, default=1_800_000_000)
    ap.add_argument("--val-tokens", type=int, default=25_000_000)
    ap.add_argument("--sft-rows", type=int, default=400_000)
    ap.add_argument("--dpo-pairs", type=int, default=12_000)
    ap.add_argument("--parse-ratio", type=float, default=0.20)
    ap.add_argument("--anneal-parse-ratio", type=float, default=0.45)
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
        offline_smoke=args.offline_smoke,
    )


if __name__ == "__main__":
    main()
