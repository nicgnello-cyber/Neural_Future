"""Tagged Real-World + Synthetic Italian Conceptual Corpus Builder for NeuroSleep v10.

Every single cluster and chain in `data_v10/` carries an explicit semantic mode (`V10_MODES`):
  - `CHAT`:         DeepMount00/italian_conversations + teelinsan/camoscio + alpaca-gpt4-italian + identity
  - `RAGIONAMENTO`: 5x synthetic logic/world/causal/syllogism + common-sense `noop_trap` + PAWS-X + LingNLI
  - `MATE`:         synthetic arith/algebra + 19 new `math_v10` commands (2nd deg, PEMDAS, verify, calculus,
                    combinatorics, physics) + `math_multistep` Agentic `TOOL:/OBS:` chains + GSM8K-it
  - `CONOSCENZA`:   SQuAD-it + ReDiX/QA-ita-200k + anakin87/fine-instructions-ita-70k (short clean explanations)
  - `NARRATIVA`:    local cleaned books in `data_raw_it/*.{pdf,txt,md}` (STRICTLY isolated under `NARRATIVA`!)
  - `INCERTO`:      random gibberish (`kokkode`) & incomplete queries (`modulo di 43`) for OOD calibration!

Also produces:
  - `tokenizer.json` (8,192-token Hybrid Italian BPE, ASCII digits `0..9` strictly atomic!)
  - `formal_pairs_train.jsonl` & `formal_pairs_test.jsonl` (balanced prose -> MathNet v10 command OR `"non"`)
  - `chains_test_synth.jsonl` (apples-to-apples benchmark vs v9.1–v9.5!)
  - Strict zero-leakage audit (`exact_text_overlaps == 0`, `full_leaked_test_entities == []`)

Usage:
  python -m neurosleep.v10.build_corpus_v10 --out data_v10 --vocab-size 8192
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from neurosleep.v9.build_corpus_it import (
    _clean_text,
    _contains_forbidden,
    _extract_pdf_text,
    _is_clean_prose_sentence,
    _looks_like_drama_or_archaic_verse,
    _normalize_book_text,
    _split_sentences,
    _test_only_forbidden_tokens,
    convert_gsm8k_italian,
    convert_paws_italian,
    convert_squad_italian,
    convert_xnli_italian,
    fetch_hf_rows,
)
from neurosleep.v9.dataset import (
    STARTER_HUMAN_OOD,
    V9_DOMAINS,
    audit_zero_leakage,
    sample_equivalence_cluster,
    sample_state_chain,
    save_jsonl,
)
from neurosleep.v9.tokenizer import HybridItalianTokenizer
from neurosleep.v10.math_prose_v10 import (
    build_chat_identity_chains,
    sample_math_v10_item,
    sample_math_verify_item,
    sample_multistep_agentic_item,
    sample_noop_trap_item,
    sample_uncertain_item,
    sample_varied_natural_math_item,
)
from neurosleep.v10.modes import MODE_TO_ID, V10_FORMAL_PREFIXES, infer_mode_from_domain
from neurosleep.v10.roles import annotate_chain_roles, extract_italian_semantic_roles
from neurosleep.v10.verifier_v10 import solve_formal_oracle, verify_formal_answer

_MD_STRIP_RE = re.compile(r"[`*_#]+")
_CODE_OR_SQL_RE = re.compile(
    r"(?:```|\b(?:def|import|return|printf|console\.log|select|from\s+table|order\s+by|seleziona|ordina\s+per|python|javascript|typescript|html|css|sql|c\+\+|java|php|bash|regex|json|xml|query|codice\s+sorgente|funzione\s+map|array|variabile|ciclo\s+for)\b|</?[a-z]+>)",
    re.IGNORECASE,
)
_ENG_HEAVY_RE = re.compile(r"\b(?:the|and|with|this|that|from|your|have|would|should|because|between)\b", re.IGNORECASE)
_BROKEN_LIST_TAIL_RE = re.compile(r"(?:\s*[^.!?]*:\s*\d+\.?|\s+\d+\.\s*)$")
_GSM8K_OP_RE = re.compile(r"(?<![.\d])(\d{1,7})\s*([+\-*/x×])\s*(\d{1,7})\s*=\s*(-?\d{1,9})(?![.\d])")
_WIKI_SKIP_TITLE_RE = re.compile(
    r"^(?:Lista\b|Elenco\b|Cronologia\b|Anni\s+\d+|Categoria:|File:|Template:|\d{1,4}$|\d{1,2}\s+(?:gennaio|febbraio|marzo|aprile|maggio|giugno|luglio|agosto|settembre|ottobre|novembre|dicembre)\b)",
    re.IGNORECASE,
)
_WIKI_TAIL_CUT_RE = re.compile(
    r"\n\s*(?:Note|Bibliografia|Voci correlate|Altri progetti|Collegamenti esterni|Fonti|Riferimenti)\s*\n",
    re.IGNORECASE,
)
_WIKI_GEO_STUB_RE = re.compile(
    r"\bè\s+(?:un\s+comune|una\s+frazione|una\s+località|un\s+villaggio|un\s+quartiere|un\s+distretto|una\s+parrocchia|un\s+municipio)\b",
    re.IGNORECASE,
)

RECOMMENDED_MODE_SAMPLING_WEIGHTS: dict[str, float] = {
    "MATE": 0.30,
    "RAGIONAMENTO": 0.28,
    "CHAT": 0.22,
    "CONOSCENZA": 0.12,
    "NARRATIVA": 0.05,
    "INCERTO": 0.03,
}


def _parse_book_metadata(filename: str) -> tuple[str, str]:
    """Parse `(title, author)` cleanly from PDF/TXT filenames like `Uno, nessuno e centomila - Luigi Pirandello - PDF.pdf`."""
    stem = Path(filename).stem
    stem = re.sub(r"\s*-\s*(?:PDF|FACSIMIL)\b", "", stem, flags=re.IGNORECASE).strip()
    parts = [p.strip() for p in stem.split(" - ") if p.strip()]
    title = parts[0] if parts else stem
    author = parts[1] if len(parts) >= 2 else "Sconosciuto"
    author = re.sub(r"Resultados de la b[uú]squeda\s+Resultados web\s+", "", author, flags=re.IGNORECASE).strip()
    return title, author


def ingest_full_books_6sent_tagged(
    raw_dir: Path,
    span_len: int = 6,
    stride: int = 3,
    skip_drama_and_archaic: bool = True,
    mode: str = "NARRATIVA",
    domain: str = "custom_text_it",
    style: str = "prosa_classica",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Ingest ALL clean `span_len`-sentence paragraphs from local `.pdf/.txt/.md` books with full metadata!

    Uses 100% of every clean prose book (instead of throwing away 83%!) and tags them cleanly under
    `mode` (`NARRATIVA` for `data_raw_it/` literary books, or `CONOSCENZA` for modern science/logic
    books placed inside `data_raw_it/conoscenza/`!).
    """
    if not raw_dir.exists():
        return [], [], []
    files = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in (".txt", ".md", ".pdf")
        and p.stem.lower() != "readme"
    )
    tr_chains: list[dict[str, Any]] = []
    te_chains: list[dict[str, Any]] = []
    book_catalog: list[dict[str, Any]] = []

    for doc_path in files:
        if doc_path.suffix.lower() == ".pdf":
            raw = _extract_pdf_text(doc_path)
            if not raw.strip():
                print(f"  [warn] {doc_path.name}: nessun testo estraibile", flush=True)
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
        eff_len = span_len if len(sents) >= span_len else min(len(sents), 4)
        if eff_len < 4:
            continue
        blocks = [sents[i:i + eff_len] for i in range(0, len(sents) - eff_len + 1, stride)]
        if not blocks:
            continue
        title, author = _parse_book_metadata(doc_path.name)
        cut = max(1, int(len(blocks) * 0.95))
        for b in blocks[:cut]:
            tr_chains.append(_tag_record(dict(
                domain=domain, split="train", steps=b, answer=b[-1],
                source_book=title, author=author, style=style,
            ), mode))
        for b in blocks[cut:]:
            te_chains.append(_tag_record(dict(
                domain=domain, split="test", steps=b, answer=b[-1],
                source_book=title, author=author, style=style,
            ), mode))
        book_catalog.append(dict(title=title, author=author, mode=mode, n_train=cut, n_test=len(blocks) - cut, span_len=eff_len))
        print(f"  [book-{mode.lower()}] {title} ({author}): {cut} train + {len(blocks)-cut} test ({eff_len}-sent blocks!)", flush=True)
    return tr_chains, te_chains, book_catalog


def _is_clean_italian_dialogue(text: str) -> bool:
    """Reject code dumps, translated SQL, HTML, and English-contaminated rows."""
    if _CODE_OR_SQL_RE.search(text):
        return False
    if len(_ENG_HEAVY_RE.findall(text)) >= 2:
        return False
    return True


def _strip_outer_quotes(s: str) -> str:
    s = s.strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        return s[1:-1].strip()
    return s


def _compact_reply(s: str, max_chars: int = 240, require_terminal_punct: bool = True) -> str:
    """Keep crisp 1-2 sentence Italian replies cleanly (zero broken `Ecco...: 1.` list stubs!)."""
    s = _strip_outer_quotes(_MD_STRIP_RE.sub("", _clean_text(s)))
    if not s or not _is_clean_italian_dialogue(s):
        return ""
    if len(s) <= max_chars:
        out = s
    else:
        sents = _split_sentences(s, min_len=12, max_len=max_chars)
        if not sents:
            return ""
        out = sents[0]
        if len(sents) >= 2 and len(out) + 1 + len(sents[1]) <= max_chars:
            out = out + " " + sents[1]
    # Remove trailing truncated numbered-list introductions like "Ecco alcuni consigli: 1."
    out = _BROKEN_LIST_TAIL_RE.sub("", out).strip()
    if re.search(r"(?:^|\s)1\.\s", out):
        # Keep only the clean prose sentence before a numbered list stub
        out = re.split(r"(?:^|\s)1\.\s", out, maxsplit=1)[0].strip()
        out = re.sub(r"[^.!?]*:$", "", out).strip()
    if len(out) < 8:
        return ""
    if require_terminal_punct and not out.endswith((".", "!", "?", '"', ")")):
        # Try keeping up to the last complete sentence boundary
        m_last = max(out.rfind("."), out.rfind("!"), out.rfind("?"))
        if m_last >= 12:
            out = out[:m_last + 1].strip()
        else:
            return ""
    return out


def _enrich_gsm8k_with_verified_tools(chains: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extract oracle-verified `TOOL:` / `OBS:` steps inside real Italian GSM8K reasoning chains!
    Teaches the Agentic Multi-Step Concept Loop to invoke MathNet v10 across real multi-step word problems!
    """
    op_map = {"+": "somma", "-": "sottrai", "*": "moltiplica", "x": "moltiplica", "×": "moltiplica", "/": "dividi"}
    enriched: list[dict[str, Any]] = []
    for ch in chains:
        steps = ch["steps"]
        if len(steps) < 3:
            enriched.append(ch)
            continue
        new_steps: list[str] = [steps[0]]
        for s in steps[1:-1]:
            matches = list(_GSM8K_OP_RE.finditer(s))
            added_tool = False
            for m in matches[:2]:
                a_s, op_s, b_s, res_s = m.group(1), m.group(2), m.group(3), m.group(4)
                cmd_name = op_map.get(op_s)
                if not cmd_name or (cmd_name == "dividi" and int(b_s) == 0):
                    continue
                f_cmd = f"{cmd_name} {a_s} {b_s}"
                try:
                    exact = solve_formal_oracle(f_cmd)
                except Exception:
                    continue
                if exact == res_s:
                    new_steps.append(f"TOOL: {f_cmd}")
                    new_steps.append(f"OBS: {res_s}")
                    added_tool = True
            if not added_tool:
                new_steps.append(s)
        new_steps.append(steps[-1])
        enriched.append(dict(ch, steps=new_steps))
    return enriched


def _tag_record(rec: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    m = mode or rec.get("mode") or infer_mode_from_domain(rec.get("domain", ""))
    rec["mode"] = m
    rec["mode_id"] = MODE_TO_ID[m]
    return rec


# ---------------------------------------------------------------------------
# Converters for Modern Italian Chat & Instruction Datasets
# ---------------------------------------------------------------------------

def convert_italian_conversations(
    rows: list[dict[str, Any]],
    split: str,
    domain: str = "chat_it",
    mode: str = "CHAT",
) -> list[dict[str, Any]]:
    """Convert `DeepMount00/italian_conversations` (`conversation`: [{role, content}, ...]) into crisp chat chains."""
    chains: list[dict[str, Any]] = []
    for r in rows:
        conv = r.get("conversation") or r.get("conversations") or []
        if not isinstance(conv, list) or len(conv) < 2:
            continue
        raw_u0 = str(conv[0].get("content") or conv[0].get("value") or "")
        raw_a0 = str(conv[1].get("content") or conv[1].get("value") or "")
        if not _is_clean_italian_dialogue(raw_u0) or not _is_clean_italian_dialogue(raw_a0):
            continue
        u0 = _compact_reply(raw_u0, max_chars=260, require_terminal_punct=False)
        a0 = _compact_reply(raw_a0, max_chars=260, require_terminal_punct=True)
        if not u0 or not a0 or len(u0) < 4 or len(a0) < 10:
            continue
        steps = [u0, a0]
        ans = a0
        if len(conv) >= 4:
            raw_u1 = str(conv[2].get("content") or conv[2].get("value") or "")
            raw_a1 = str(conv[3].get("content") or conv[3].get("value") or "")
            if _is_clean_italian_dialogue(raw_u1) and _is_clean_italian_dialogue(raw_a1):
                u1 = _compact_reply(raw_u1, max_chars=260, require_terminal_punct=False)
                a1 = _compact_reply(raw_a1, max_chars=260, require_terminal_punct=True)
                if u1 and a1 and len(u1) >= 4 and len(a1) >= 10:
                    steps = [u0, a0, u1, a1]
                    ans = a1
        chains.append(_tag_record(dict(domain=domain, split=split, steps=steps, answer=ans), mode))
    return chains


def convert_camoscio_italian(
    rows: list[dict[str, Any]],
    split: str,
    domain: str = "camoscio_it",
    mode: str = "CHAT",
) -> list[dict[str, Any]]:
    """Convert `teelinsan/camoscio` (`instruction`, `input`, `output`) into crisp modern Italian QA chains."""
    chains: list[dict[str, Any]] = []
    for r in rows:
        raw_inst = str(r.get("instruction") or "")
        raw_inp = str(r.get("input") or "")
        raw_out = str(r.get("output") or "")
        if not _is_clean_italian_dialogue(raw_inst) or not _is_clean_italian_dialogue(raw_out):
            continue
        inst = _strip_outer_quotes(_clean_text(raw_inst))
        inp = _strip_outer_quotes(_clean_text(raw_inp))
        out = _compact_reply(raw_out, max_chars=240, require_terminal_punct=True)
        if not inst or not out or len(inst) > 200 or len(out) < 8:
            continue
        if inp and len(inp) <= 180 and _is_clean_italian_dialogue(inp):
            steps = [inst, inp, out]
        elif inp:
            continue
        else:
            steps = [inst, out]
        chains.append(_tag_record(dict(domain=domain, split=split, steps=steps, answer=out), mode))
    return chains


def convert_wikipedia_italian(
    rows: list[dict[str, Any]],
    split: str,
    rng: random.Random,
    domain: str = "wiki_it",
    mode: str = "CONOSCENZA",
    max_blocks_per_article: int = 4,
) -> list[dict[str, Any]]:
    """Convert `wikimedia/wikipedia` (`20231101.it`) into clean modern Italian encyclopedic chains:
      1) 1 crisp Q&A definition chain per article (`Che cos'è X?` -> 1-2 sentence lead explanation),
      2) up to `max_blocks_per_article` clean 6-sentence encyclopedic paragraphs for Text-JEPA!
    """
    q_templates = (
        "Che cos'è {t}?",
        "Spiegami brevemente {t}.",
        "Parlami di {t}.",
        "Di cosa si occupa o cosa riguarda {t}?",
        "Fornisci una breve spiegazione su {t}.",
    )
    chains: list[dict[str, Any]] = []
    for r in rows:
        title = _clean_text(str(r.get("title") or ""))
        raw_text = str(r.get("text") or "")
        if not title or len(title) < 3 or len(title) > 70 or "(disambigua)" in title.lower():
            continue
        if _WIKI_SKIP_TITLE_RE.match(title):
            continue
        if len(raw_text) < 800 or "può riferirsi a" in raw_text[:260].lower():
            continue
        # Reject repetitive geographic municipality/frazione stubs ("X è un comune italiano della provincia di...")!
        if _WIKI_GEO_STUB_RE.search(raw_text[:320]):
            continue
        # Cut trailing Wikipedia boilerplate sections (Note, Bibliografia, Voci correlate, ...)
        m_cut = _WIKI_TAIL_CUT_RE.search(raw_text)
        body = raw_text[:m_cut.start()] if m_cut else raw_text

        clean_sents: list[str] = []
        for para in body.split("\n"):
            p = para.strip()
            if len(p) < 60 or not p.endswith((".", "!", "?", '"', ")")):
                continue
            for s in _split_sentences(p, min_len=25, max_len=220):
                if (
                    s[0].isupper()
                    and s.endswith((".", "!", "?"))
                    and _is_clean_prose_sentence(s)
                    and _is_clean_italian_dialogue(s)
                ):
                    clean_sents.append(s)
            if len(clean_sents) >= 30:
                break

        if len(clean_sents) < 4:
            continue

        # 1. Crisp Q&A explanation from the article lead (1-2 clean sentences, <= 240 chars)
        lead = clean_sents[0]
        if len(clean_sents) >= 2 and len(lead) + 1 + len(clean_sents[1]) <= 240:
            lead = lead + " " + clean_sents[1]
        if 30 <= len(lead) <= 245:
            q_txt = rng.choice(q_templates).format(t=title)
            chains.append(_tag_record(dict(
                domain=domain, split=split, steps=[q_txt, lead], answer=lead,
                source_book=f"Wikipedia: {title}", style="enciclopedico_qa", is_qa=True,
            ), mode))

        # 2. 6-sentence encyclopedic paragraphs for Masked-Span Text-JEPA (up to max_blocks_per_article)
        if len(clean_sents) >= 6:
            blocks = [clean_sents[i:i + 6] for i in range(0, len(clean_sents) - 5, 4)]
            for b in blocks[:max_blocks_per_article]:
                chains.append(_tag_record(dict(
                    domain=domain, split=split, steps=b, answer=b[-1],
                    source_book=f"Wikipedia: {title}", style="enciclopedico", is_qa=False,
                ), mode))
    return chains


# ---------------------------------------------------------------------------
# Unified v10 Corpus Builder (6 Tagged Modes + 8192 BPE + Formal Pairs v10)
# ---------------------------------------------------------------------------

def build_v10_corpus(
    out_dir: Path,
    raw_dir: Path = Path("data_raw_it"),
    vocab_size: int = 8192,
    n_synth_train_clusters: int = 24000,
    n_synth_test_clusters: int = 1500,
    n_synth_train_chains: int = 18000,
    n_synth_test_chains: int = 1500,
    n_math_v10_train: int = 6000,
    n_math_v10_test: int = 400,
    n_varied_math_train: int = 4500,
    n_varied_math_test: int = 300,
    n_verify_train: int = 2500,
    n_verify_test: int = 200,
    n_multistep_train: int = 2500,
    n_multistep_test: int = 200,
    n_noop_train: int = 450,
    n_noop_test: int = 100,
    n_uncertain_train: int = 600,
    n_uncertain_test: int = 120,
    n_chat_id_train: int = 70,
    chat_conv_rows: int = 5000,
    camoscio_rows: int = 5000,
    alpaca_rows: int = 3000,
    fine_inst_rows: int = 2500,
    paws_train: int = 6000,
    paws_test: int = 400,
    xnli_train: int = 6000,
    xnli_test: int = 400,
    squad_train: int = 6000,
    squad_test: int = 400,
    gsm8k_train: int = 5400,
    gsm8k_test: int = 500,
    redix_train: int = 2300,
    redix_test: int = 200,
    wiki_rows: int = 1200,
    book_span_len: int = 6,
    reuse_tokenizer: Path | None = None,
    offline_only: bool = False,
    seed: int = 10001,
) -> dict[str, Any]:
    """Build the full tagged NeuroSleep v10 corpus (`data_v10/`) with 0% leakage & 8,192-token Hybrid BPE."""
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = raw_dir / "hf_cache"
    rng = random.Random(seed)
    forbidden = _test_only_forbidden_tokens()

    # 1. Core 6-domain synthetic reasoning (tagged with RAGIONAMENTO / MATE)
    tr_cl = [_tag_record(sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train")) for i in range(n_synth_train_clusters)]
    te_cl = [_tag_record(sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test")) for i in range(n_synth_test_clusters)]
    tr_ch_raw = [_tag_record(sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train")) for i in range(n_synth_train_chains)]
    # Anti-Microfamilies pruning: slim legacy v9 `arith_prose` rigid `"stato finale:"` chains in chains_train
    # (keep ALL arith_prose formal_pairs + real gsm8k_it + clean varied TOOL:/OBS: chains!)
    tr_ch: list[dict[str, Any]] = []
    _n_arith_kept = 0
    for ch in tr_ch_raw:
        if ch["domain"] == "arith_prose":
            if _n_arith_kept >= 800:
                continue
            _n_arith_kept += 1
        tr_ch.append(ch)
    te_ch = [_tag_record(sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test")) for i in range(n_synth_test_chains)]

    # Keep dedicated positive/negative formal pairs for MathNet v10 router (`BOS_FORMAL` / `tool_head`)!
    fp_tr_pos: list[dict[str, str]] = []
    fp_tr_neg: list[dict[str, str]] = []
    fp_te_pos: list[dict[str, str]] = []
    fp_te_neg: list[dict[str, str]] = []

    # 2. New v10 synthetic domains: math_v10, math_verify, math_multistep, noop_trap, chat_identity, uncertain_ood!
    v10_tr_cl: list[dict[str, Any]] = []
    v10_te_cl: list[dict[str, Any]] = []
    v10_tr_ch: list[dict[str, Any]] = []
    v10_te_ch: list[dict[str, Any]] = []

    oracle_checked = 0
    for _ in range(n_math_v10_train):
        cl, ch, (pr, fm) = sample_math_v10_item(rng, "train")
        vr = verify_formal_answer(fm, ch["answer"])
        if not vr.ok:
            raise RuntimeError(f"Oracle audit failed on generated math_v10 train sample {fm}: {vr}")
        oracle_checked += 1
        v10_tr_cl.append(_tag_record(cl, "MATE"))
        v10_tr_ch.append(_tag_record(ch, "MATE"))
        for v_pr in cl["views"]:
            fp_tr_pos.append(dict(prose=v_pr, formal=fm, mode="MATE", domain="math_v10"))
    for _ in range(n_math_v10_test):
        cl, ch, (pr, fm) = sample_math_v10_item(rng, "test")
        vr = verify_formal_answer(fm, ch["answer"])
        if not vr.ok:
            raise RuntimeError(f"Oracle audit failed on generated math_v10 test sample {fm}: {vr}")
        oracle_checked += 1
        v10_te_cl.append(_tag_record(cl, "MATE"))
        v10_te_ch.append(_tag_record(ch, "MATE"))
        fp_te_pos.append(dict(prose=pr, formal=fm, mode="MATE", domain="math_v10"))

    for _ in range(n_verify_train):
        cl, ch, (pr, fm) = sample_math_verify_item(rng, "train")
        vr = verify_formal_answer(fm, ch["answer"])
        if not vr.ok:
            raise RuntimeError(f"Oracle audit failed on generated math_verify train sample {fm}: {vr}")
        oracle_checked += 1
        v10_tr_cl.append(_tag_record(cl, "MATE"))
        v10_tr_ch.append(_tag_record(ch, "MATE"))
        for v_pr in cl["views"][:2]:
            fp_tr_pos.append(dict(prose=v_pr, formal=fm, mode="MATE", domain="math_verify"))
    for _ in range(n_verify_test):
        cl, ch, (pr, fm) = sample_math_verify_item(rng, "test")
        vr = verify_formal_answer(fm, ch["answer"])
        if not vr.ok:
            raise RuntimeError(f"Oracle audit failed on generated math_verify test sample {fm}: {vr}")
        oracle_checked += 1
        v10_te_cl.append(_tag_record(cl, "MATE"))
        v10_te_ch.append(_tag_record(ch, "MATE"))
        fp_te_pos.append(dict(prose=pr, formal=fm, mode="MATE", domain="math_verify"))

    for _ in range(n_multistep_train):
        v10_tr_ch.append(_tag_record(sample_multistep_agentic_item(rng, "train"), "MATE"))
    for _ in range(n_multistep_test):
        v10_te_ch.append(_tag_record(sample_multistep_agentic_item(rng, "test"), "MATE"))

    # 2b. Rich natural Italian math prose (reversed operand order, large asymmetric subtractions, 52-family BOS_FORMAL!)
    for _ in range(n_varied_math_train):
        ch, pairs = sample_varied_natural_math_item(rng, "train")
        v10_tr_ch.append(_tag_record(ch, "MATE"))
        for v_pr, fm in pairs:
            fp_tr_pos.append(dict(prose=v_pr, formal=fm, mode="MATE", domain="math_v10"))
    for _ in range(n_varied_math_test):
        ch, pairs = sample_varied_natural_math_item(rng, "test")
        v10_te_ch.append(_tag_record(ch, "MATE"))
        for v_pr, fm in pairs[:1]:
            fp_te_pos.append(dict(prose=v_pr, formal=fm, mode="MATE", domain="math_v10"))

    for _ in range(n_noop_train):
        ch, (pr, fm) = sample_noop_trap_item(rng, "train")
        v10_tr_ch.append(_tag_record(ch, "RAGIONAMENTO"))
        fp_tr_neg.append(dict(prose=pr, formal=fm, mode="RAGIONAMENTO", domain="noop_trap"))
    for _ in range(n_noop_test):
        ch, (pr, fm) = sample_noop_trap_item(rng, "test")
        v10_te_ch.append(_tag_record(ch, "RAGIONAMENTO"))
        fp_te_neg.append(dict(prose=pr, formal=fm, mode="RAGIONAMENTO", domain="noop_trap"))

    for _ in range(n_uncertain_train):
        ch, (pr, fm) = sample_uncertain_item(rng, "train")
        v10_tr_ch.append(_tag_record(ch, "INCERTO"))
        fp_tr_neg.append(dict(prose=pr, formal=fm, mode="INCERTO", domain=ch["domain"]))
    for _ in range(n_uncertain_test):
        ch, (pr, fm) = sample_uncertain_item(rng, "test")
        v10_te_ch.append(_tag_record(ch, "INCERTO"))
        fp_te_neg.append(dict(prose=pr, formal=fm, mode="INCERTO", domain=ch["domain"]))

    chat_id_tr, chat_id_te = build_chat_identity_chains(rng, n_train=n_chat_id_train, n_test=12)
    for c in chat_id_tr:
        v10_tr_ch.append(_tag_record(c, "CHAT"))
        fp_tr_neg.append(dict(prose=c["steps"][0], formal="non", mode="CHAT", domain="chat_identity"))
    for c in chat_id_te:
        v10_te_ch.append(_tag_record(c, "CHAT"))
        fp_te_neg.append(dict(prose=c["steps"][0], formal="non", mode="CHAT", domain="chat_identity"))

    # Also collect formal pairs from v9 synthetic arith/algebra clusters!
    for c in tr_cl:
        f_txt = c.get("formal", "").strip().lower()
        if f_txt.startswith(V10_FORMAL_PREFIXES):
            for v in c["views"]:
                if v.strip().lower() != f_txt:
                    fp_tr_pos.append(dict(prose=v, formal=f_txt, mode="MATE", domain=c["domain"]))
        else:
            fp_tr_neg.append(dict(prose=c["views"][0], formal="non", mode=c["mode"], domain=c["domain"]))
    for c in te_cl:
        f_txt = c.get("formal", "").strip().lower()
        if f_txt.startswith(V10_FORMAL_PREFIXES):
            for v in c["views"][:2]:
                if v.strip().lower() != f_txt:
                    fp_te_pos.append(dict(prose=v, formal=f_txt, mode="MATE", domain=c["domain"]))
        else:
            fp_te_neg.append(dict(prose=c["views"][0], formal="non", mode=c["mode"], domain=c["domain"]))

    # 3. Real Italian Datasets from HF (reuses existing cache + fetches modern CHAT datasets!)
    ext_stats: dict[str, dict[str, int]] = {}
    ext_tr_cl: list[dict[str, Any]] = []
    ext_te_cl: list[dict[str, Any]] = []
    ext_tr_ch: list[dict[str, Any]] = []
    ext_te_ch: list[dict[str, Any]] = []

    if not offline_only:
        # 3a. [CHAT] DeepMount00/italian_conversations
        print("[v10-corpus] Fetching DeepMount00/italian_conversations ([CHAT]) ...", flush=True)
        dc_rows = fetch_hf_rows("DeepMount00/italian_conversations", "default", "train", chat_conv_rows, cache_dir)
        cut_dc = int(len(dc_rows) * 0.94)
        dc_tr = convert_italian_conversations(dc_rows[:cut_dc], "train", domain="chat_it", mode="CHAT")
        dc_te = convert_italian_conversations(dc_rows[cut_dc:], "test", domain="chat_it", mode="CHAT")
        ext_tr_ch.extend(dc_tr)
        ext_te_ch.extend(dc_te)
        ext_stats["italian_conversations"] = dict(tr_ch=len(dc_tr), te_ch=len(dc_te))

        # 3b. [CHAT] teelinsan/camoscio
        print("[v10-corpus] Fetching teelinsan/camoscio ([CHAT]) ...", flush=True)
        cm_rows = fetch_hf_rows("teelinsan/camoscio", "default", "train", camoscio_rows, cache_dir)
        cut_cm = int(len(cm_rows) * 0.94)
        cm_tr = convert_camoscio_italian(cm_rows[:cut_cm], "train", domain="camoscio_it", mode="CHAT")
        cm_te = convert_camoscio_italian(cm_rows[cut_cm:], "test", domain="camoscio_it", mode="CHAT")
        ext_tr_ch.extend(cm_tr)
        ext_te_ch.extend(cm_te)
        ext_stats["camoscio_it"] = dict(tr_ch=len(cm_tr), te_ch=len(cm_te))

        # 3c. [CHAT] FreedomIntelligence/alpaca-gpt4-italian
        print("[v10-corpus] Fetching FreedomIntelligence/alpaca-gpt4-italian ([CHAT]) ...", flush=True)
        al_rows = fetch_hf_rows("FreedomIntelligence/alpaca-gpt4-italian", "default", "train", alpaca_rows, cache_dir)
        cut_al = int(len(al_rows) * 0.94)
        al_tr = convert_italian_conversations(al_rows[:cut_al], "train", domain="alpaca_it", mode="CHAT")
        al_te = convert_italian_conversations(al_rows[cut_al:], "test", domain="alpaca_it", mode="CHAT")
        ext_tr_ch.extend(al_tr)
        ext_te_ch.extend(al_te)
        ext_stats["alpaca_gpt4_it"] = dict(tr_ch=len(al_tr), te_ch=len(al_te))

        # 3d. [CONOSCENZA] anakin87/fine-instructions-ita-70k
        print("[v10-corpus] Fetching anakin87/fine-instructions-ita-70k ([CONOSCENZA]) ...", flush=True)
        fi_rows = fetch_hf_rows("anakin87/fine-instructions-ita-70k", "default", "train", fine_inst_rows, cache_dir)
        cut_fi = int(len(fi_rows) * 0.94)
        fi_tr = convert_italian_conversations(fi_rows[:cut_fi], "train", domain="science_explain_it", mode="CONOSCENZA")
        fi_te = convert_italian_conversations(fi_rows[cut_fi:], "test", domain="science_explain_it", mode="CONOSCENZA")
        ext_tr_ch.extend(fi_tr)
        ext_te_ch.extend(fi_te)
        ext_stats["fine_instructions_it"] = dict(tr_ch=len(fi_tr), te_ch=len(fi_te))

        # 3e. [RAGIONAMENTO] PAWS-X Italian: KEEP 100% in equivalence clusters (Encoder JEPA gold!),
        #     REMOVE from chains_train so Core NEVER leaks `"domanda: le due frasi hanno lo stesso significato?"`!
        print("[v10-corpus] Loading ZurichNLP/paws-x-italian (equivalence clusters ONLY!) ...", flush=True)
        p_tr = fetch_hf_rows("ZurichNLP/paws-x-italian", None, "train", paws_train, cache_dir)
        p_te = fetch_hf_rows("ZurichNLP/paws-x-italian", None, "test", paws_test, cache_dir)
        pcl_tr, _ = convert_paws_italian(p_tr, "train")
        pcl_te, _ = convert_paws_italian(p_te, "test")
        ext_tr_cl.extend(_tag_record(c, "RAGIONAMENTO") for c in pcl_tr)
        ext_te_cl.extend(_tag_record(c, "RAGIONAMENTO") for c in pcl_te)
        ext_stats["paws_x_it"] = dict(tr_cl=len(pcl_tr), tr_ch=0, te_cl=len(pcl_te), te_ch=0)

        # 3f. [RAGIONAMENTO] LingNLI Italian (cached!)
        print("[v10-corpus] Loading maximoss/lingnli-multi ([RAGIONAMENTO]) ...", flush=True)
        x_tr = fetch_hf_rows("maximoss/lingnli-multi", "default", "train", xnli_train, cache_dir, where='"language"=\'it\'')
        x_te = fetch_hf_rows("maximoss/lingnli-multi", "default", "validation", xnli_test, cache_dir, where='"language"=\'it\'')
        xcl_tr, xch_tr = convert_xnli_italian(x_tr, "train")
        xcl_te, xch_te = convert_xnli_italian(x_te, "test")
        ext_tr_cl.extend(_tag_record(c, "RAGIONAMENTO") for c in xcl_tr)
        ext_te_cl.extend(_tag_record(c, "RAGIONAMENTO") for c in xcl_te)
        ext_tr_ch.extend(_tag_record(c, "RAGIONAMENTO") for c in xch_tr)
        ext_te_ch.extend(_tag_record(c, "RAGIONAMENTO") for c in xch_te)
        ext_stats["lingnli_it"] = dict(tr_cl=len(xcl_tr), tr_ch=len(xch_tr), te_cl=len(xcl_te), te_ch=len(xch_te))

        # 3g. [CONOSCENZA] SQuAD-it + ReDiX Wikipedia QA (cached!)
        print("[v10-corpus] Loading crux82/squad_it + ReDiX/QA-ita-200k ([CONOSCENZA]) ...", flush=True)
        s_tr = fetch_hf_rows("crux82/squad_it", None, "train", squad_train, cache_dir)
        s_te = fetch_hf_rows("crux82/squad_it", None, "test", squad_test, cache_dir)
        sch_tr = [_tag_record(c, "CONOSCENZA") for c in convert_squad_italian(s_tr, "train")]
        sch_te = [_tag_record(c, "CONOSCENZA") for c in convert_squad_italian(s_te, "test")]
        ext_tr_ch.extend(sch_tr)
        ext_te_ch.extend(sch_te)
        ext_stats["squad_it"] = dict(tr_ch=len(sch_tr), te_ch=len(sch_te))

        rd_cache = cache_dir / "ReDiX__QA-ita-200k__default__train__3200.jsonl"
        rd_all = fetch_hf_rows("ReDiX/QA-ita-200k", "default", "train", 3200 if rd_cache.exists() else (redix_train + redix_test), cache_dir)
        cut_rd = min(redix_train, int(len(rd_all) * 0.92))
        rd_tr = [_tag_record(dict(c, domain="redix_wiki_qa_it"), "CONOSCENZA") for c in convert_squad_italian(rd_all[:cut_rd], "train")]
        rd_te = [_tag_record(dict(c, domain="redix_wiki_qa_it"), "CONOSCENZA") for c in convert_squad_italian(rd_all[cut_rd:], "test")]
        ext_tr_ch.extend(rd_tr)
        ext_te_ch.extend(rd_te)
        ext_stats["redix_wiki_qa_it"] = dict(tr_ch=len(rd_tr), te_ch=len(rd_te))

        # 3h. [CONOSCENZA] Wikipedia Italia (`wikimedia/wikipedia` `20231101.it`)
        if wiki_rows > 0:
            print("[v10-corpus] Loading wikimedia/wikipedia 20231101.it ([CONOSCENZA]) ...", flush=True)
            wk_rows = fetch_hf_rows("wikimedia/wikipedia", "20231101.it", "train", wiki_rows, cache_dir)
            cut_wk = int(len(wk_rows) * 0.94)
            wk_tr = convert_wikipedia_italian(wk_rows[:cut_wk], "train", rng, domain="wiki_it", mode="CONOSCENZA")
            wk_te = convert_wikipedia_italian(wk_rows[cut_wk:], "test", rng, domain="wiki_it", mode="CONOSCENZA")
            ext_tr_ch.extend(wk_tr)
            ext_te_ch.extend(wk_te)
            ext_stats["wikipedia_it"] = dict(tr_ch=len(wk_tr), te_ch=len(wk_te), n_articles=len(wk_rows))

        # 3i. [MATE] GSM8K Italian (cached!)
        print("[v10-corpus] Loading s-conia/gsm8k_italian ([MATE]) ...", flush=True)
        g_cache = cache_dir / "s-conia__gsm8k_italian__auto__train__7500.jsonl"
        g_tr = fetch_hf_rows("s-conia/gsm8k_italian", None, "train", 7500 if g_cache.exists() else gsm8k_train, cache_dir)
        g_te = fetch_hf_rows("s-conia/gsm8k_italian", None, "test", gsm8k_test, cache_dir)
        gch_tr = _enrich_gsm8k_with_verified_tools([_tag_record(c, "MATE") for c in convert_gsm8k_italian(g_tr, "train")])
        gch_te = _enrich_gsm8k_with_verified_tools([_tag_record(c, "MATE") for c in convert_gsm8k_italian(g_te, "test")])
        ext_tr_ch.extend(gch_tr)
        ext_te_ch.extend(gch_te)
        ext_stats["gsm8k_it"] = dict(tr_ch=len(gch_tr), te_ch=len(gch_te))

    # 4. Local Books:
    #    - `data_raw_it/*.{pdf,txt,md}` -> [NARRATIVA] (isolated at 5% batch weight!)
    #    - `data_raw_it/conoscenza/*.{pdf,txt,md}` -> [CONOSCENZA] (modern science/logic/divulgazione!)
    conoscenza_dir = raw_dir / "conoscenza"
    conoscenza_dir.mkdir(parents=True, exist_ok=True)
    book_catalog: list[dict[str, Any]] = []
    if book_span_len > 0:
        loc_tr, loc_te, nar_catalog = ingest_full_books_6sent_tagged(
            raw_dir, span_len=book_span_len, stride=3,
            mode="NARRATIVA", domain="custom_text_it", style="prosa_classica",
        )
        ext_tr_ch.extend(loc_tr)
        ext_te_ch.extend(loc_te)
        book_catalog.extend(nar_catalog)
        if loc_tr or loc_te:
            ext_stats["local_books_narrativa_full"] = dict(tr_ch=len(loc_tr), te_ch=len(loc_te), n_books=len(nar_catalog))

        con_tr, con_te, con_catalog = ingest_full_books_6sent_tagged(
            conoscenza_dir, span_len=book_span_len, stride=3,
            mode="CONOSCENZA", domain="local_conoscenza_it", style="divulgazione_moderna",
        )
        ext_tr_ch.extend(con_tr)
        ext_te_ch.extend(con_te)
        book_catalog.extend(con_catalog)
        if con_tr or con_te:
            ext_stats["local_books_conoscenza_full"] = dict(tr_ch=len(con_tr), te_ch=len(con_te), n_books=len(con_catalog))

    # Add real non-math chat/knowledge queries as hard negative formal pairs (`formal = 'non'`)!
    for ch in ext_tr_ch:
        if (
            ch["mode"] in ("CHAT", "CONOSCENZA", "RAGIONAMENTO")
            and ch.get("domain") != "local_conoscenza_it"
            and (ch.get("domain") != "wiki_it" or ch.get("is_qa", False))
            and ch["steps"]
        ):
            fp_tr_neg.append(dict(prose=ch["steps"][0], formal="non", mode=ch["mode"], domain=ch["domain"]))
    for ch in ext_te_ch:
        if (
            ch["mode"] in ("CHAT", "CONOSCENZA", "RAGIONAMENTO")
            and ch.get("domain") != "local_conoscenza_it"
            and (ch.get("domain") != "wiki_it" or ch.get("is_qa", False))
            and ch["steps"]
        ):
            fp_te_neg.append(dict(prose=ch["steps"][0], formal="non", mode=ch["mode"], domain=ch["domain"]))

    # 5. Strict Zero-Leakage Filtering across ALL external + v10 rows!
    ext_tr_cl = [c for c in ext_tr_cl if not _contains_forbidden(c["views"], forbidden)]
    ext_tr_ch = [ch for ch in ext_tr_ch if not _contains_forbidden(ch["steps"], forbidden)]
    v10_tr_cl = [c for c in v10_tr_cl if not _contains_forbidden(c["views"], forbidden)]
    v10_tr_ch = [ch for ch in v10_tr_ch if not _contains_forbidden(ch["steps"], forbidden)]
    fp_tr_pos = [p for p in fp_tr_pos if not _contains_forbidden([p["prose"], p["formal"]], forbidden)]
    fp_tr_neg = [p for p in fp_tr_neg if not _contains_forbidden([p["prose"]], forbidden)]

    all_te_cl = te_cl + v10_te_cl + ext_te_cl
    all_te_ch = te_ch + v10_te_ch + ext_te_ch
    _EXEMPT_SURFACE_PREFIXES = (
        "risposta:",
        "domanda: le due frasi",
        "analisi: l'evento",
        "obs:",
        "tool:",
        "non riesco a capire",
    )
    te_surface: set[str] = set()
    for c in all_te_cl:
        for v in c["views"]:
            te_surface.add(v.strip().lower())
    for ch in all_te_ch:
        for s in ch["steps"]:
            low = s.strip().lower()
            if not low.startswith(_EXEMPT_SURFACE_PREFIXES):
                te_surface.add(low)

    ext_tr_cl = [c for c in ext_tr_cl if not any(v.strip().lower() in te_surface for v in c["views"])]
    ext_tr_ch = [
        ch for ch in ext_tr_ch
        if not any(
            (not s.strip().lower().startswith(_EXEMPT_SURFACE_PREFIXES))
            and (s.strip().lower() in te_surface)
            for s in ch["steps"]
        )
    ]

    all_tr_cl = tr_cl + v10_tr_cl + ext_tr_cl
    all_tr_ch = tr_ch + v10_tr_ch + ext_tr_ch
    rng.shuffle(all_tr_cl)
    rng.shuffle(all_tr_ch)

    # 5b. Annotate structured Semantic Roles (`agent / action / target / polarity`) on EVERY chain & cluster!
    #     Used during training for 4-slot semantic role grounding (zero inline tags needed in user chat!)
    for ch in all_tr_ch:
        annotate_chain_roles(ch)
    for ch in all_te_ch:
        annotate_chain_roles(ch)
    for cl in all_tr_cl:
        cl["view_roles"] = [extract_italian_semantic_roles(v, mode=cl.get("mode", "RAGIONAMENTO")) for v in cl["views"]]
    for cl in all_te_cl:
        cl["view_roles"] = [extract_italian_semantic_roles(v, mode=cl.get("mode", "RAGIONAMENTO")) for v in cl["views"]]

    # Balance formal pairs across ALL 27 commands (cap over-represented commands at 3,500 so all 27 shine!)
    te_fp_surface = {p["prose"].strip().lower() for p in fp_te_pos + fp_te_neg}
    fp_tr_pos = [p for p in fp_tr_pos if p["prose"].strip().lower() not in te_fp_surface]
    fp_tr_neg = [p for p in fp_tr_neg if p["prose"].strip().lower() not in te_fp_surface]
    by_cmd: dict[str, list[dict[str, str]]] = {}
    for p in fp_tr_pos:
        cmd_k = p["formal"].split()[0]
        by_cmd.setdefault(cmd_k, []).append(p)
    balanced_pos: list[dict[str, str]] = []
    for cmd_k, items in by_cmd.items():
        if len(items) > 3500:
            balanced_pos.extend(rng.sample(items, 3500))
        else:
            balanced_pos.extend(items)
    fp_tr_pos = balanced_pos
    target_neg = min(len(fp_tr_neg), max(1, int(len(fp_tr_pos) * 0.55)))
    if len(fp_tr_neg) > target_neg:
        fp_tr_neg = rng.sample(fp_tr_neg, target_neg)
    fp_tr_all = fp_tr_pos + fp_tr_neg
    rng.shuffle(fp_tr_all)

    target_te_neg = min(len(fp_te_neg), max(1, len(fp_te_pos)))
    if len(fp_te_neg) > target_te_neg:
        fp_te_neg = rng.sample(fp_te_neg, target_te_neg)
    fp_te_all = fp_te_pos + fp_te_neg
    rng.shuffle(fp_te_all)

    # 6. Final Zero-Leakage Audit!
    audit = audit_zero_leakage(tr_cl, te_cl, tr_ch, te_ch)
    if not audit["passed"]:
        raise RuntimeError(f"v10 synthetic zero-leakage audit FAILED: {audit}")

    full_tr_blob = " \n ".join(
        [v.lower() for c in all_tr_cl for v in c["views"]]
        + [s.lower() for ch in all_tr_ch for s in ch["steps"]]
    )
    leaked_full = [tok for tok in forbidden if tok in full_tr_blob]
    if leaked_full:
        raise RuntimeError(f"Forbidden test entities leaked into v10 train corpus: {leaked_full}")

    save_jsonl(out_dir / "equivalence_train.jsonl", all_tr_cl)
    save_jsonl(out_dir / "equivalence_test.jsonl", all_te_cl)
    save_jsonl(out_dir / "chains_train.jsonl", all_tr_ch)
    save_jsonl(out_dir / "chains_test.jsonl", all_te_ch)
    save_jsonl(out_dir / "chains_test_synth.jsonl", te_ch)
    save_jsonl(out_dir / "equivalence_test_synth.jsonl", te_cl)
    save_jsonl(out_dir / "formal_pairs_train.jsonl", fp_tr_all)
    save_jsonl(out_dir / "formal_pairs_test.jsonl", fp_te_all)

    human_path = out_dir / "human_ood.jsonl"
    if not human_path.exists():
        tagged_hum = [_tag_record(dict(h)) for h in STARTER_HUMAN_OOD]
        save_jsonl(human_path, tagged_hum)

    # 7. Train or Reuse 8,192-token Hybrid Italian BPE Tokenizer (digits 0..9 strictly atomic!)
    if reuse_tokenizer is not None and reuse_tokenizer.exists():
        tok = HybridItalianTokenizer.load(reuse_tokenizer)
        if reuse_tokenizer.resolve() != (out_dir / "tokenizer.json").resolve():
            tok.save(out_dir / "tokenizer.json")
        print(f"[v10-corpus] Reused existing HybridItalianTokenizer vocab={tok.vocab_size} from {reuse_tokenizer}!", flush=True)
    else:
        all_train_strings = (
            [v for c in all_tr_cl for v in c["views"]]
            + [s for ch in all_tr_ch for s in ch["steps"]]
        )
        t_bpe = time.perf_counter()
        tok = HybridItalianTokenizer.fit(all_train_strings, target_vocab=vocab_size, min_freq=3)
        tok.save(out_dir / "tokenizer.json")
        print(f"[v10-corpus] Trained HybridItalianTokenizer vocab={tok.vocab_size} on {len(all_train_strings):,} train texts in {time.perf_counter()-t_bpe:.1f}s!", flush=True)

    mode_counts_tr = dict(Counter(c["mode"] for c in all_tr_ch))
    mode_counts_te = dict(Counter(c["mode"] for c in all_te_ch))
    domain_counts_tr = dict(Counter(c["domain"] for c in all_tr_ch))

    summary = dict(
        version="v10",
        out_dir=str(out_dir),
        vocab_size=tok.vocab_size,
        n_train_clusters=len(all_tr_cl),
        n_test_clusters=len(all_te_cl),
        n_train_chains=len(all_tr_ch),
        n_test_chains=len(all_te_ch),
        n_formal_pairs_train=len(fp_tr_all),
        n_formal_pairs_test=len(fp_te_all),
        oracle_verified_math_samples=oracle_checked,
        semantic_roles_annotated=True,
        recommended_mode_sampling_weights=RECOMMENDED_MODE_SAMPLING_WEIGHTS,
        train_chains_by_mode=mode_counts_tr,
        test_chains_by_mode=mode_counts_te,
        train_chains_by_domain=domain_counts_tr,
        external_datasets=ext_stats,
        local_book_catalog=book_catalog,
        synthetic_audit=audit,
        full_leaked_test_entities=leaked_full,
        human_ood_path=str(human_path),
    )
    (out_dir / "corpus_meta.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build tagged NeuroSleep v10 Italian conceptual corpus")
    ap.add_argument("--out", type=Path, default=Path("data_v10"))
    ap.add_argument("--raw-dir", type=Path, default=Path("data_raw_it"))
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--book-span-len", type=int, default=6)
    ap.add_argument("--reuse-tokenizer", type=Path, default=None)
    ap.add_argument("--offline-only", action="store_true")
    ap.add_argument("--seed", type=int, default=10001)
    args = ap.parse_args()

    rep = build_v10_corpus(
        out_dir=args.out,
        raw_dir=args.raw_dir,
        vocab_size=args.vocab_size,
        book_span_len=args.book_span_len,
        reuse_tokenizer=args.reuse_tokenizer,
        offline_only=args.offline_only,
        seed=args.seed,
    )
    print(json.dumps(rep, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
