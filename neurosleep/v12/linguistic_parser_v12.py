"""NeuroSleep v12 — Paired Text <-> <PARSE> Linguistic Analyzer, Global Wiki Template Capper & Italian Style Filter.

Offline CPU data-preparation utilities (ZERO external NLP libraries at inference!):
  1. `ItalianLinguisticAnalyzerV12`: annotates real Italian sentences with ALL 3 Italian school analyses:
       - Analisi grammaticale (POS / morfologia)
       - Analisi logica (Soggetto, Predicato, Complemento oggetto/termine/indiretti)
       - Analisi del periodo (Principale, Coordinate, Subordinate causali/finali/relative/temporali/ipotetiche/concessive)
     Uses `spaCy` (`it_core_news_lg`/`sm`) when installed on the CPU corpus Pod, with a clean deterministic
     Italian morphological/syntactic analyzer fallback so offline tests work anywhere.
  2. `WikiTemplateCapperV12`: globally caps EVERY repetitive Wikipedia IT opening pattern (comuni, opere liriche
     di Verdi, film del..., manga scritto e disegnato da..., calciatori, asteroidi, frazioni, album) so NO
     Wikipedia template attractor can ever hijack the Brain!
  3. `passes_italian_style_quality_v12`: rejects machine-translated calques (`"il metodo è la seguente"`),
     tautologies (`"un manga di genere manga"`), and web boilerplate.
"""
from __future__ import annotations

import re
from typing import Any


# ---------------------------------------------------------------------------
# 1. Global Wikipedia IT Template Capper & Italian Style Quality Filter
# ---------------------------------------------------------------------------

_WIKI_TEMPLATE_PATTERNS: tuple[tuple[str, re.Pattern[str], int], ...] = (
    ("comune_stub", re.compile(r"\bè un comune (?:italiano|francese|spagnolo|tedesco)\b", re.I), 120),
    ("frazione_stub", re.compile(r"\bè una frazione (?:italiana|di|del)\b", re.I), 40),
    ("opera_lirica", re.compile(r"\bè un['’]opera (?:teatrale|lirica|in \w+ atti)\b", re.I), 150),
    ("film_stub", re.compile(r"\bè un film (?:del|muto|drammatico|comico|statunitense|italiano)\b", re.I), 250),
    ("manga_anime", re.compile(r"\bè un (?:manga|anime) (?:scritto|giapponese|di genere)\b", re.I), 150),
    ("calciatore", re.compile(r"\bè un (?:calciatore|ex calciatore|allenatore di calcio)\b", re.I), 150),
    ("asteroide", re.compile(r"\bè un asteroide (?:della fascia principale|troiano|near-earth)\b", re.I), 40),
    ("album_singolo", re.compile(r"\bè (?:il|un) (?:primo|secondo|terzo|\w+ )?(?:album|singolo) (?:in studio|discografico|del)\b", re.I), 150),
    ("specie_stub", re.compile(r"\bè una specie di (?:pianta|ragno|coleottero|insetto|uccello|mollusco|pesce)\b", re.I), 150),
)

_MT_CALQUE_RE = re.compile(
    r"(?:"
    r"\bil\s+(?:\w+\s+){1,5}è\s+la\s+seguente\b|"
    r"\bun\s+(\w+)\s+di\s+genere\s+\1\b|"
    r"\baccetta tutti i cookie\b|"
    r"\bprivacy policy\b|"
    r"\bclicca qui per\b"
    r")",
    re.I,
)


class WikiTemplateCapperV12:
    """Enforces strict per-template caps across Wikipedia IT so encyclopedic knowledge stays balanced."""

    def __init__(self, cap_scale: float = 1.0):
        self.cap_scale = max(0.05, float(cap_scale))
        self.counts: dict[str, int] = {name: 0 for name, _, _ in _WIKI_TEMPLATE_PATTERNS}
        self.rejected: dict[str, int] = {name: 0 for name, _, _ in _WIKI_TEMPLATE_PATTERNS}

    def allow(self, text: str) -> bool:
        head = text[:280]
        for name, rx, base_cap in _WIKI_TEMPLATE_PATTERNS:
            if rx.search(head):
                limit = max(1, int(base_cap * self.cap_scale))
                if self.counts[name] >= limit:
                    self.rejected[name] += 1
                    return False
                self.counts[name] += 1
                return True
        return True

    def summary(self) -> dict[str, Any]:
        return {"kept_by_template": dict(self.counts), "rejected_by_template": dict(self.rejected)}


def passes_italian_style_quality_v12(text: str, min_chars: int = 80) -> bool:
    """Rejects machine-translation calques, repetitive tautologies, boilerplate, and low-alpha noise."""
    s = text.strip()
    if len(s) < min_chars:
        return False
    if _MT_CALQUE_RE.search(s):
        return False
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", s.lower())
    if len(words) < 12:
        return False
    # Reject high 3-gram repetition (tautological prose like "una funzione è una funzione...")
    if len(words) >= 18:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq_ratio = len(set(trigrams)) / max(1, len(trigrams))
        if uniq_ratio < 0.72:
            return False
    return True


# ---------------------------------------------------------------------------
# 2. Paired Text <-> <PARSE> Linguistic Analyzer (3 Italian Analyses!)
# ---------------------------------------------------------------------------

_ARTICLES = {"il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "un'", "l'"}
_PREPS = {"di", "a", "da", "in", "con", "su", "per", "tra", "fra", "del", "dello", "della", "dei", "degli", "delle", "al", "allo", "alla", "ai", "agli", "alle", "dal", "dalla", "nel", "nello", "nella", "nei", "nelle", "sul", "sulla"}
_SUB_MARKERS: tuple[tuple[str, str], ...] = (
    ("perché", "subordinata causale"),
    ("poiché", "subordinata causale"),
    ("siccome", "subordinata causale"),
    ("affinché", "subordinata finale"),
    ("sebbene", "subordinata concessiva"),
    ("benché", "subordinata concessiva"),
    ("nonostante", "subordinata concessiva"),
    ("quando", "subordinata temporale"),
    ("mentre", "subordinata temporale"),
    ("se", "subordinata ipotetica"),
    ("qualora", "subordinata ipotetica"),
    ("che", "subordinata relativa/oggettiva"),
    ("cui", "subordinata relativa"),
)
_COORD_MARKERS: tuple[tuple[str, str], ...] = (
    ("ma", "coordinata avversativa"),
    ("però", "coordinata avversativa"),
    ("tuttavia", "coordinata avversativa"),
    ("quindi", "coordinata conclusiva"),
    ("dunque", "coordinata conclusiva"),
    ("oppure", "coordinata disgiuntiva"),
    ("e", "coordinata copulativa"),
)
_COMMON_VERBS = {
    "è", "sono", "era", "erano", "fu", "furono", "sarà", "ha", "hanno", "aveva", "ebbero",
    "divide", "unifica", "spiega", "avvenne", "scrisse", "fondò", "reagisce", "forma", "produce",
    "studia", "dimostra", "permette", "causa", "porta", "vive", "trova", "sostiene", "afferma",
    "morde", "legge", "mangia", "corre", "vince", "prende", "riceve", "calcola", "risolve",
}


class ItalianLinguisticAnalyzerV12:
    """Produces paired Grammatical, Logical & Period analyses for Italian sentences.

    Automatically uses `spaCy` Italian UD model when available (CPU corpus Pod), with a fast
    zero-dependency deterministic Italian linguistic fallback for local testing.
    """

    def __init__(self, prefer_spacy: bool = True):
        self._nlp = None
        if prefer_spacy:
            try:
                import spacy

                for model_name in ("it_core_news_lg", "it_core_news_md", "it_core_news_sm"):
                    try:
                        self._nlp = spacy.load(model_name)
                        break
                    except Exception:
                        continue
            except Exception:
                self._nlp = None

    @property
    def backend(self) -> str:
        return "spacy" if self._nlp is not None else "rule_it"

    def analyze_sentence(self, sentence: str) -> dict[str, str]:
        s = sentence.strip()
        if self._nlp is not None:
            return self._analyze_spacy(s)
        return self._analyze_rule_it(s)

    def _analyze_spacy(self, sentence: str) -> dict[str, str]:
        doc = self._nlp(sentence)
        pos_map = {
            "NOUN": "nome", "PROPN": "nome proprio", "VERB": "verbo", "AUX": "verbo ausiliare",
            "ADJ": "aggettivo", "DET": "articolo/determinante", "ADP": "preposizione",
            "ADV": "avverbio", "PRON": "pronome", "CCONJ": "congiunzione coordinante",
            "SCONJ": "congiunzione subordinante", "NUM": "numerale",
        }
        gram = ", ".join(f"{t.text} ({pos_map.get(t.pos_, t.pos_.lower())})" for t in doc if not t.is_punct)[:260]
        subj = [t.text for t in doc if t.dep_ in ("nsubj", "nsubj:pass")]
        pred = [t.text for t in doc if t.dep_ == "ROOT"]
        obj = [t.text for t in doc if t.dep_ == "obj"]
        iobj = [t.text for t in doc if t.dep_ in ("iobj", "obl")]
        logica_parts = []
        if subj:
            logica_parts.append(f"Soggetto: {', '.join(subj)}")
        if pred:
            logica_parts.append(f"Predicato: {', '.join(pred)}")
        if obj:
            logica_parts.append(f"Complemento oggetto: {', '.join(obj)}")
        if iobj:
            logica_parts.append(f"Complementi indiretti: {', '.join(iobj[:4])}")
        logica = "; ".join(logica_parts) or "Proposizione semplice"

        clauses = ["Proposizione principale"]
        for t in doc:
            if t.dep_ == "advcl":
                clauses.append(f"subordinata circostanziale ({t.text})")
            elif t.dep_ == "acl:relcl":
                clauses.append(f"subordinata relativa ({t.text})")
            elif t.dep_ in ("ccomp", "xcomp"):
                clauses.append(f"subordinata oggettiva/completiva ({t.text})")
            elif t.dep_ == "conj" and t.pos_ in ("VERB", "AUX"):
                clauses.append(f"proposizione coordinata ({t.text})")
        periodo = " + ".join(clauses)
        return {"grammaticale": gram, "logica": logica, "periodo": periodo}

    def _analyze_rule_it(self, sentence: str) -> dict[str, str]:
        toks = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+|[0-9]+", sentence)
        gram_items: list[str] = []
        verb_idx = -1
        for idx, w in enumerate(toks):
            lw = w.lower()
            if lw in _ARTICLES:
                tag = "articolo"
            elif lw in _PREPS:
                tag = "preposizione"
            elif any(lw == m for m, _ in _SUB_MARKERS):
                tag = "congiunzione subordinante"
            elif any(lw == m for m, _ in _COORD_MARKERS):
                tag = "congiunzione coordinante"
            elif lw in _COMMON_VERBS or lw.endswith(("are", "ere", "ire", "ava", "eva", "iva", "arono", "erono", "isce", "ono", "ano")):
                tag = "verbo"
                if verb_idx < 0:
                    verb_idx = idx
            elif w[0].isupper() and idx > 0:
                tag = "nome proprio"
            elif w.isdigit():
                tag = "numerale"
            elif lw.endswith("mente"):
                tag = "avverbio"
            else:
                tag = "nome/aggettivo"
            gram_items.append(f"{w} ({tag})")

        subj_span = " ".join(toks[:verb_idx]) if verb_idx > 0 else (toks[0] if toks else "")
        pred_word = toks[verb_idx] if verb_idx >= 0 else ""
        rest = toks[verb_idx + 1 :] if verb_idx >= 0 else toks[1:]
        direct_obj: list[str] = []
        ind_comp: list[str] = []
        in_prep = False
        for w in rest:
            if w.lower() in _PREPS:
                in_prep = True
            if in_prep:
                ind_comp.append(w)
            else:
                direct_obj.append(w)

        log_parts = []
        if subj_span:
            log_parts.append(f"Soggetto: {subj_span}")
        if pred_word:
            kind = "Predicato nominale" if pred_word.lower() in ("è", "sono", "era", "erano", "fu") else "Predicato verbale"
            log_parts.append(f"{kind}: {pred_word}")
        if direct_obj:
            log_parts.append(f"Complemento oggetto/predicativo: {' '.join(direct_obj[:5])}")
        if ind_comp:
            log_parts.append(f"Complementi indiretti: {' '.join(ind_comp[:6])}")

        low_words = [w.lower() for w in toks]
        per_parts = ["Proposizione principale"]
        for m, label in _SUB_MARKERS:
            if m in low_words:
                per_parts.append(f"{label} (introdotta da '{m}')")
        for m, label in _COORD_MARKERS:
            if m in low_words and m != "e":
                per_parts.append(f"{label} (introdotta da '{m}')")

        return {
            "grammaticale": ", ".join(gram_items[:14]),
            "logica": "; ".join(log_parts) or "Proposizione semplice",
            "periodo": " + ".join(per_parts),
        }

    def build_paired_parse_document(self, text: str, domain_tag: str = "", max_sentences: int = 2) -> str:
        """Create a paired `[Text + domain tag] <REL> <PARSE> ... </PARSE>` doc on up to `max_sentences` diverse sentences!

        Smartly selects up to 2 contrasting sentences: prefers one sentence containing a subordinate clause
        (rich Analisi del periodo) and one distinct entity-rich sentence (rich Analisi logica)!
        """
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if 25 <= len(s.strip()) <= 260]
        if not sents:
            chosen = [text.strip()]
        else:
            chosen = []
            # 1) Prefer a sentence with a subordinate clause for rich Period Analysis
            sub_words = {m for m, _ in _SUB_MARKERS}
            for s in sents:
                if any(w in sub_words for w in re.findall(r"[a-zàèéìòù]+", s.lower())):
                    chosen.append(s)
                    break
            # 2) Add another distinct sentence (preferring first/entity-rich sentence)
            for s in sents:
                if len(chosen) >= max_sentences:
                    break
                if s not in chosen:
                    chosen.append(s)

        blocks: list[str] = []
        for s in chosen[:max_sentences]:
            an = self.analyze_sentence(s)
            blocks.append(
                f"Frase: {s} | "
                f"Analisi grammaticale: {an['grammaticale']} | "
                f"Analisi logica: {an['logica']} | "
                f"Analisi del periodo: {an['periodo']}"
            )
        prefix = f"[{domain_tag}] " if domain_tag else ""
        return f"{prefix}{text.strip()} <REL> <PARSE> {' || '.join(blocks)} </PARSE>"
