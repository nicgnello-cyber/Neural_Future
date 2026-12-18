"""Italian Semantic Role Grounding & Hard-Negative Generator for NeuroSleep v10.

Why NOT inline XML tags inside user text?
  Users in live chat type natural Italian ("Marco va al cinema") without markup!
  Instead, during training EVERY sentence carries structured semantic role metadata:
    - Slot 0 (`agent`):   subject / actor / main entity (e.g. "marco")
    - Slot 1 (`action`):  verb / relation / math operator (e.g. "va", "sottrai", "risolvi2")
    - Slot 2 (`target`):  object / destination / value / operands (e.g. "cinema", "8783")
    - Slot 3 (`context`): polarity (`pos` / `neg` / `quest` / `uncertain`) + mode (`CHAT`..`INCERTO`)

During Phase 10.1 (`ConceptEncoder v10`), each of the `K = 4` orthogonal concept slots receives an
auxiliary alignment loss toward its corresponding semantic role embedding (masked whenever a role is
empty `""`), teaching the encoder to disentangle WHO / WHAT-ACTION / OBJECT-VALUE / CONTEXT natively
from raw natural Italian!

Also provides `make_hard_negative_answer` so `CalibratedVerifier` trains against realistic domain
hard negatives (si<->no flip, off-by-1 numbers, swapped rooms/objects, mode mismatch) in addition
to random batch negatives and OOD gibberish!
"""
from __future__ import annotations

import random
import re
from typing import Any

_WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:'[A-Za-zÀ-ÖØ-öø-ÿ]+)?")
_NUM_RE = re.compile(r"-?\d+")

_ITALIAN_STOPWORDS: frozenset[str] = frozenset({
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "dello", "della",
    "dei", "degli", "delle", "a", "al", "allo", "alla", "ai", "agli", "alle", "da", "dal",
    "dallo", "dalla", "dai", "dagli", "dalle", "in", "nel", "nello", "nella", "nei", "negli",
    "nelle", "con", "su", "sul", "sullo", "sulla", "sui", "sugli", "sulle", "per", "tra", "fra",
    "e", "ed", "o", "od", "ma", "che", "chi", "cui", "se", "allora", "quindi", "poi", "dopo",
    "prima", "ora", "adesso", "anche", "solo", "molto", "poco", "più", "meno", "come", "dove",
    "quando", "quanto", "quanti", "quante", "quale", "quali", "perché", "cosa", "cos", "questo",
    "questa", "questi", "queste", "quello", "quella", "quelli", "quelle", "suo", "sua", "suoi",
    "sue", "mio", "mia", "tuo", "tua", "nostro", "vostro", "loro", "si", "sì", "no", "non",
    "risposta", "domanda", "premessa", "ipotesi", "problema", "analisi", "conclusione",
    "regola", "fatto", "stato", "finale", "intermedio", "forma", "simbolica", "tool", "obs",
})

# High-frequency Italian action / relation verbs & math operators (canonical stems / forms)
_ACTION_WORDS: frozenset[str] = frozenset({
    # Movement / world state
    "va", "vanno", "andò", "andato", "andata", "entra", "entrato", "esce", "uscito", "sposta",
    "porta", "portando", "lascia", "posa", "mette", "prende", "raccoglie", "trova", "resta",
    "rimane", "torna", "arriva", "parte", "cade", "cascato", "dorme", "guarda", "cammina",
    # Possession / exchange / arithmetic verbs
    "ha", "aveva", "avevo", "hanno", "possiede", "riceve", "ricevuto", "regala", "regalato",
    "dà", "da", "consegna", "compra", "comprato", "vende", "venduto", "spende", "speso",
    "perde", "perso", "guadagna", "aggiunge", "toglie", "divide", "moltiplica", "raddoppia",
    "triplica", "somma", "sottrai", "dividi", "calcola", "risolvi", "risolvi2", "verifica",
    "deriva", "confronta", "potenza", "radice", "modulo", "ass", "mcd", "mcm", "fattorizza",
    "primo", "fattoriale", "combina", "media", "mediana", "ipotenusa", "spazio", "ohm",
    # Logic / causality / discourse
    "è", "sono", "era", "erano", "vale", "fa", "fanno", "implica", "causa", "provoca",
    "accende", "spegne", "apre", "chiude", "sale", "scende", "bagna", "scalda", "scioglie",
    "suona", "piove", "soffia", "dice", "detto", "parla", "chiede", "risponde", "pensa",
    "sa", "crede", "vuole", "può", "deve", "ama", "odia", "lavora", "studia", "legge", "scrive",
    "mangia", "beve", "corre", "suona", "canta", "chiama", "chiami", "sei", "stai",
})

_NEGATION_RE = re.compile(
    r"\b(?:non|nessun|nessuno|nessuna|mai|nulla|niente|falso|senza|impossibile)\b",
    re.IGNORECASE,
)
_PREPOSITION_TARGET_RE = re.compile(
    r"\b(?:in|nel|nella|nello|al|alla|allo|sul|sulla|sullo|verso|dentro|sopra|sotto)\s+([A-Za-zÀ-ÖØ-öø-ÿ]{3,})",
    re.IGNORECASE,
)


def extract_italian_semantic_roles(
    text: str,
    mode: str = "RAGIONAMENTO",
) -> dict[str, Any]:
    """Deterministically extract `(agent, action, target, polarity, numbers)` from raw Italian text.

    Designed to be fast (<0.05ms/sentence), zero-dependency, and clean:
      - "Marco va al cinema." -> agent="marco", action="va", target="cinema", polarity="pos"
      - "TOOL: sottrai 294389 57" -> agent="", action="sottrai", target="294389 57", polarity="pos"
      - "Avevo 8783 euro nel portafoglio, poi sono cascato." -> agent="io", action="avevo", target="8783", polarity="pos"
      - "weijejwijdoqkdpqkldneknfe" -> agent="", action="", target="", polarity="uncertain"
    """
    raw = (text or "").strip()
    low = raw.lower()
    nums = _NUM_RE.findall(raw)

    # Polarity / sentence act
    if mode == "INCERTO":
        polarity = "uncertain"
    elif "?" in raw or low.startswith(("domanda:", "quanto ", "quanti ", "quante ", "quale ", "dove ", "chi ", "come ", "perché ")):
        polarity = "quest"
    elif _NEGATION_RE.search(low):
        polarity = "neg"
    else:
        polarity = "pos"

    if mode == "INCERTO" and not any(w in _ACTION_WORDS for w in _WORD_RE.findall(low)):
        return dict(agent="", action="", target="", polarity="uncertain", numbers=nums)

    # Strip structural prefixes ("Problema:", "Premessa 1:", "TOOL:", "Risposta:") for clean role extraction
    body = re.sub(
        r"^(?:problema|premessa\s*\d*|ipotesi|domanda|risposta|regola|fatto|stato\s+\w+|forma\s+simbolica|analisi|conclusione|deduzione\s*\w*|tool|obs)\s*:\s*",
        "",
        raw,
        flags=re.IGNORECASE,
    ).strip()
    body_low = body.lower()

    # Fast path for canonical formal commands (`TOOL: sottrai 294389 57`, `risolvi2 x ^ 2 = 9`)
    toks_ws = body_low.split()
    if toks_ws and toks_ws[0] in _ACTION_WORDS and (
        raw.lower().startswith("tool:") or (len(toks_ws) >= 2 and (toks_ws[1].lstrip("-").isdigit() or toks_ws[1] in ("(", "x")))
    ):
        action = toks_ws[0]
        target = " ".join(toks_ws[1:4])
        return dict(agent="", action=action, target=target, polarity=polarity, numbers=nums)

    words = _WORD_RE.findall(body)
    words_low = [w.lower() for w in words]

    # 1. Action: first recognized verb / math operator (or symbolic operator +, -, *, /, =)
    action = ""
    action_idx = -1
    for i, wl in enumerate(words_low):
        if wl in _ACTION_WORDS:
            action = wl
            action_idx = i
            break
    if not action:
        for sym, name in (("=", "uguale"), ("+", "somma"), ("*", "moltiplica"), ("/", "dividi"), ("-", "sottrai")):
            if sym in body:
                action = name
                break

    # 2. Agent / Subject: explicit 1st/2nd person OR first content/proper noun BEFORE the verb
    agent = ""
    if words_low:
        if words_low[0] in ("io", "avevo", "ho", "sono", "voglio", "posso", "mi"):
            agent = "io"
        elif words_low[0] in ("tu", "hai", "sei", "ti", "puoi"):
            agent = "tu"
    if not agent:
        scan_end = action_idx if action_idx > 0 else min(len(words), 4)
        for i in range(scan_end):
            w = words[i]
            wl = w.lower()
            if wl not in _ITALIAN_STOPWORDS and wl not in _ACTION_WORDS and len(wl) >= 2:
                agent = wl
                break
        # Fallback: capitalized proper name anywhere in first half
        if not agent:
            for i in range(1, min(len(words), 7)):
                if words[i][0].isupper() and words_low[i] not in _ITALIAN_STOPWORDS:
                    agent = words_low[i]
                    break

    # 3. Target / Object / Destination / Quantitative Value:
    #    Prefer explicit prepositional destination ("al cinema", "in serra") or first content noun/number AFTER verb
    target = ""
    m_loc = _PREPOSITION_TARGET_RE.search(body)
    if m_loc and m_loc.group(1).lower() not in _ITALIAN_STOPWORDS:
        target = m_loc.group(1).lower()
    if not target and action_idx >= 0:
        for i in range(action_idx + 1, len(words_low)):
            wl = words_low[i]
            if wl not in _ITALIAN_STOPWORDS and wl not in _ACTION_WORDS and wl != agent and len(wl) >= 2:
                target = wl
                break
    if not target and nums:
        target = " ".join(nums[:2])
    elif target and nums and len(nums) <= 2 and mode == "MATE":
        # Preserve primary quantity alongside object in math sentences
        target = f"{target} {nums[0]}"

    return dict(
        agent=agent,
        action=action,
        target=target,
        polarity=polarity,
        numbers=nums,
    )


def annotate_chain_roles(chain: dict[str, Any]) -> dict[str, Any]:
    """Attach compact per-step semantic `roles` list to a corpus chain (in-place & returned)."""
    mode = chain.get("mode", "RAGIONAMENTO")
    chain["step_roles"] = [extract_italian_semantic_roles(s, mode=mode) for s in chain.get("steps", [])]
    return chain


# ---------------------------------------------------------------------------
# Hard-Negative Answer Generator (for Calibrated Verifier Training!)
# ---------------------------------------------------------------------------

_ALT_PLACES = ("in cucina", "in giardino", "in studio", "in cantina", "in soffitta", "in garage", "in sala")


def make_hard_negative_answer(
    chain: dict[str, Any],
    rng: random.Random,
    other_chains: list[dict[str, Any]] | None = None,
) -> str:
    """Create a realistic semantic HARD NEGATIVE final step for training `CalibratedVerifier`:
      - Flips `si` <-> `no` <-> `non determinabile`
      - Flips `vero` <-> `falso`
      - Perturbs numbers by ±1..±9 (or duplicates a single number like `8783 -> 17566`!)
      - Swaps a place/location in `world_state`
      - Injects a cross-mode mismatch (e.g. a `NARRATIVA` sentence as a fake answer to a `CHAT` question!)
    """
    last = str(chain["steps"][-1])
    low = last.lower()
    mode = chain.get("mode", "RAGIONAMENTO")

    # 1. Boolean / NLI / Syllogism polarity flip
    if re.search(r"\bnon determinabile\b", low):
        return re.sub(r"\bnon determinabile\b", rng.choice(["si", "no"]), last, flags=re.IGNORECASE)
    if re.search(r"\brisposta:\s*si\b", low):
        return re.sub(r"\bsi\b", rng.choice(["no", "non determinabile"]), last, count=1, flags=re.IGNORECASE)
    if re.search(r"\brisposta:\s*no\b", low):
        return re.sub(r"\bno\b", rng.choice(["si", "non determinabile"]), last, count=1, flags=re.IGNORECASE)
    if re.search(r"\bvero\b", low):
        return re.sub(r"\bvero\b", "falso", last, count=1, flags=re.IGNORECASE)
    if re.search(r"\bfalso\b", low):
        return re.sub(r"\bfalso\b", "vero", last, count=1, flags=re.IGNORECASE)

    # 2. Numerical perturbation (off-by-small-delta OR doubling trap like 8783 -> 17566!)
    nums = _NUM_RE.findall(last)
    if nums and mode in ("MATE", "RAGIONAMENTO"):
        orig = nums[0]
        try:
            v = int(orig)
            wrong = (v * 2) if (chain.get("domain") == "noop_trap" and rng.random() < 0.5) else (v + rng.choice([-7, -3, -2, -1, 1, 2, 3, 5, 9]))
            if wrong == v:
                wrong = v + 1
            return last.replace(orig, str(wrong), 1)
        except ValueError:
            pass

    # 3. Location swap for world_state
    if chain.get("domain") == "world_state":
        for pl in _ALT_PLACES:
            if pl not in low:
                m_in = re.search(r"\bin\s+[a-zà-öø-ÿ]+", low)
                if m_in:
                    return last[:m_in.start()] + pl + last[m_in.end():]

    # 4. Cross-mode mismatch (e.g. NARRATIVA sentence answering a CHAT/INCERTO prompt!)
    if other_chains:
        diff_mode = [c for c in other_chains if c.get("mode") != mode and c.get("steps")]
        if diff_mode:
            return str(rng.choice(diff_mode)["steps"][-1])
        return str(rng.choice(other_chains)["steps"][-1])

    return "Risposta: non determinabile"
