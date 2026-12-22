"""NeuroSleep v12 — Unified Algebraic, Proof-State, Physics, Chemistry & Counting Formal Vocabulary.

Replaces v11's 82 fragmented sub-command strings with a clean, general, compositional formal vocabulary:
  - Unified verbs (`risolvi`, `disequazione`, `radice`, `calcola`, `semplifica`, `deriva`, `integra`,
    `limite`, `matrice`, `vettore`, `complesso`, `modulare`, `probabilita`, `dimostra`, `fisica`,
    `chimica`, `conta`)!
  - Full algebraic & transcendental symbols (`rad2`, `rad3`, `radn`, `ln`, `log`, `exp`, `sin`, `cos`,
    `tan`, `abs`, `pi`, `e`, `i`, `inf`, `<=`, `>=`, `!=`, `->`, `|-`, `forall`, `exists`, `star` for
    Alien-Axiom proof tests!).
  - Explicit Proof-State operators (`UNFOLD`, `REWRITE`, `INTRO`, `WITNESS`, `APPLY`, `SPLIT`, `INDUCT`,
    `CONTRAPOSITIVE`, `CONTRADICT`, `COUNTEREXAMPLE`, `DIM_CHECK`, `CHECK_SUB`, `QED`, `IMPROVABLE`)!
  - Single-digit atomic numbers (`0..9`) & chemical/physical unit tokens (`mol`, `g`, `L`, `M`, `pH`, `J`, `N`, `m`, `s`, `kg`, `V`, `A`, `K`).
"""
from __future__ import annotations

import re

PAD = 0
BOS = 1
END = 2
PIPE = 3   # separates step-by-step CoT / proof trace from final answer
SEMI = 4   # separates reasoning steps
UNK = 5

_CORE_TOKENS: tuple[str, ...] = (
    "<PAD>", "<BOS>", "<END>", "|", ";", "<UNK>",
    # Atomic digits & decimal
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ".",
    # Operators & comparisons
    "+", "-", "*", "/", "^", "=", "<", ">", "<=", ">=", "!=", "->", "|-",
    "(", ")", "[", "]", "{", "}", ",", ":", "!", "?", "o", "e", "non",
    # Variables & Greek/Alien symbols (for alpha-renaming & Alien-Axiom tests!)
    "x", "y", "z", "t", "n", "k", "m", "a", "b", "c", "p", "q", "r", "f", "g", "h",
    "u", "v", "w", "i", "e_const", "pi", "inf",
    "alpha", "beta", "gamma", "phi", "psi", "star", "circ",
    # Unified top-level verbs (ONLY clean general verbs — Brain NEVER guesses degree 1 vs 2 vs 3!)
    "risolvi", "disequazione", "radice", "calcola", "semplifica", "espandi", "scomponi",
    "deriva", "deriva2", "integra", "integrale", "limite",
    "matrice", "vettore", "complesso", "modulare", "probabilita", "verifica",
    "dimostra", "fisica", "chimica", "conta", "spaziale",
    # Spatial reasoning & 2D/3D geometric world-state tokens
    "nord", "sud", "est", "ovest", "nord_est", "nord_ovest", "sud_est", "sud_ovest",
    "sopra", "sotto", "sinistra", "destra", "avanti", "indietro", "dentro", "fuori",
    "griglia", "ruota", "rifletti", "orario", "antiorario", "scatola", "entra", "non_entra",
    "distanza", "non_determinabile", "asse_x", "asse_y", "dir", "pos",
    # Sub-descriptors & math functions
    "rad2", "rad3", "radn", "ln", "log", "exp", "sin", "cos", "tan", "abs", "mod",
    "det", "inv", "traccia", "scalare", "vettoriale", "norma",
    "mcd", "mcm", "potmod", "invmod", "base", "bin", "dec", "hex",
    "somma", "sottrai", "moltiplica", "dividi", "potenza", "fattoriale", "combina", "permuta",
    # Proof-State World Model operators & outcomes
    "ASSIOMI", "IPOTESI", "GOAL", "UNFOLD", "REWRITE", "EXPAND", "COLLECT", "ISOLATE",
    "FACTOR", "DELTA", "NTH_ROOT", "SIGN_STUDY", "CE", "CHECK_SUB", "DIM_CHECK",
    "INTRO", "INSTANTIATE", "WITNESS", "APPLY", "SPLIT", "INDUCT", "CONTRAPOSITIVE",
    "CONTRADICT", "COUNTEREXAMPLE", "QED", "IMPROVABLE",
    "forall", "exists", "in", "subset", "divides", "pari", "dispari", "primo",
    # Algebraic outcomes
    "identita", "impossibile", "impossibile_R", "vero", "falso", "nessuna", "tutti_R",
    # Physics & Chemistry domains & units
    "energia", "forza", "velocita", "spazio", "lavoro", "potenza_fis", "ohm", "gas",
    "gravitazione", "coulomb", "moto", "dim",
    "moli", "massa", "molarita", "diluizione", "ph", "poh", "bilancia", "stechiometria",
    "mol", "g", "L", "M_conc", "J", "N_unit", "m_unit", "s_unit", "kg", "V_unit", "A_unit", "K_unit",
    # Common chemical symbols
    "H", "C", "N", "O", "Na", "Cl", "S", "K", "Ca", "Fe", "Mg", "Al", "H2O", "CO2", "NaCl", "HCl", "NaOH", "H2", "O2", "CH4",
    # Counting targets & literal symbols
    "simboli", "caratteri", "parole", "occorrenze", "di", "in_str", "len",
    "SYM_PLUS", "SYM_DOT", "SYM_STAR", "SYM_DASH", "SYM_Q", "SYM_EX", "SYM_HASH", "SYM_AT",
    # Common Italian step words in CoT
    "inverti", "segno", "verso", "con", "per", "da", "su", "non_valido", "ok",
    # Single lowercase letters for character/word counting fallback
    "d_ch", "j_ch", "l_ch", "o_ch", "s_ch",
)

# Deduplicate preserving order
_UNIQUE_TOKENS: list[str] = []
_SEEN: set[str] = set()
for _t in _CORE_TOKENS:
    if _t not in _SEEN:
        _SEEN.add(_t)
        _UNIQUE_TOKENS.append(_t)

VOCAB_V12: tuple[str, ...] = tuple(_UNIQUE_TOKENS)
TOK2ID_V12: dict[str, int] = {t: i for i, t in enumerate(VOCAB_V12)}
ID2TOK_V12: dict[int, str] = {i: t for i, t in enumerate(VOCAB_V12)}
VOCAB_SIZE_V12: int = len(VOCAB_V12)

_MULTI_OPS = ("<=", ">=", "!=", "->", "|-")
_TOKEN_RE = re.compile(
    r"<=|>=|!=|->|\|-|[A-Za-z_][A-Za-z0-9_]*|[0-9]|[+\-*/^=<>\(\)\[\]\{\},:;!\|\.\?]"
)


def encode_math_v12(text: str, add_bos: bool = True, add_end: bool = False) -> list[int]:
    """Encode a formal v12 algebraic/proof/physics/chemistry expression with atomic digits & operators."""
    # Normalize Italian decimal comma ONLY when between digits (`3,2` -> `3.2`)
    s = re.sub(r"(?<=\d),(?=\d)", ".", text.strip())
    s = s.replace("**", "^").replace("√", "rad2").replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    s = s.replace("⊢", "|-").replace("∀", "forall").replace("∃", "exists").replace("★", "star")
    ids: list[int] = [BOS] if add_bos else []
    for m in _TOKEN_RE.finditer(s):
        tok = m.group(0)
        if tok in TOK2ID_V12:
            ids.append(TOK2ID_V12[tok])
        elif tok.lower() in TOK2ID_V12:
            ids.append(TOK2ID_V12[tok.lower()])
        else:
            # Split unknown alphanumeric into digits/known chars if possible
            for ch in tok:
                ids.append(TOK2ID_V12.get(ch, TOK2ID_V12.get(ch.lower(), UNK)))
    if add_end:
        ids.append(END)
    return ids


def encode_math_example_v12(prompt: str, cot: str, answer: str) -> tuple[list[int], int]:
    """Build `[BOS] prompt [SEMI_OR_EQ] cot | answer [END]` and return `(seq_ids, prefix_len)`."""
    p_ids = encode_math_v12(prompt, add_bos=True, add_end=False)
    # Mark prompt end cleanly with `:` if not already ending in `:` or `=`
    if not p_ids or p_ids[-1] not in (TOK2ID_V12[":"], TOK2ID_V12["="]):
        p_ids.append(TOK2ID_V12[":"])
    pfx_len = len(p_ids)
    c_ids = encode_math_v12(cot, add_bos=False, add_end=False) if cot.strip() else []
    a_ids = encode_math_v12(answer, add_bos=False, add_end=True)
    return p_ids + c_ids + [PIPE] + a_ids, pfx_len


def decode_math_v12(ids: list[int], show_work: bool = False) -> str:
    """Decode v12 formal token IDs into clean string (either full CoT or post-'|' final answer)."""
    toks: list[str] = []
    for i in ids:
        i = int(i)
        if i in (PAD, BOS):
            continue
        if i == END:
            break
        toks.append(ID2TOK_V12.get(i, "<UNK>"))
    if not show_work and "|" in toks:
        idx = len(toks) - 1 - toks[::-1].index("|")
        toks = toks[idx + 1 :]
    # Stitch contiguous digits and decimal points cleanly (`1`, `2`, `.`, `5` -> `12.5`)
    out: list[str] = []
    for t in toks:
        is_num_part = (len(t) == 1 and t.isdigit()) or t == "."
        if out and is_num_part and (out[-1][-1].isdigit() or out[-1].endswith(".")):
            out[-1] = out[-1] + t
        elif out and t == "-" and out[-1] in ("(", ",", ";", "|", "=", "<", ">", "<=", ">=", "->"):
            out.append(t)
        elif out and out[-1] == "-" and is_num_part and (len(out) == 1 or out[-2] in ("(", ",", ";", "|", ":", "=", "<", ">", "<=", ">=", "->", "COUNTEREXAMPLE", "o", "e")):
            out[-1] = "-" + t
        else:
            out.append(t)
    return " ".join(out).strip()
