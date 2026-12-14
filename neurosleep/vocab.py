"""Unified token vocabulary and text encoder/decoder for NeuroSleep.

Every question is encoded in raw user order ending with '=' (EQ).
Python never aligns columns, injects place indices, or pre-computes intermediate values.
"""
from __future__ import annotations

import re

# Digits 0..9 occupy token IDs 0..9
SPECIAL_TOKENS = (
    "●",      # 10: OBJ (physical unit / object)
    ",",      # 11: SEP (argument separator)
    "=",      # 12: EQ  (end of question / start of answer)
    "<END>",  # 13: END
    "<PAD>",  # 14: PAD
    "|",      # 15: PIPE (separates plain-text reasoning scratchpad from final answer)
    ";",      # 16: SEMI (step separator in scratchpad)
    "+",      # 17: PLUS
    "-",      # 18: MINUS
    "r",      # 19: CARRY (riporto)
    "<",      # 20: LT
    "~",      # 21: SAME (equal verdict, distinct from '=' delimiter)
    ">",      # 22: GT
    "si",     # 23: YES
    "no",     # 24: NO
)

COMMAND_TOKENS = (
    "conta",       # 25: COUNT
    "mostra",      # 26: SHOW
    "successivo",  # 27: NEXT
    "precedente",  # 28: PREV
    "confronta",   # 29: CMP
    "corrisponde", # 30: MATCH
    "cifra",       # 31: DIGIT
    "valore",      # 32: VALUE
    "componi",     # 33: COMPOSE
    "aggiungi",    # 34: ADD_PLACE
    "somma",       # 35: SUM
    "sottrai",     # 36: SUB
    "base8",       # 37: BASE8 (conceptual transfer to non-decimal base)
)

ROLE_TOKENS = (
    "unita",           # 38
    "decine",          # 39
    "centinaia",       # 40
    "migliaia",        # 41
    "decine_migliaia", # 42
)

# Appended after ROLE_TOKENS so all existing token IDs 0..42 remain 100% backward-compatible with saved checkpoints!
EXTRA_COMMAND_TOKENS = (
    "moltiplica",      # 43: MUL (Step 5 multiplication)
    "dividi",          # 44: DIV (Step 6 Euclidean division)
    "(",               # 45: LPAREN (Step 7 logic & expressions)
    ")",               # 46: RPAREN
    "vero",            # 47: TRUE
    "falso",           # 48: FALSE
    "non",             # 49: NOT
    "e",               # 50: AND
    "o",               # 51: OR
    "implica",         # 52: IMPLIES
    "logica",          # 53: LOGIC
    "appartiene",      # 54: MEMBER
    "cardinalita",     # 55: CARD
    "unione",          # 56: UNION
    "intersezione",    # 57: INTERSECT
    "differenza",      # 58: SETDIFF
    "sottoinsieme",    # 59: SUBSET
    "vuoto",           # 60: EMPTY
    "{",               # 61: LBRACE
    "}",               # 62: RBRACE
    "*",               # 63: STAR (Step 8 symbolic algebra)
    "x",               # 64: VAR_X
    "valuta",          # 65: EVAL_CMD
    "risolvi",         # 66: SOLVE_CMD
    "deduci",          # 67: DEDUCE_CMD
    "?",               # 68: QMARK
    "a",               # 69: SYM_A (Step 8 multi-hop deduction atoms)
    "b",               # 70: SYM_B
    "c",               # 71: SYM_C
    "d",               # 72: SYM_D
    "f",               # 73: SYM_F
    "g",               # 74: SYM_G
    "h",               # 75: SYM_H
    "k",               # 76: SYM_K
    "m",               # 77: SYM_M
    "n",               # 78: SYM_N
    "p",               # 79: SYM_P
    "q",               # 80: SYM_Q
    "ordina",          # 81: SORT_CMD (Step 9 list/set sorting)
    "mcd",             # 82: GCD_CMD  (Step 9 recursive Euclidean GCD)
    ".",               # 83: DOT      (Step 11 decimals)
    "/",               # 84: SLASH    (Step 11 fractions & integer division)
    "^",               # 85: POW_OP   (Step 11 exponentiation)
    "decimale",        # 86: DEC_CMD  (Step 11 decimal arithmetic)
    "frazione",        # 87: FRAC_CMD (Step 11 fraction reduction/ops)
    "potenza",         # 88: POW_CMD  (Step 11 integer powers)
    "radice",          # 89: SQRT_CMD (Step 11 integer floor square root)
    "modulo",          # 90: MOD_CMD  (Step 11 modular remainder)
    "y",               # 91: VAR_Y    (Step 12 2-variable linear systems)
    "calcola",         # 92: CALC_CMD (Step 12 nested arithmetic expressions O(N))
    "disequazione",    # 93: INEQ_CMD (Step 12 linear inequalities)
    "sistema",         # 94: SYS_CMD  (Step 12 2x2 linear systems)
    "soddisfa",        # 95: SAT_CMD  (Step 13 Mini-SAT / DPLL with backtracking)
    "tautologia",      # 96: TAUT_CMD (Step 13 tautology / counterexample)
    "insodd",          # 97: UNSAT    (Step 13 unsatisfiable verdict)
    "contraddizione",  # 98: CONTRA   (Step 13 contradiction verdict/marker)
    "ogni",            # 99: FORALL   (Step 14 FOL universal quantifier)
    "esiste",          # 100: EXISTS  (Step 14 FOL existential quantifier)
    "pari",            # 101: EVEN    (Step 14 FOL predicate)
    "dispari",         # 102: ODD     (Step 14 FOL predicate)
    "multiplo",        # 103: MULT    (Step 14 FOL divisibility predicate)
    "filtra",          # 104: FILTER_CMD (Step 14 set comprehension)
    "quantifica",      # 105: QUANT_CMD  (Step 14 quantifier evaluation)
    "sillogismo",      # 106: SYLL_CMD   (Step 14 categorical syllogisms)
    "espandi",         # 107: EXPAND_CMD   (Step 15 symbolic distribution)
    "semplifica",      # 108: SIMPLIFY_CMD (Step 15 collect like terms)
    "minimo",          # 109: MIN_CMD      (Step 15 set min)
    "massimo",         # 110: MAX_CMD      (Step 15 set max)
    "mediana",         # 111: MEDIAN_CMD   (Step 15 set median via ordina)
    "media",           # 112: MEAN_CMD     (Step 15 set mean via somma+card+dividi)
    "mcm",             # 113: LCM_CMD      (Step 15 least common multiple via mcd)
    "primo",           # 114: PRIME_CMD    (Step 15 primality test via dividi)
    "fattorizza",      # 115: FACTOR_CMD   (Step 15 prime factorization via dividi)
    "sequenza",        # 116: SEQ_CMD      (Step 15 inductive pattern discovery)
)

ID_TO_TOKEN: tuple[str, ...] = (
    tuple(str(i) for i in range(10)) + SPECIAL_TOKENS + COMMAND_TOKENS + ROLE_TOKENS + EXTRA_COMMAND_TOKENS
)
TOKEN_TO_ID: dict[str, int] = {tok: idx for idx, tok in enumerate(ID_TO_TOKEN)}
VOCAB_SIZE: int = len(ID_TO_TOKEN)

OBJ = TOKEN_TO_ID["●"]
SEP = TOKEN_TO_ID[","]
EQ = TOKEN_TO_ID["="]
END = TOKEN_TO_ID["<END>"]
PAD = TOKEN_TO_ID["<PAD>"]
PIPE = TOKEN_TO_ID["|"]
SEMI = TOKEN_TO_ID[";"]
PLUS = TOKEN_TO_ID["+"]
MINUS = TOKEN_TO_ID["-"]
CARRY = TOKEN_TO_ID["r"]
LT = TOKEN_TO_ID["<"]
SAME = TOKEN_TO_ID["~"]
GT = TOKEN_TO_ID[">"]
YES = TOKEN_TO_ID["si"]
NO = TOKEN_TO_ID["no"]

COUNT = TOKEN_TO_ID["conta"]
SHOW = TOKEN_TO_ID["mostra"]
NEXT = TOKEN_TO_ID["successivo"]
PREV = TOKEN_TO_ID["precedente"]
CMP = TOKEN_TO_ID["confronta"]
MATCH = TOKEN_TO_ID["corrisponde"]
DIGIT = TOKEN_TO_ID["cifra"]
VALUE = TOKEN_TO_ID["valore"]
COMPOSE = TOKEN_TO_ID["componi"]
ADD_PLACE = TOKEN_TO_ID["aggiungi"]
SUM = TOKEN_TO_ID["somma"]
SUB = TOKEN_TO_ID["sottrai"]
BASE8 = TOKEN_TO_ID["base8"]
MUL = TOKEN_TO_ID["moltiplica"]
DIV = TOKEN_TO_ID["dividi"]
LPAREN = TOKEN_TO_ID["("]
RPAREN = TOKEN_TO_ID[")"]
TRUE = TOKEN_TO_ID["vero"]
FALSE = TOKEN_TO_ID["falso"]
NOT = TOKEN_TO_ID["non"]
AND = TOKEN_TO_ID["e"]
OR = TOKEN_TO_ID["o"]
IMPLIES = TOKEN_TO_ID["implica"]
LOGIC = TOKEN_TO_ID["logica"]
MEMBER = TOKEN_TO_ID["appartiene"]
CARD = TOKEN_TO_ID["cardinalita"]
UNION = TOKEN_TO_ID["unione"]
INTERSECT = TOKEN_TO_ID["intersezione"]
SETDIFF = TOKEN_TO_ID["differenza"]
SUBSET = TOKEN_TO_ID["sottoinsieme"]
EMPTY = TOKEN_TO_ID["vuoto"]
LBRACE = TOKEN_TO_ID["{"]
RBRACE = TOKEN_TO_ID["}"]
STAR = TOKEN_TO_ID["*"]
VAR_X = TOKEN_TO_ID["x"]
EVAL_CMD = TOKEN_TO_ID["valuta"]
SOLVE_CMD = TOKEN_TO_ID["risolvi"]
DEDUCE_CMD = TOKEN_TO_ID["deduci"]
QMARK = TOKEN_TO_ID["?"]
DEDUCE_SYMBOLS = ("a", "b", "c", "d", "f", "g", "h", "k", "m", "n", "p", "q")
DEDUCE_SYM_IDS = tuple(TOKEN_TO_ID[s] for s in DEDUCE_SYMBOLS)
SORT_CMD = TOKEN_TO_ID["ordina"]
GCD_CMD = TOKEN_TO_ID["mcd"]
DOT = TOKEN_TO_ID["."]
SLASH = TOKEN_TO_ID["/"]
POW_OP = TOKEN_TO_ID["^"]
DEC_CMD = TOKEN_TO_ID["decimale"]
FRAC_CMD = TOKEN_TO_ID["frazione"]
POW_CMD = TOKEN_TO_ID["potenza"]
SQRT_CMD = TOKEN_TO_ID["radice"]
MOD_CMD = TOKEN_TO_ID["modulo"]
VAR_Y = TOKEN_TO_ID["y"]
CALC_CMD = TOKEN_TO_ID["calcola"]
INEQ_CMD = TOKEN_TO_ID["disequazione"]
SYS_CMD = TOKEN_TO_ID["sistema"]
SAT_CMD = TOKEN_TO_ID["soddisfa"]
TAUT_CMD = TOKEN_TO_ID["tautologia"]
UNSAT = TOKEN_TO_ID["insodd"]
CONTRA = TOKEN_TO_ID["contraddizione"]
FORALL = TOKEN_TO_ID["ogni"]
EXISTS = TOKEN_TO_ID["esiste"]
EVEN = TOKEN_TO_ID["pari"]
ODD = TOKEN_TO_ID["dispari"]
MULT = TOKEN_TO_ID["multiplo"]
FILTER_CMD = TOKEN_TO_ID["filtra"]
QUANT_CMD = TOKEN_TO_ID["quantifica"]
SYLL_CMD = TOKEN_TO_ID["sillogismo"]
EXPAND_CMD = TOKEN_TO_ID["espandi"]
SIMPLIFY_CMD = TOKEN_TO_ID["semplifica"]
MIN_CMD = TOKEN_TO_ID["minimo"]
MAX_CMD = TOKEN_TO_ID["massimo"]
MEDIAN_CMD = TOKEN_TO_ID["mediana"]
MEAN_CMD = TOKEN_TO_ID["media"]
LCM_CMD = TOKEN_TO_ID["mcm"]
PRIME_CMD = TOKEN_TO_ID["primo"]
FACTOR_CMD = TOKEN_TO_ID["fattorizza"]
SEQ_CMD = TOKEN_TO_ID["sequenza"]
SAT_VAR_NAMES = ("p", "q", "a", "b")
SAT_VAR_IDS = tuple(TOKEN_TO_ID[s] for s in SAT_VAR_NAMES)

ROLES = ROLE_TOKENS
ROLE_IDS = tuple(TOKEN_TO_ID[r] for r in ROLES)


def digits_of(n: int, base: int = 10) -> list[int]:
    """Encode non-negative integer n as MSB-first digit token IDs in the given base (2..10)."""
    if n < 0:
        raise ValueError(f"Expected non-negative integer, got {n}")
    if not (2 <= base <= 10):
        raise ValueError(f"Unsupported base {base}")
    if n == 0:
        return [0]
    out: list[int] = []
    while n > 0:
        n, rem = divmod(n, base)
        out.append(rem)
    out.reverse()
    return out


def signed_digits_of(n: int, base: int = 10) -> list[int]:
    """Encode any integer n (negative, zero, or positive) using MINUS prefix for negatives."""
    if n < 0:
        return [MINUS] + digits_of(-n, base)
    return digits_of(n, base)


def parse_digits(tokens: list[int], base: int = 10) -> int | None:
    """Decode MSB-first non-negative digit tokens in `base`, or return None if invalid."""
    if not tokens or any(t < 0 or t >= base for t in tokens):
        return None
    val = 0
    for t in tokens:
        val = val * base + t
    return val


def encode_set(elems: list[int] | tuple[int, ...], base: int = 10) -> list[int]:
    """Encode a finite set of non-negative integers as `{ e1 , e2 , ... }` or `vuoto` if empty."""
    if not elems:
        return [EMPTY]
    out: list[int] = [LBRACE]
    for i, x in enumerate(elems):
        if i > 0:
            out.append(SEP)
        out.extend(digits_of(x, base))
    out.append(RBRACE)
    return out


def parse_set(tokens: list[int], base: int = 10) -> list[int] | None:
    """Decode `{ e1 , e2 , ... }` or `vuoto` into a list of ints, or None if malformed."""
    if not tokens:
        return None
    if tokens == [EMPTY]:
        return []
    if len(tokens) < 3 or tokens[0] != LBRACE or tokens[-1] != RBRACE:
        return None
    inner = tokens[1:-1]
    out: list[int] = []
    cur: list[int] = []
    for t in inner:
        if t == SEP:
            v = parse_digits(cur, base)
            if v is None:
                return None
            out.append(v)
            cur = []
        else:
            cur.append(t)
    v = parse_digits(cur, base)
    if v is None:
        return None
    out.append(v)
    return out


def parse_signed_digits(tokens: list[int], base: int = 10) -> int | None:
    """Decode MSB-first signed integer tokens (optional leading MINUS), or return None if invalid."""
    if not tokens:
        return None
    if tokens[0] == MINUS:
        mag = parse_digits(tokens[1:], base)
        return -mag if (mag is not None and mag > 0) else None
    return parse_digits(tokens, base)


def extract_final(answer: list[int]) -> list[int] | None:
    """Return tokens of the final answer (after the last '|' if present, before END), or None if unterminated."""
    if not answer or answer[-1] != END:
        return None
    body = answer[:-1]
    if PIPE in body:
        last_pipe = len(body) - 1 - body[::-1].index(PIPE)
        body = body[last_pipe + 1:]
    return body


def decode_tokens(tokens: list[int], show_work: bool = True) -> str:
    """Render token sequence to human-readable text, exposing invalid tokens transparently."""
    finished = bool(tokens and tokens[-1] == END)
    body = tokens[:-1] if finished else list(tokens)
    if not show_work and PIPE in body:
        last_pipe = len(body) - 1 - body[::-1].index(PIPE)
        body = body[last_pipe + 1:]
    parts: list[str] = []
    prev_digit = False
    for t in body:
        if 0 <= t < 10:
            if parts and not prev_digit and parts[-1] not in ("", " ", "-", "."):
                parts.append(" ")
            parts.append(str(t))
            prev_digit = True
        else:
            name = ID_TO_TOKEN[t] if 0 <= t < VOCAB_SIZE else f"<{t}>"
            if name == ".":
                parts.append(".")
            elif name == "●":
                if parts and prev_digit:
                    parts.append(" ")
                parts.append("●")
            else:
                if parts:
                    parts.append(" ")
                parts.append(name)
            prev_digit = False
    text = "".join(parts).strip()
    return text if finished else (text + " [senza fine]").strip()


def encode_prompt(text: str) -> list[int]:
    """Parse a user prompt in natural console syntax into raw token IDs ending with EQ.

    Supported examples:
      conta ooooo                     | conta 17 ooo
      mostra 13                       | mostra 37 41
      successivo 399                  | successivo ooooo
      precedente 400
      confronta oo ooo                | confronta 12 21 | confronta oooo 7
      corrisponde 7 oooooo
      cifra decine 407                | valore decine 470
      componi 14 unita 2 decine
      aggiungi decine 395
      somma 27 15                     | somma ooo 4 | somma ooo oooo
      base8 somma 57 24               | base8 successivo 77
    """
    cleaned = text.strip().lower().replace("à", "a")
    if not cleaned:
        raise ValueError("Inserisci una domanda.")
    if len(cleaned) > 200:
        raise ValueError("Domanda troppo lunga (max 200 caratteri).")
    parts = cleaned.split()

    prefix: list[int] = []
    if parts[0] == "base8":
        prefix.append(BASE8)
        parts = parts[1:]
        if not parts:
            raise ValueError("Dopo base8 specifica un comando (es. base8 somma 57 24).")

    cmd = parts[0]
    args = parts[1:]

    def encode_term(raw: str, allow_objects: bool = True, allow_negative: bool = False) -> tuple[list[int], str]:
        if raw.isascii() and raw.isdecimal():
            return [ord(c) - 48 for c in raw], "num"
        if allow_negative and raw.startswith("-") and len(raw) > 1 and raw[1:].isascii() and raw[1:].isdecimal():
            return [MINUS] + [ord(c) - 48 for c in raw[1:]], "num"
        if allow_objects and (raw == '""' or all(c in "o●" for c in raw)):
            s = raw.replace('"', "")
            return [OBJ] * len(s), "obj"
        raise ValueError(f"Argomento non valido: {raw!r}")

    if cmd == "conta":
        if len(args) == 1:
            toks, kind = encode_term(args[0])
            if kind != "obj":
                raise ValueError("Esempio: conta ooooo oppure conta 17 ooo")
            return prefix + [COUNT] + toks + [EQ]
        if len(args) == 2:
            t1, k1 = encode_term(args[0], allow_objects=False)
            t2, k2 = encode_term(args[1])
            if k1 != "num" or k2 != "obj":
                raise ValueError("Esempio: conta 17 ooo")
            return prefix + [COUNT] + t1 + [SEP] + t2 + [EQ]
        raise ValueError("Esempio: conta ooooo oppure conta 17 ooo")

    if cmd == "conta_da":
        if len(args) != 2:
            raise ValueError("Esempio: conta_da 17 ooo")
        t1, _ = encode_term(args[0], allow_objects=False)
        t2, k2 = encode_term(args[1])
        if k2 != "obj":
            raise ValueError("Esempio: conta_da 17 ooo")
        return prefix + [COUNT] + t1 + [SEP] + t2 + [EQ]

    if cmd in ("mostra", "mostra_da"):
        if cmd == "mostra" and len(args) == 1:
            t1, _ = encode_term(args[0], allow_objects=False)
            return prefix + [SHOW] + t1 + [EQ]
        if len(args) == 2:
            t1, _ = encode_term(args[0], allow_objects=False)
            t2, _ = encode_term(args[1], allow_objects=False)
            return prefix + [SHOW] + t1 + [SEP] + t2 + [EQ]
        raise ValueError("Esempio: mostra 7 oppure mostra 37 41")

    if cmd == "successivo":
        if len(args) != 1:
            raise ValueError("Esempio: successivo 399 oppure successivo ooooo")
        t1, _ = encode_term(args[0])
        return prefix + [NEXT] + t1 + [EQ]

    if cmd == "precedente":
        if len(args) != 1:
            raise ValueError("Esempio: precedente 400")
        t1, _ = encode_term(args[0], allow_objects=False)
        return prefix + [PREV] + t1 + [EQ]

    if cmd == "confronta":
        if len(args) != 2:
            raise ValueError("Esempio: confronta 12 21 oppure confronta -12 -7 oppure confronta oooo 7")
        t1, _ = encode_term(args[0], allow_negative=True)
        t2, _ = encode_term(args[1], allow_negative=True)
        return prefix + [CMP] + t1 + [SEP] + t2 + [EQ]

    if cmd == "corrisponde":
        if len(args) != 2:
            raise ValueError("Esempio: corrisponde 7 oooooo")
        t1, k1 = encode_term(args[0])
        t2, k2 = encode_term(args[1])
        if {k1, k2} != {"num", "obj"}:
            raise ValueError("corrisponde confronta un numero e una fila di cerchi (es. corrisponde 7 oooooo).")
        if k1 == "obj":
            t1, t2 = t2, t1
        return prefix + [MATCH] + t1 + [SEP] + t2 + [EQ]

    if cmd in ("cifra", "valore", "aggiungi"):
        if len(args) != 2 or args[0] not in ROLES:
            raise ValueError(f"Esempio: {cmd} decine 407")
        t2, _ = encode_term(args[1], allow_objects=False)
        return prefix + [TOKEN_TO_ID[cmd], TOKEN_TO_ID[args[0]]] + t2 + [EQ]

    if cmd == "componi":
        if len(args) < 2 or len(args) % 2 != 0:
            raise ValueError("Esempio: componi 14 unita 2 decine")
        out = prefix + [COMPOSE]
        for d_raw, role in zip(args[0::2], args[1::2]):
            if not (d_raw.isascii() and d_raw.isdecimal()) or role not in ROLES:
                raise ValueError("Esempio: componi 14 unita 2 decine")
            out.extend(ord(c) - 48 for c in d_raw)
            out.append(TOKEN_TO_ID[role])
        return out + [EQ]

    if cmd in ("somma", "sottrai", "moltiplica", "dividi"):
        if len(args) != 2:
            raise ValueError(f"Esempio: {cmd} 27 15")
        t1, _ = encode_term(args[0], allow_objects=True)
        t2, _ = encode_term(args[1], allow_objects=True)
        return prefix + [TOKEN_TO_ID[cmd]] + t1 + [SEP] + t2 + [EQ]

    if cmd == "logica":
        raw_expr = " ".join(args)
        for ch in ("(", ")", "+", "-", "*", "<", ">", "=", "~"):
            raw_expr = raw_expr.replace(ch, f" {ch} ")
        toks = raw_expr.split()
        if not toks:
            raise ValueError("Esempio: logica ( vero e ( non falso ) ) o falso  |  logica ( 3 * 4 > 10 ) e ( 15 - 7 = 8 )")
        allowed_logic = {"(", ")", "vero", "falso", "non", "e", "o", "implica", "+", "-", "*", "<", ">", "~", "="}
        out_l: list[int] = []
        for tk in toks:
            if tk == "=":
                out_l.append(SAME)
            elif tk in allowed_logic:
                out_l.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_l.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token logico/SMT non valido: {tk!r}")
        return prefix + [LOGIC] + out_l + [EQ]

    def parse_set_expr(raw: str) -> list[int]:
        s = raw.strip()
        if s == "vuoto" or s == "{}":
            return [EMPTY]
        if s.startswith("{") and s.endswith("}"):
            inner = s[1:-1].replace(",", " ").split()
            if not inner:
                return [EMPTY]
            if any(not (x.isascii() and x.isdecimal()) for x in inner):
                raise ValueError(f"Insieme non valido: {raw!r}")
            return encode_set([int(x) for x in inner])
        raise ValueError(f"Usa la sintassi {{ 2 , 5 , 9 }} oppure vuoto (ricevuto: {raw!r})")

    def split_set_args(raw: str) -> list[str]:
        s = raw.strip()
        out_parts: list[str] = []
        i = 0
        while i < len(s):
            if s[i].isspace() or s[i] == ";":
                i += 1
            elif s[i] == "{":
                j = s.find("}", i)
                if j == -1:
                    raise ValueError("Parentesi graffa non chiusa.")
                out_parts.append(s[i:j + 1])
                i = j + 1
            else:
                j = i
                while j < len(s) and not s[j].isspace() and s[j] not in "{};":
                    j += 1
                out_parts.append(s[i:j])
                i = j
        return out_parts

    if cmd == "cardinalita":
        sp = split_set_args(" ".join(args))
        if len(sp) != 1:
            raise ValueError("Esempio: cardinalita { 2 , 5 , 9 }")
        return prefix + [CARD] + parse_set_expr(sp[0]) + [EQ]

    if cmd == "appartiene":
        sp = split_set_args(" ".join(args))
        if len(sp) != 2:
            raise ValueError("Esempio: appartiene 5 ; { 2 , 5 , 9 }")
        t1, _ = encode_term(sp[0], allow_objects=False)
        return prefix + [MEMBER] + t1 + [SEMI] + parse_set_expr(sp[1]) + [EQ]

    if cmd in ("unione", "intersezione", "differenza", "sottoinsieme"):
        sp = split_set_args(" ".join(args))
        if len(sp) != 2:
            raise ValueError(f"Esempio: {cmd} {{ 2 , 5 }} ; {{ 5 , 9 }}")
        return prefix + [TOKEN_TO_ID[cmd]] + parse_set_expr(sp[0]) + [SEMI] + parse_set_expr(sp[1]) + [EQ]

    def _expand_implicit_mul(s: str) -> str:
        # Pure surface tokenization: `2x` -> `2 * x`, `3y` -> `3 * y`, `2(` -> `2 * (`, `)(` -> `) * (` (never reorders or solves!)
        s = re.sub(r"(\d)\s*([xy])\b", r"\1 * \2", s)
        s = re.sub(r"(\d)\s*\(", r"\1 * (", s)
        s = re.sub(r"\)\s*\(", r") * (", s)
        return s

    if cmd == "valuta":
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("+", "-", "*", ";", "=", "~"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        if ";" not in toks_s:
            raise ValueError("Esempio: valuta 3 * x + 5 ; x = 14")
        si = toks_s.index(";")
        expr_s, assign_s = toks_s[:si], toks_s[si + 1:]
        if len(assign_s) != 3 or assign_s[0] != "x" or assign_s[1] not in ("=", "~"):
            raise ValueError("Usa la forma: valuta 3 * x + 5 ; x = 14")
        v_toks, _ = encode_term(assign_s[2], allow_objects=False)
        out_e: list[int] = []
        for tk in expr_s:
            if tk == "x":
                out_e.append(VAR_X)
            elif tk in ("+", "-", "*"):
                out_e.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_e.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in valuta: {tk!r}")
        if not out_e:
            raise ValueError("Espressione vuota in valuta.")
        return prefix + [EVAL_CMD] + out_e + [SEMI, VAR_X, SAME] + v_toks + [EQ]

    if cmd == "risolvi":
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("(", ")", "+", "-", "*", "^", "=", "~"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        sep_idx = next((i for i, tk in enumerate(toks_s) if tk in ("=", "~")), -1)
        if sep_idx <= 0 or sep_idx >= len(toks_s) - 1:
            raise ValueError("Esempio: risolvi 3 * x + 5 = 26  oppure  risolvi x ^ 2 - 5 * x + 6 = 0")
        lhs_s, rhs_s = toks_s[:sep_idx], toks_s[sep_idx + 1:]

        def _enc_side(side: list[str]) -> list[int]:
            out_s: list[int] = []
            for tk in side:
                if tk == "x":
                    out_s.append(VAR_X)
                elif tk in ("(", ")", "+", "-", "*", "^"):
                    out_s.append(TOKEN_TO_ID[tk])
                elif tk.isascii() and tk.isdecimal():
                    out_s.extend(ord(c) - 48 for c in tk)
                else:
                    raise ValueError(f"Token non valido in risolvi: {tk!r}")
            return out_s

        return prefix + [SOLVE_CMD] + _enc_side(lhs_s) + [SAME] + _enc_side(rhs_s) + [EQ]

    if cmd == "deduci":
        raw = " ".join(args)
        for ch in (";", ",", "?"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        if "?" not in toks_s:
            raise ValueError("Esempio: deduci a implica b ; non b ? non a")
        allowed_d = set(DEDUCE_SYMBOLS) | {"implica", "e", "non", "contraddizione", ";", ",", "?"}
        if any(tk not in allowed_d for tk in toks_s):
            raise ValueError(f"Token non valido in deduci. Simboli ammessi: {', '.join(DEDUCE_SYMBOLS)}, non, e, implica, ;, ,, ?")
        return prefix + [DEDUCE_CMD] + [TOKEN_TO_ID[tk] for tk in toks_s] + [EQ]

    if cmd == "ordina":
        sp = split_set_args(" ".join(args))
        if len(sp) != 1:
            raise ValueError("Esempio: ordina { 18 , 3 , 25 , 7 }")
        return prefix + [SORT_CMD] + parse_set_expr(sp[0]) + [EQ]

    if cmd == "mcd":
        if len(args) != 2:
            raise ValueError("Esempio: mcd 48 18")
        t1, _ = encode_term(args[0], allow_objects=False)
        t2, _ = encode_term(args[1], allow_objects=False)
        return prefix + [GCD_CMD] + t1 + [SEP] + t2 + [EQ]

    def _encode_decimal_str(raw_num: str) -> list[int]:
        out_n: list[int] = []
        s = raw_num.strip()
        if s.startswith("-"):
            out_n.append(MINUS)
            s = s[1:]
        if "." in s:
            ip, fp = s.split(".", 1)
            if not (ip.isascii() and ip.isdecimal() and fp.isascii() and fp.isdecimal()):
                raise ValueError(f"Numero decimale non valido: {raw_num!r}")
            out_n.extend(ord(c) - 48 for c in ip)
            out_n.append(DOT)
            out_n.extend(ord(c) - 48 for c in fp)
            return out_n
        if not (s.isascii() and s.isdecimal()):
            raise ValueError(f"Numero non valido: {raw_num!r}")
        out_n.extend(ord(c) - 48 for c in s)
        return out_n

    if cmd == "decimale":
        raw = " ".join(args)
        for ch in ("+", "*", "-"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        if len(toks_s) != 3 or toks_s[1] not in ("+", "-", "*"):
            raise ValueError("Esempio: decimale 12.45 + 3.8  |  decimale 2.5 * 1.4")
        return prefix + [DEC_CMD] + _encode_decimal_str(toks_s[0]) + [TOKEN_TO_ID[toks_s[1]]] + _encode_decimal_str(toks_s[2]) + [EQ]

    if cmd == "frazione":
        raw = " ".join(args)
        for ch in ("(", ")", "/", "+", "-", "*"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        out_f: list[int] = []
        for tk in toks_s:
            if tk in ("(", ")", "/", "+", "-", "*"):
                out_f.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_f.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in frazione: {tk!r}")
        if SLASH not in out_f:
            raise ValueError("Esempio: frazione 18 / 24  |  frazione 1 / 6 + 1 / 4  |  frazione ( 2 / 3 ) / ( 4 / 5 )")
        return prefix + [FRAC_CMD] + out_f + [EQ]

    if cmd == "potenza":
        raw = " ".join(args).replace("^", " ^ ")
        toks_s = raw.split()
        if len(toks_s) == 3 and toks_s[1] == "^":
            a_s, b_s = toks_s[0], toks_s[2]
        elif len(toks_s) == 2:
            a_s, b_s = toks_s[0], toks_s[1]
        else:
            raise ValueError("Esempio: potenza 3 ^ 4")
        t1, _ = encode_term(a_s, allow_objects=False)
        t2, _ = encode_term(b_s, allow_objects=False)
        return prefix + [POW_CMD] + t1 + [POW_OP] + t2 + [EQ]

    if cmd == "radice":
        if len(args) != 1:
            raise ValueError("Esempio: radice 144")
        t1, _ = encode_term(args[0], allow_objects=False)
        return prefix + [SQRT_CMD] + t1 + [EQ]

    if cmd == "modulo":
        if len(args) != 2:
            raise ValueError("Esempio: modulo 53 7")
        t1, _ = encode_term(args[0], allow_objects=False)
        t2, _ = encode_term(args[1], allow_objects=False)
        return prefix + [MOD_CMD] + t1 + [SEP] + t2 + [EQ]

    if cmd == "calcola":
        raw = " ".join(args)
        for ch in ("(", ")", "+", "-", "*"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        out_c: list[int] = []
        for tk in toks_s:
            if tk in ("(", ")", "+", "-", "*"):
                out_c.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_c.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in calcola: {tk!r}")
        if not out_c:
            raise ValueError("Esempio: calcola ( 3 + 4 ) * ( 10 - 2 )")
        return prefix + [CALC_CMD] + out_c + [EQ]

    if cmd == "disequazione":
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("+", "-", "*", "<", ">"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        rel_idx = next((i for i, tk in enumerate(toks_s) if tk in ("<", ">")), -1)
        if rel_idx <= 0 or rel_idx >= len(toks_s) - 1:
            raise ValueError("Esempio: disequazione 3 * x + 2 > 14")
        out_q: list[int] = []
        for tk in toks_s:
            if tk == "x":
                out_q.append(VAR_X)
            elif tk in ("+", "-", "*", "<", ">"):
                out_q.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_q.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in disequazione: {tk!r}")
        return prefix + [INEQ_CMD] + out_q + [EQ]

    if cmd == "sistema":
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("+", "-", "*", ";", "=", "~"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        if ";" not in toks_s:
            raise ValueError("Esempio: sistema x + y = 10 ; x - y = 4")
        out_sys: list[int] = []
        for tk in toks_s:
            if tk in ("=", "~"):
                out_sys.append(SAME)
            elif tk in ("x", "y", "+", "-", "*", ";"):
                out_sys.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_sys.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in sistema: {tk!r}")
        return prefix + [SYS_CMD] + out_sys + [EQ]

    if cmd in ("soddisfa", "tautologia"):
        raw = " ".join(args).replace("(", " ( ").replace(")", " ) ")
        toks_s = raw.split()
        allowed_sat = set(SAT_VAR_NAMES) | {"(", ")", "vero", "falso", "non", "e", "o", "implica"}
        if not toks_s or any(tk not in allowed_sat for tk in toks_s):
            raise ValueError(f"Esempio: {cmd} ( p o q ) e ( non p o a )")
        return prefix + [TOKEN_TO_ID[cmd]] + [TOKEN_TO_ID[tk] for tk in toks_s] + [EQ]

    if cmd in ("quantifica", "filtra"):
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("{", "}", "(", ")", ",", ";", "<", ">", "+", "-", "*", "=", "~"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        allowed_fol = {"ogni", "esiste", "{", "}", ",", ";", "vuoto", "(", ")", "non", "e", "o",
                       "pari", "dispari", "multiplo", "x", "<", ">", "+", "-", "*", "~"}
        out_fol: list[int] = []
        for tk in toks_s:
            if tk == "=":
                out_fol.append(SAME)
            elif tk in allowed_fol:
                out_fol.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_fol.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in {cmd}: {tk!r}")
        if SEMI not in out_fol:
            raise ValueError(f"Esempio: {cmd} ogni {{ 4 , 12 , 18 }} ; pari" if cmd == "quantifica"
                             else "Esempio: filtra { 3 , 8 , 14 , 20 } ; ( pari e x > 10 )")
        return prefix + [TOKEN_TO_ID[cmd]] + out_fol + [EQ]

    if cmd == "sillogismo":
        raw = " ".join(args).replace(";", " ; ").replace("?", " ? ")
        toks_s = raw.split()
        allowed_sy = set(DEDUCE_SYMBOLS) | {"ogni", "esiste", "implica", "non", ";", "?"}
        if "?" not in toks_s or any(tk not in allowed_sy for tk in toks_s):
            raise ValueError("Esempio: sillogismo ogni a implica b ; ogni b implica c ? ogni a implica c")
        return prefix + [SYLL_CMD] + [TOKEN_TO_ID[tk] for tk in toks_s] + [EQ]

    if cmd in ("espandi", "semplifica"):
        raw = _expand_implicit_mul(" ".join(args))
        for ch in ("(", ")", "+", "-", "*", "^"):
            raw = raw.replace(ch, f" {ch} ")
        toks_s = raw.split()
        out_alg: list[int] = []
        for tk in toks_s:
            if tk == "x":
                out_alg.append(VAR_X)
            elif tk in ("(", ")", "+", "-", "*", "^"):
                out_alg.append(TOKEN_TO_ID[tk])
            elif tk.isascii() and tk.isdecimal():
                out_alg.extend(ord(c) - 48 for c in tk)
            else:
                raise ValueError(f"Token non valido in {cmd}: {tk!r}")
        if not out_alg:
            raise ValueError(f"Esempio: {cmd} 3 * ( 2 * x + 4 )" if cmd == "espandi"
                             else f"Esempio: {cmd} 5 * x + 3 + 2 * x - 1")
        return prefix + [TOKEN_TO_ID[cmd]] + out_alg + [EQ]

    if cmd in ("minimo", "massimo", "mediana", "media"):
        sp = split_set_args(" ".join(args))
        if len(sp) != 1:
            raise ValueError(f"Esempio: {cmd} {{ 18 , 3 , 25 , 7 }}")
        return prefix + [TOKEN_TO_ID[cmd]] + parse_set_expr(sp[0]) + [EQ]

    if cmd == "mcm":
        if len(args) != 2:
            raise ValueError("Esempio: mcm 12 18")
        t1, _ = encode_term(args[0], allow_objects=False)
        t2, _ = encode_term(args[1], allow_objects=False)
        return prefix + [LCM_CMD] + t1 + [SEP] + t2 + [EQ]

    if cmd in ("primo", "fattorizza"):
        if len(args) != 1:
            raise ValueError(f"Esempio: {cmd} 29" if cmd == "primo" else f"Esempio: {cmd} 36")
        t1, _ = encode_term(args[0], allow_objects=False)
        return prefix + [TOKEN_TO_ID[cmd]] + t1 + [EQ]

    if cmd == "sequenza":
        raw = " ".join(args).replace(",", " ")
        # Merge standalone unary minus before a digit token: `- 5` -> `-5`
        raw_toks = raw.split()
        nums: list[int] = []
        i_s = 0
        while i_s < len(raw_toks):
            tk = raw_toks[i_s]
            if tk == "-" and i_s + 1 < len(raw_toks) and raw_toks[i_s + 1].isascii() and raw_toks[i_s + 1].isdecimal():
                nums.append(-int(raw_toks[i_s + 1]))
                i_s += 2
            elif tk.startswith("-") and len(tk) > 1 and tk[1:].isascii() and tk[1:].isdecimal():
                nums.append(int(tk))
                i_s += 1
            elif tk.isascii() and tk.isdecimal():
                nums.append(int(tk))
                i_s += 1
            else:
                raise ValueError(f"Numero non valido in sequenza: {tk!r}")
        if len(nums) < 3:
            raise ValueError("Esempio: sequenza 3 , 7 , 11 , 15")
        out_sq: list[int] = [SEQ_CMD]
        for j_s, v_s in enumerate(nums):
            if j_s > 0:
                out_sq.append(SEP)
            out_sq.extend(signed_digits_of(v_s))
        return prefix + out_sq + [EQ]

    raise ValueError(f"Comando sconosciuto: {cmd!r}")
