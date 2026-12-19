"""Backward-Compatible Extended Symbolic Vocabulary for MathNet v10.

Preserves ALL 117 symbolic IDs (`0..116`) from `neurosleep.vocab` VERBATIM (digits `0..9` strictly atomic!),
and appends the new canonical `v10` mathematical operators & commands (`117..129`) so MathNet v10 natively
covers 80+ formal tasks (2nd-degree algebra, PEMDAS, truth verification, derivatives, combinatorics, physics).
"""
from __future__ import annotations

import re

from neurosleep.vocab import (
    END,
    EQ,
    ID_TO_TOKEN as BASE_ID_TO_TOKEN,
    PAD,
    PIPE,
    SEMI,
    SEP,
    TOKEN_TO_ID as BASE_TOKEN_TO_ID,
)

V10_EXTRA_TOKENS: tuple[str, ...] = (
    "risolvi2",    # 117: 2nd-degree equations (`risolvi2 x ^ 2 = 9`, `risolvi2 x ^ 2 - 5 * x + 6 = 0`)
    "verifica",    # 118: truth verification (`verifica 5 + 5 = 13` -> `falso , 10`)
    "deriva",      # 119: symbolic polynomial derivative (`deriva 3 * x ^ 2 + 2 * x + 7` -> `6 * x + 2`)
    "fattoriale",  # 120: n!
    "combina",     # 121: binomial coefficient C(n, k)
    "ipotenusa",   # 122: Pythagorean hypotenuse sqrt(a^2 + b^2)
    "ass",         # 123: absolute value |n|
    "spazio",      # 124: physics s = v * t
    "velocita",    # 125: physics v = s / t
    "ohm",         # 126: physics V = R * I
    "nessuna",     # 127: no real roots verdict
    "!",           # 128: factorial symbol
    "delta",       # 129: discriminant marker inside quadratic scratchpad
)

ID_TO_TOKEN_V10: tuple[str, ...] = BASE_ID_TO_TOKEN + V10_EXTRA_TOKENS
TOKEN_TO_ID_V10: dict[str, int] = {tok: idx for idx, tok in enumerate(ID_TO_TOKEN_V10)}
VOCAB_SIZE_V10: int = len(ID_TO_TOKEN_V10)

# Tokenize multi-digit numbers (so adjacent space-separated numbers never glue together!), identifiers, or symbols
_SYM_V10_RE = re.compile(r"[0-9]+|[a-zA-Z_][a-zA-Z0-9_]*|[^\s]")


def encode_text_v10(text: str, append_eq: bool = False, append_end: bool = False) -> list[int]:
    """Encode a canonical v10 symbolic math string with strictly atomic ASCII digits `0..9`.

    Automatically inserts `SEP` (`,`) between two adjacent whitespace-separated numbers
    (e.g. `somma 5073 95` -> `[somma, 5, 0, 7, 3, ',', 9, 5]`) so multi-argument commands
    NEVER lose their operand boundary!
    """
    raw = text.strip().lower().replace("**", "^")
    ids: list[int] = []
    prev_was_num = False
    for m in _SYM_V10_RE.findall(raw):
        if m[0].isdigit():
            if prev_was_num:
                ids.append(SEP)
            for ch in m:
                ids.append(int(ch))
            prev_was_num = True
            continue
        prev_was_num = False
        if m in TOKEN_TO_ID_V10:
            ids.append(TOKEN_TO_ID_V10[m])
            continue
        raise ValueError(f"Unknown MathNet v10 token: {m!r} in {text!r}")
    if append_eq and (not ids or ids[-1] != EQ):
        ids.append(EQ)
    if append_end:
        ids.append(END)
    return ids


def encode_prompt_v10(prompt: str) -> list[int]:
    """Encode a MathNet v10 prompt ending with the `=` answer-start delimiter."""
    return encode_text_v10(prompt, append_eq=True, append_end=False)


def encode_example_v10(prompt: str, scratchpad: str, final_answer: str) -> tuple[list[int], int]:
    """Encode `(prompt = scratchpad | final_answer <END>)` and return `(token_ids, prefix_len)`.

    `prefix_len` is the exact length of `prompt =` (so bidirectional prefix encoding NEVER sees scratchpad/answer!).
    """
    pfx = encode_prompt_v10(prompt)
    ans: list[int] = []
    if scratchpad.strip():
        ans.extend(encode_text_v10(scratchpad, append_eq=False, append_end=False))
        ans.append(PIPE)
    ans.extend(encode_text_v10(final_answer, append_eq=False, append_end=True))
    return pfx + ans, len(pfx)


def decode_tokens_v10(ids: list[int], show_work: bool = False) -> str:
    """Decode generated v10 tokens back into readable canonical math output (joining contiguous digits cleanly)."""
    toks: list[str] = []
    for tid in ids:
        if tid == END:
            break
        if tid == PAD:
            continue
        if 0 <= tid < VOCAB_SIZE_V10:
            toks.append(ID_TO_TOKEN_V10[tid])
    if not show_work and "|" in toks:
        toks = toks[toks.index("|") + 1:]

    # Join contiguous digits into numbers while preserving spaces around operators/words
    out: list[str] = []
    digit_buf: list[str] = []

    def _flush_digits() -> None:
        if digit_buf:
            out.append("".join(digit_buf))
            digit_buf.clear()

    for t in toks:
        if len(t) == 1 and "0" <= t <= "9":
            digit_buf.append(t)
        else:
            _flush_digits()
            out.append(t)
    _flush_digits()
    # Glue decimal points (`309 . 95` -> `309.95`) and unary minus (`- 25` -> `-25`)
    res = " ".join(out)
    res = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", res)
    res = re.sub(r"(^|[,;|=(+*/])\s*-\s+(\d)", r"\1 -\2", res).strip()
    return re.sub(r"\s+", " ", res)
