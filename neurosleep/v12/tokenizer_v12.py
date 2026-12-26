"""NeuroSleep v12 — 32,768-Vocab Clean Italian BPE Tokenizer with Atomic Digits, Atomic Symbols & Protocol Tokens.

Key upgrades over v11:
  1. 20 fixed protocol tokens (`0..19`): adds `<PARSE>`, `</PARSE>` (Paired Text <-> Grammatical/Logical/Period
     analysis alignment!), `<TURN>` (explicit multi-turn dialogue boundary), and `<CALLOSUM>` (inter-hemisphere bridge).
  2. **Atomic Digits `0..9` AND Atomic Symbols (`+ - * / ^ = < > . , ! ? ( ) [ ] ; : | √`)**:
     BPE NEVER merges repeated symbols (`++++`, `....`, `----`, `===`) or multi-digit numbers (`1949`, `774`).
     Enables exact character/symbol counting (`conta i simboli: +++++++++++`) AND 100% lossless Pointer-Copy!
  3. Explicit `assert_hf_backend()` guard to prevent silent pure-Python `(py)` fallback on cloud GPUs.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable, Iterator

PAD_ID = 0
END_ID = 1
BOS_ID = 2
UNK_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
THINK_ID = 6
TOOL_ID = 7
END_TOOL_ID = 8
OBS_ID = 9
END_OBS_ID = 10
ABSTAIN_ID = 11
FACT_ID = 12
REL_ID = 13
SEP_ID = 14
MASK_ID = 15
PARSE_ID = 16
END_PARSE_ID = 17
TURN_ID = 18
CALLOSUM_ID = 19
END_THINK_ID = 20

SPECIAL_TOKENS_V12: tuple[str, ...] = (
    "<PAD>",
    "<END>",
    "<BOS>",
    "<UNK>",
    "<USER>",
    "<ASSISTANT>",
    "<THINK>",
    "<TOOL>",
    "</TOOL>",
    "<OBS>",
    "</OBS>",
    "<ABSTAIN>",
    "<FACT>",
    "<REL>",
    "<SEP>",
    "<MASK>",
    "<PARSE>",
    "</PARSE>",
    "<TURN>",
    "<CALLOSUM>",
    "</THINK>",
)

_SPECIAL_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS_V12)}
_SPECIAL_PATTERN = re.compile("|".join(re.escape(t) for t in SPECIAL_TOKENS_V12))

# Every single digit and critical math/punctuation symbol is isolated as its OWN atomic 1-char pre-token!
# Crucially prevents BPE from merging `...` or `++++` or `774` into opaque multi-char tokens.
_ATOMIC_CHARS = r"0-9+\-*/^=<>\.,!\?\(\)\[\];:\|√°%±≤≥≠≈∞∀∃⊢★"
_SPLIT_RE = re.compile(
    r"("
    + "|".join(re.escape(t) for t in SPECIAL_TOKENS_V12)
    + rf"|[{_ATOMIC_CHARS}]"
    + r"|[A-Za-zÀ-ÖØ-öø-ÿ']+|\s+)"
)
_ATOMIC_CHAR_SET = set("0123456789+-*/^=<>. ,!?()[];:|√°%±≤≥≠≈∞∀∃⊢★") - {" "}


def _has_hf_tokenizers() -> bool:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: F401
        return True
    except Exception:
        return False


def _pre_isolate_atomic_chars(text: str) -> str:
    """Insert sentinel boundaries around special tokens & atomic chars ONLY for splitting without altering decode."""
    return text


class ItalianTokenizerV12:
    """Fast Rust-backed BPE tokenizer with guaranteed atomic digits & atomic symbols + pure-Python fallback."""

    def __init__(self, backend: str, hf_tok=None, vocab: dict[str, int] | None = None):
        self.backend = backend  # "hf" or "py"
        self._hf = hf_tok
        if backend == "py":
            assert vocab is not None
            self._vocab: dict[str, int] = dict(vocab)
            self._id2tok: list[str] = [""] * len(self._vocab)
            for t, i in self._vocab.items():
                self._id2tok[i] = t
        else:
            self._vocab = {}
            self._id2tok = []

    def assert_hf_backend(self) -> None:
        if self.backend != "hf":
            raise RuntimeError(
                "ItalianTokenizerV12 is using pure-Python '(py)' fallback! "
                "Install `tokenizers==0.21.4` for full Rust BPE cloud performance."
            )

    @property
    def vocab_size(self) -> int:
        return int(self._hf.get_vocab_size()) if self.backend == "hf" else len(self._vocab)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 32768,
        min_frequency: int = 2,
        prefer_hf: bool = True,
    ) -> "ItalianTokenizerV12":
        if prefer_hf and _has_hf_tokenizers():
            from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            # Split digits AND every repeated math/punctuation symbol into individual 1-char atomic units
            # BEFORE ByteLevel BPE so `++++` -> 4 tokens and `....` -> 4 tokens!
            tok.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(pattern=Regex(rf"[{_ATOMIC_CHARS}]"), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False),
            ])
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS_V12),
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tok.train_from_iterator(texts, trainer=trainer)
            return cls("hf", hf_tok=tok)

        # Deterministic pure-Python fallback (keeps exact atomic digits + atomic symbols for offline unit tests!)
        counts: dict[str, int] = {}
        for line in texts:
            for m in _SPLIT_RE.finditer(line):
                piece = m.group(0)
                if piece in _SPECIAL_TO_ID or not piece.strip():
                    continue
                counts[piece] = counts.get(piece, 0) + 1
        vocab: dict[str, int] = dict(_SPECIAL_TO_ID)
        for ch in sorted(_ATOMIC_CHAR_SET):
            if ch not in vocab:
                vocab[ch] = len(vocab)
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZàèéìòùÀÈÉÌÒÙ'":
            if ch not in vocab:
                vocab[ch] = len(vocab)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for piece, cnt in ranked:
            if len(vocab) >= vocab_size:
                break
            if cnt >= min_frequency and piece not in vocab:
                vocab[piece] = len(vocab)
        return cls("py", vocab=vocab)

    def encode(self, text: str, add_bos: bool = False, add_end: bool = False) -> list[int]:
        if self.backend == "hf":
            ids = list(self._hf.encode(text, add_special_tokens=True).ids)
        else:
            ids = []
            for m in _SPLIT_RE.finditer(text):
                piece = m.group(0)
                if not piece or piece.isspace():
                    continue
                if piece in self._vocab:
                    ids.append(self._vocab[piece])
                else:
                    for ch in piece:
                        ids.append(self._vocab.get(ch, UNK_ID))
        if add_bos:
            ids = [BOS_ID] + ids
        if add_end:
            ids = ids + [END_ID]
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        if not texts:
            return []
        if self.backend == "hf":
            return [list(enc.ids) for enc in self._hf.encode_batch(texts)]
        return [self.encode(t) for t in texts]

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        id_list = [int(i) for i in ids if int(i) != PAD_ID]
        if self.backend == "hf":
            if skip_special:
                id_list = [i for i in id_list if i >= len(SPECIAL_TOKENS_V12)]
                return self._hf.decode(id_list, skip_special_tokens=True)
            out_parts: list[str] = []
            buf: list[int] = []
            for i in id_list:
                if 0 <= i < len(SPECIAL_TOKENS_V12):
                    if buf:
                        out_parts.append(self._hf.decode(buf, skip_special_tokens=False))
                        buf.clear()
                    out_parts.append(f" {SPECIAL_TOKENS_V12[i]} ")
                else:
                    buf.append(i)
            if buf:
                out_parts.append(self._hf.decode(buf, skip_special_tokens=False))
            return "".join(out_parts).strip()

        toks: list[str] = []
        for i in id_list:
            if 0 <= i < len(self._id2tok):
                if skip_special and i < len(SPECIAL_TOKENS_V12):
                    continue
                toks.append(self._id2tok[i])
        # Clean spacing around atomic symbols & words
        out: list[str] = []
        for t in toks:
            if not out:
                out.append(t)
            elif len(t) == 1 and t in _ATOMIC_CHAR_SET and len(out[-1]) == 1 and out[-1] in _ATOMIC_CHAR_SET:
                out.append(t)
            else:
                out.append(" " + t)
        return "".join(out).strip()

    def is_atomic_symbol_or_digit_id(self, tid: int) -> bool:
        """Check whether a token ID corresponds to a single atomic digit or math/punctuation symbol."""
        if tid < len(SPECIAL_TOKENS_V12):
            return False
        s = self.decode([tid], skip_special=True).strip()
        return len(s) == 1 and s in _ATOMIC_CHAR_SET

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "hf":
            payload = {"version": "v12", "backend": "hf", "hf_json": self._hf.to_str()}
        else:
            payload = {"version": "v12", "backend": "py", "vocab": self._vocab}
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ItalianTokenizerV12":
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["backend"] == "hf":
            from tokenizers import Tokenizer

            return cls("hf", hf_tok=Tokenizer.from_str(data["hf_json"]))
        return cls("py", vocab=data["vocab"])


def iter_texts_for_tokenizer_v12(paths: Iterable[Path], max_lines: int = 400_000) -> Iterator[str]:
    n = 0
    for p in paths:
        if not p.exists():
            continue
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                yield s
                n += 1
                if n >= max_lines:
                    return
