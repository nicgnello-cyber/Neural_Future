"""NeuroSleep v13 — 32,768-Vocab Clean Italian+Python Rust BPE Tokenizer with Atomic Digits/Symbols & TIR Protocol Tokens.

Protocol tokens (`0..19`):
  `<PAD>`, `<END>`, `<BOS>`, `<UNK>`, `<USER>`, `<ASSISTANT>`, `<THINK>`, `</THINK>`,
  `<PYTHON>`, `</PYTHON>`, `<OBS>`, `</OBS>`, `<ABSTAIN>`, `<REL>`, `<SEP>`,
  `<PARSE>`, `</PARSE>`, `<TURN>`, `<FACT>`, `<MASK>`.

Atomic digits `0..9` and atomic math/punctuation symbols stay 1-char pre-tokens so repeated symbols
(`+++++++++++`) and numbers (`774+978`) never collapse, while Python indentation (`    `) and identifiers merge cleanly!
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

PAD_ID = 0
END_ID = 1
BOS_ID = 2
UNK_ID = 3
USER_ID = 4
ASSISTANT_ID = 5
THINK_ID = 6
END_THINK_ID = 7
PYTHON_ID = 8
END_PYTHON_ID = 9
OBS_ID = 10
END_OBS_ID = 11
ABSTAIN_ID = 12
REL_ID = 13
SEP_ID = 14
PARSE_ID = 15
END_PARSE_ID = 16
TURN_ID = 17
FACT_ID = 18
MASK_ID = 19

SPECIAL_TOKENS_V13: tuple[str, ...] = (
    "<PAD>",
    "<END>",
    "<BOS>",
    "<UNK>",
    "<USER>",
    "<ASSISTANT>",
    "<THINK>",
    "</THINK>",
    "<PYTHON>",
    "</PYTHON>",
    "<OBS>",
    "</OBS>",
    "<ABSTAIN>",
    "<REL>",
    "<SEP>",
    "<PARSE>",
    "</PARSE>",
    "<TURN>",
    "<FACT>",
    "<MASK>",
)

_SPECIAL_TO_ID: dict[str, int] = {tok: i for i, tok in enumerate(SPECIAL_TOKENS_V13)}
_ATOMIC_CHARS = r"0-9+\-*/^=<>\.,!\?\(\)\[\];:\|√°%±≤≥≠≈∞∀∃⊢★"
_SPLIT_RE = re.compile(
    r"("
    + "|".join(re.escape(t) for t in SPECIAL_TOKENS_V13)
    + rf"|[{_ATOMIC_CHARS}]"
    + r"|[A-Za-zÀ-ÖØ-öø-ÿ_']+|\s+)"
)
_ATOMIC_CHAR_SET = set("0123456789+-*/^=<>. ,!?()[];:|√°%±≤≥≠≈∞∀∃⊢★") - {" "}


def _has_hf_tokenizers() -> bool:
    try:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers  # noqa: F401
        return True
    except Exception:
        return False


class TokenizerV13:
    """Fast Rust-backed ByteLevel BPE tokenizer with atomic digits/symbols and pure-Python offline fallback."""

    def __init__(self, backend: str, hf_tok=None, vocab: dict[str, int] | None = None):
        self.backend = backend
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
                "TokenizerV13 is using pure-Python '(py)' fallback! "
                "Install `tokenizers==0.21.4` for full Rust BPE cloud throughput."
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
    ) -> "TokenizerV13":
        if prefer_hf and _has_hf_tokenizers():
            from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            tok.pre_tokenizer = pre_tokenizers.Sequence([
                pre_tokenizers.Split(pattern=Regex(rf"[{_ATOMIC_CHARS}]"), behavior="isolated"),
                pre_tokenizers.ByteLevel(add_prefix_space=False),
            ])
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS_V13),
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            )
            tok.train_from_iterator(texts, trainer=trainer)
            return cls("hf", hf_tok=tok)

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
        for ch in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZàèéìòùÀÈÉÌÒÙ_'\"{}\\\n\t":
            if ch not in vocab:
                vocab[ch] = len(vocab)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for piece, freq in ranked:
            if len(vocab) >= vocab_size:
                break
            if freq >= min_frequency and piece not in vocab:
                vocab[piece] = len(vocab)
        return cls("py", vocab=vocab)

    def encode(self, text: str, add_bos: bool = False, add_end: bool = False) -> list[int]:
        if self.backend == "hf":
            ids = list(self._hf.encode(text).ids)
        else:
            ids = []
            for m in _SPLIT_RE.finditer(text):
                p = m.group(0)
                if not p:
                    continue
                if p in self._vocab:
                    ids.append(self._vocab[p])
                elif p.isspace():
                    continue
                else:
                    for ch in p:
                        ids.append(self._vocab.get(ch, UNK_ID))
        if add_bos:
            ids = [BOS_ID] + ids
        if add_end:
            ids = ids + [END_ID]
        return ids

    def encode_batch(self, texts: list[str], add_bos: bool = False, add_end: bool = False) -> list[list[int]]:
        if self.backend == "hf":
            encs = self._hf.encode_batch(texts)
            out = [list(e.ids) for e in encs]
            if add_bos:
                out = [[BOS_ID] + ids for ids in out]
            if add_end:
                out = [ids + [END_ID] for ids in out]
            return out
        return [self.encode(t, add_bos=add_bos, add_end=add_end) for t in texts]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            clean_ids = [int(i) for i in ids if int(i) >= len(SPECIAL_TOKENS_V13)]
        else:
            clean_ids = [int(i) for i in ids if int(i) != PAD_ID]
        if self.backend == "hf":
            return self._hf.decode(clean_ids, skip_special_tokens=skip_special)
        parts: list[str] = []
        for idx in clean_ids:
            if 0 <= idx < len(self._id2tok):
                tok = self._id2tok[idx]
                if not parts:
                    parts.append(tok)
                elif tok in _ATOMIC_CHAR_SET and parts[-1] in _ATOMIC_CHAR_SET:
                    parts.append(tok)
                else:
                    parts.append(" " + tok)
        return "".join(parts).strip()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "hf":
            self._hf.save(str(path))
        else:
            path.write_text(json.dumps({"backend": "py", "vocab": self._vocab}, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "TokenizerV13":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("backend") == "py":
            return cls("py", vocab=raw["vocab"])
        from tokenizers import Tokenizer
        return cls("hf", hf_tok=Tokenizer.from_file(str(path)))
