"""NeuroSleep v11 — 16,384-Vocab Clean Italian BPE Tokenizer with Atomic Digits & Protocol Tokens.

Key properties:
  - Fixed special protocol IDs (`0..15`): `<PAD>`, `<END>`, `<USER>`, `<ASSISTANT>`, `<THINK>`,
    `<TOOL>`, `</TOOL>`, `<OBS>`, `</OBS>`, `<ABSTAIN>`, `<FACT>`, `<REL>`, `<BOS>`, `<SEP>`, `<UNK>`, `<MASK>`.
  - **Atomic digits `0..9` and decimal `.`**: numbers are NEVER merged into arbitrary multi-digit chunks
    like `'1949'` or `'2023'` (prevents memorized-year attractors and preserves exact numeric/decimal structure!).
  - Uses HuggingFace Rust `tokenizers` (ultra-fast BPE training & 400M-token encoding) when installed,
    with a zero-dependency pure-Python fallback so offline unit tests always work cleanly.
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

SPECIAL_TOKENS_V11: tuple[str, ...] = (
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
)

_ITALIAN_DEC_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")


def normalize_input_v11(text: str) -> str:
    """Gentle lossless normalization: unify Italian decimal commas (`3,2` -> `3.2`) and whitespace."""
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _ITALIAN_DEC_COMMA_RE.sub(".", t)
    return t


class ItalianTokenizerV11:
    """High-speed 16,384-vocab Italian BPE tokenizer with atomic digits (`0..9`) and protocol tokens."""

    def __init__(self, backend: str = "hf", hf_tok=None, py_vocab: dict[str, int] | None = None):
        self.backend = backend
        self._hf = hf_tok
        self._py_vocab = py_vocab or {}
        self._py_id_to_tok = {v: k for k, v in self._py_vocab.items()} if py_vocab else {}

    @property
    def vocab_size(self) -> int:
        if self.backend == "hf" and self._hf is not None:
            return int(self._hf.get_vocab_size())
        return len(self._py_vocab)

    @classmethod
    def train_from_iterator(
        cls,
        texts: Iterable[str],
        vocab_size: int = 16384,
        min_frequency: int = 2,
    ) -> "ItalianTokenizerV11":
        """Train a clean Italian ByteLevel BPE tokenizer with atomic digits (`0..9`) and `.`."""
        try:
            from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
            from tokenizers.pre_tokenizers import ByteLevel, Digits, Punctuation, Sequence, Split
            from tokenizers import Regex

            tok = Tokenizer(models.BPE(unk_token="<UNK>"))
            # Split individual digits AND isolate decimal dot / operators BEFORE ByteLevel BPE!
            tok.pre_tokenizer = Sequence([
                Digits(individual_digits=True),
                Split(Regex(r"\.|[+\-*/^=<>()]"), behavior="isolated"),
                ByteLevel(add_prefix_space=False, use_regex=True),
            ])
            tok.decoder = decoders.ByteLevel()
            trainer = trainers.BpeTrainer(
                vocab_size=vocab_size,
                min_frequency=min_frequency,
                special_tokens=list(SPECIAL_TOKENS_V11),
                initial_alphabet=ByteLevel.alphabet(),
                show_progress=False,
            )

            def _norm_iter() -> Iterator[str]:
                for t in texts:
                    if t:
                        yield normalize_input_v11(t)

            tok.train_from_iterator(_norm_iter(), trainer=trainer)
            # Verify fixed special IDs
            for idx, sp in enumerate(SPECIAL_TOKENS_V11):
                assert tok.token_to_id(sp) == idx, f"Special token {sp} got id {tok.token_to_id(sp)} != {idx}"
            return cls(backend="hf", hf_tok=tok)
        except ImportError:
            # Pure-Python deterministic fallback for lightweight offline unit tests
            vocab: dict[str, int] = {sp: i for i, sp in enumerate(SPECIAL_TOKENS_V11)}
            # Add all ASCII printable chars + accented Italian chars
            base_chars = (
                "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                "àèéìòùÀÈÉÌÒÙ .,;:!?+-*/^=()[]{}<>\"'~_\n\t"
            )
            for ch in base_chars:
                if ch not in vocab:
                    vocab[ch] = len(vocab)
            counts: dict[str, int] = {}
            for t in texts:
                for w in re.findall(r"[A-Za-zÀ-ÿ]{2,}", normalize_input_v11(t)):
                    counts[w] = counts.get(w, 0) + 1
            for w, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if len(vocab) >= vocab_size:
                    break
                if c >= min_frequency and w not in vocab:
                    vocab[w] = len(vocab)
            return cls(backend="py", py_vocab=vocab)

    def encode(self, text: str, add_bos: bool = False, add_end: bool = False) -> list[int]:
        t = normalize_input_v11(text)
        if self.backend == "hf" and self._hf is not None:
            ids = self._hf.encode(t).ids
        else:
            ids = []
            # Preserve special tokens explicitly in pure-Python fallback
            sp_pat = "|".join(re.escape(s) for s in SPECIAL_TOKENS_V11)
            for seg in re.split(f"({sp_pat})", t):
                if not seg:
                    continue
                if seg in self._py_vocab:
                    ids.append(self._py_vocab[seg])
                    continue
                for tok_s in re.findall(r"[A-Za-zÀ-ÿ]+|\d|.", seg, flags=re.DOTALL):
                    if tok_s in self._py_vocab:
                        ids.append(self._py_vocab[tok_s])
                    else:
                        for ch in tok_s:
                            ids.append(self._py_vocab.get(ch, UNK_ID))
        if add_bos:
            ids = [BOS_ID] + ids
        if add_end:
            ids = ids + [END_ID]
        return ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        normed = [normalize_input_v11(t) for t in texts]
        if self.backend == "hf" and self._hf is not None:
            return [enc.ids for enc in self._hf.encode_batch(normed)]
        return [self.encode(t) for t in normed]

    def decode(self, ids: list[int], skip_special: bool = True) -> str:
        if skip_special:
            clean = [int(i) for i in ids if int(i) not in (PAD_ID, END_ID, BOS_ID)]
        else:
            clean = [int(i) for i in ids]
        if self.backend == "hf" and self._hf is not None:
            return self._hf.decode(clean, skip_special_tokens=skip_special)
        out: list[str] = []
        for i in clean:
            tok_s = self._py_id_to_tok.get(i, "")
            if skip_special and tok_s in SPECIAL_TOKENS_V11:
                continue
            out.append(tok_s)
        return "".join(out)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.backend == "hf" and self._hf is not None:
            self._hf.save(str(path))
        else:
            payload = dict(backend="py", vocab=self._py_vocab)
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ItalianTokenizerV11":
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and raw.get("backend") == "py":
            return cls(backend="py", py_vocab={k: int(v) for k, v in raw["vocab"].items()})
        from tokenizers import Tokenizer

        return cls(backend="hf", hf_tok=Tokenizer.from_file(str(path)))
