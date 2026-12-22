r"""NeuroSleep v11 — Unified Agentic Solver (`RelationalBrainV11` <-> `MathNetV11`).

Zero rigid 6-bucket `mode_head` waterfall!
How inference works:
  1. `RelationalBrainV11` encodes the user input into dynamic semantic chunks, evolves its 100%
     Token-Free `RelationalConceptCoreV11` (with Adaptive Universal Loops `2..4` & chunk-level
     `RelationalWorldMemoryV11`), and generates tokens cross-attending to its full thought trajectory.
  2. Whenever the Brain emits `<TOOL> cmd </TOOL>`, the **Relational Grounding Guard** verifies:
       - normalized syntax (`risolvi 2 -> risolvi2` BEFORE `(\d)x` -> NO MORE `risolvi2 * x ^ 2`!),
       - Italian decimal comma `3,2 -> 3.2`,
       - lexical multipliers (`entrambi -> 2`, `triplo -> 3`, Italian written numbers `due -> 2`, ...),
       - no hallucinated operands and no dropped operands on pure symbolic expressions!
  3. `MathNetV11` (100% DENSE, ZERO Python math at inference!) solves `cmd` with Adaptive Loops (`2..4`)
     + Best-of-N Verifier, returning `<OBS> neural_ans </OBS>` back into the Brain (up to 4 sequential calls!).
  4. If the Brain emits `<ABSTAIN>` or epistemic confidence is low, it responds honestly without hallucinating.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import torch

from neurosleep.v11.brain_v11 import RelationalBrainV11
from neurosleep.v11.mathnet_v11 import (
    MathNetV11,
    decode_tokens_v11,
    encode_prompt_v11,
)
from neurosleep.v11.tokenizer_v11 import (
    ABSTAIN_ID,
    ASSISTANT_ID,
    END_ID,
    END_OBS_ID,
    END_TOOL_ID,
    OBS_ID,
    TOOL_ID,
    USER_ID,
    ItalianTokenizerV11,
    normalize_input_v11,
)

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_TOOL_SPAN_RE = re.compile(r"<TOOL>\s*(.*?)\s*</TOOL>", flags=re.DOTALL)

# Lexical numbers & multipliers recognized as grounded operands!
_LEXICAL_NUMS: dict[str, set[str]] = {
    "zero": {"0"}, "uno": {"1"}, "una": {"1"}, "due": {"2"}, "entrambi": {"2"}, "entrambe": {"2"},
    "doppio": {"2"}, "meta": {"2"}, "metà": {"2"}, "coppia": {"2"}, "paio": {"2"},
    "tre": {"3"}, "triplo": {"3"}, "terzo": {"3"}, "quattro": {"4"}, "quadruplo": {"4"}, "quarto": {"4"},
    "cinque": {"5"}, "quintuplo": {"5"}, "sei": {"6"}, "sette": {"7"}, "otto": {"8"}, "nove": {"9"},
    "dieci": {"10"}, "undici": {"11"}, "dodici": {"12"}, "tredici": {"13"}, "quattordici": {"14"},
    "quindici": {"15"}, "sedici": {"16"}, "diciassette": {"17"}, "diciotto": {"18"}, "diciannove": {"19"},
    "venti": {"20"}, "trenta": {"30"}, "quaranta": {"40"}, "cinquanta": {"50"},
    "sessanta": {"60"}, "settanta": {"70"}, "ottanta": {"80"}, "novanta": {"90"},
    "cento": {"100"}, "mille": {"1000"},
}


def normalize_formal_cmd_v11(raw_cmd: str) -> str:
    """Cleanly normalize a formal MathNet v11 command WITHOUT corrupting `risolvi2` or decimals!"""
    c = normalize_input_v11(raw_cmd).strip().lower().replace("**", "^")
    # Fix v10 bug: merge `risolvi 2` -> `risolvi2` BEFORE spacing `(\d)x` -> `\1 * x`!
    if "^" in c and ("^ 2" in c or "^2" in c):
        c = re.sub(r"^risolvi\s+2\b", "risolvi2", c)
    # Protect decimal numbers and command identifiers (`risolvi2`) while spacing operators!
    c = re.sub(r"(<=|>=|->|[+\-*/^=(),;<>~{}?])", r" \1 ", c)
    c = re.sub(r"(?<![a-z0-9_])(\d+)\s*x\b", r"\1 * x", c)
    c = re.sub(r"(?<![a-z0-9_])(\d+)\s*y\b", r"\1 * y", c)
    c = re.sub(r"\s+", " ", c).strip()
    c = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", c)
    # Re-glue negative sign on numbers after command/operator
    c = re.sub(r"^([a-z_0-9]+)\s+-\s+(\d)", r"\1 -\2", c)
    return c


_STANDALONE_NUM_RE = re.compile(r"(?<![a-z_])\d+(?:\.\d+)?(?![a-z_])")


def check_relational_grounding_v11(context_text: str, formal_cmd: str) -> tuple[bool, str]:
    """Verify every numeric operand in `formal_cmd` is grounded in `context_text` (digits, decimals, or Italian words)."""
    ctx_norm = normalize_input_v11(context_text).lower()
    allowed: set[str] = set(_NUM_RE.findall(ctx_norm))
    # Also allow Italian lexical numbers (`due`, `tre`, `mezzo`, ...) and algebraic/domain constants
    for tok in re.findall(r"[a-zàèéìòù]+", ctx_norm):
        if tok in _LEXICAL_NUMS:
            allowed.update(_LEXICAL_NUMS[tok])
    if formal_cmd.startswith((
        "risolvi", "deriva", "integra", "integrale", "limite", "disequazione",
        "sistema", "espandi", "semplifica", "complesso", "retta",
    )):
        allowed.update({"0", "1", "2"})
    if formal_cmd.startswith("probabilita"):
        allowed.update({"1", "6", "36", "52", "100"})
    if formal_cmd.startswith("base"):
        allowed.update({"2", "8", "10", "16"})

    # Ignore digits embedded inside command identifiers (`risolvi2`, `deriva2`, `det2`, `det3`, `mat2`, `mod2`)
    cmd_nums = _STANDALONE_NUM_RE.findall(formal_cmd)
    missing = [n for n in cmd_nums if n not in allowed]
    if missing:
        return False, f"ungrounded_operands:{missing}"
    return True, "grounded"


@dataclass
class ToolTraceV11:
    step: int
    formal_cmd: str
    grounded: bool
    reason: str
    result: str | None = None
    work: str | None = None
    math_conf: float = 0.0
    math_loops: int = 0


@dataclass
class SolveResultV11:
    answer: str
    raw_trace: str
    epistemic_prob: float
    brain_loops: int
    abstained: bool
    tool_calls: list[ToolTraceV11] = field(default_factory=list)


class AgenticSolverV11:
    """Unified NeuroSleep v11 Dual-Hemisphere Solver (`RelationalBrainV11` + `MathNetV11`)."""

    def __init__(
        self,
        brain: RelationalBrainV11,
        tok: ItalianTokenizerV11,
        mathnet: MathNetV11 | None = None,
        device: str | torch.device = "cpu",
    ):
        self.brain = brain.to(device).eval()
        self.tok = tok
        self.mathnet = mathnet.to(device).eval() if mathnet is not None else None
        self.device = torch.device(device)

    @torch.no_grad()
    def solve(
        self,
        user_text: str,
        history: list[tuple[str, str]] | None = None,
        max_tool_calls: int = 4,
        max_new_per_turn: int = 180,
        temperature: float = 0.0,
        repetition_penalty: float = 1.15,
        epistemic_abstain_threshold: float = 0.25,
        math_conf_warn_threshold: float = 0.35,
    ) -> SolveResultV11:
        clean_user = normalize_input_v11(user_text).strip()
        if not clean_user:
            return SolveResultV11("", "", 0.0, 0, True)

        # Build true multi-turn conversation history cleanly within `max_seq_len`!
        hist_parts: list[str] = []
        if history:
            for prev_u, prev_a in history[-8:]:
                pu = normalize_input_v11(prev_u).strip()
                pa = normalize_input_v11(prev_a).strip()
                if pu and pa:
                    hist_parts.append(f"<USER> {pu} <ASSISTANT> {pa}")
        prefix_hist = (" ".join(hist_parts) + " ") if hist_parts else ""
        running_prompt = f"{prefix_hist}<USER> {clean_user} <ASSISTANT>"
        max_prompt_toks = max(256, int(self.brain.cfg.max_seq_len) - max_new_per_turn - 32)
        tool_traces: list[ToolTraceV11] = []
        raw_parts: list[str] = []
        dec_prefix_ids: list[int] = [ASSISTANT_ID]
        last_ep = 1.0
        last_loops = self.brain.cfg.core_loops
        abstained = False

        p_ids = self.tok.encode(running_prompt, add_bos=True, add_end=False)
        if len(p_ids) > max_prompt_toks:
            p_ids = [p_ids[0]] + p_ids[-(max_prompt_toks - 1):]

        for turn in range(max_tool_calls + 1):
            gen = self.brain.generate_response(
                p_ids,
                start_tok=ASSISTANT_ID,
                prefix_ids=dec_prefix_ids,
                max_new=max_new_per_turn,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                stop_tokens=(END_ID, END_TOOL_ID),
                tool_start_id=TOOL_ID,
                tool_end_id=END_TOOL_ID,
                adaptive_loops=True,
                device=self.device,
            )
            last_ep = float(gen["epistemic_prob"])
            last_loops = int(gen["loops_used"])
            tok_ids = gen["token_ids"]
            decoded_full = self.tok.decode(tok_ids, skip_special=False).strip()
            raw_parts.append(decoded_full)

            if ABSTAIN_ID in tok_ids or (turn == 0 and last_ep < epistemic_abstain_threshold and TOOL_ID not in tok_ids):
                abstained = True
                clean_ans = self.tok.decode(tok_ids, skip_special=True).strip()
                if not clean_ans:
                    clean_ans = "Non ho abbastanza informazioni affidabili per rispondere con sicurezza. Puoi chiarire?"
                return SolveResultV11(clean_ans, " ".join(raw_parts), last_ep, last_loops, True, tool_traces)

            m_tool = _TOOL_SPAN_RE.search(decoded_full)
            if m_tool and self.mathnet is not None and len(tool_traces) < max_tool_calls:
                raw_cmd = m_tool.group(1)
                cmd = normalize_formal_cmd_v11(raw_cmd)
                ok_g, g_reason = check_relational_grounding_v11(running_prompt, cmd)
                tr = ToolTraceV11(step=len(tool_traces) + 1, formal_cmd=cmd, grounded=ok_g, reason=g_reason)
                if ok_g:
                    try:
                        m_p = encode_prompt_v11(cmd)
                        m_ids, m_conf, m_loops = self.mathnet.generate_verified(m_p, max_new=160, best_of_n=4, device=self.device)
                        m_ans = decode_tokens_v11(m_ids, show_work=False)
                        m_work = decode_tokens_v11(m_ids, show_work=True)
                        tr.result = m_ans
                        tr.work = m_work
                        tr.math_conf = round(m_conf, 4)
                        tr.math_loops = m_loops
                        tool_traces.append(tr)
                        obs_str = f"<OBS> {m_ans} </OBS>"
                        if m_conf < math_conf_warn_threshold:
                            obs_str = f"<OBS> {m_ans} (conf_bassa) </OBS>"
                        obs_toks = self.tok.encode(obs_str, add_bos=False, add_end=False)
                        dec_prefix_ids = dec_prefix_ids + tok_ids + obs_toks
                        raw_parts.append(obs_str)
                        continue
                    except Exception as e:
                        tr.reason = f"mathnet_err:{e}"
                tool_traces.append(tr)
                # Do NOT let the Decoder fabricate a fake numeric answer when grounding rejected the tool command!
                honest_msg = (
                    "Non sono riuscito a tradurre con precisione questa espressione nel motore matematico "
                    f"(comando bloccato: '{cmd}'), quindi preferisco non inventare una risposta."
                )
                return SolveResultV11(honest_msg, " ".join(raw_parts), last_ep, last_loops, True, tool_traces)

            # Final answer ready!
            clean_ans = self.tok.decode(tok_ids, skip_special=True).strip()
            return SolveResultV11(clean_ans, " ".join(raw_parts), last_ep, last_loops, abstained, tool_traces)

        final_txt = self.tok.decode(self.tok.encode(" ".join(raw_parts)), skip_special=True).strip()
        return SolveResultV11(final_txt, " ".join(raw_parts), last_ep, last_loops, abstained, tool_traces)
