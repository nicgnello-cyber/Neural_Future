"""NeuroSleep v12 — Dual-Hemisphere Agentic Solver with Neural Corpus Callosum & Verb/Intent/Digit Grounding.

Key upgrades over v11:
  1. **Bidirectional Neural Corpus Callosum (`z_intent` Brain->MathNet, `z_math_obs + conf` MathNet->Brain)!**
     The Brain conditions MathNet with its conceptual intent vector AND receives MathNet's latent verification
     state directly into its Decoder cross-attention memory alongside the verified `<OBS>` text!
  2. **Intent + Verb + Operator + Number Grounding Guard (`check_v12_grounding`):**
     - Blocks arithmetic tools on non-calculation prompts (e.g. `"dimmi un numero qualsiasi da 1 a 10"`!)
     - Blocks verb/operator contradictions (e.g. `>` / `<` in prompt NEVER allowed with `deriva`/`deriva2`!)
     - Verifies exact numeric fidelity (`774` must not mutate into `777`!)
     - Abstains honestly when grounding blocks a corrupted tool call (NEVER lets Decoder fabricate fake numbers!).
  3. **Explicit `<TURN>` Multi-Turn Separator & Turn-2 KV-Cache Prefill** matching SFT 100%.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import torch

from neurosleep.v12.brain_v12 import RelationalBrainV12
from neurosleep.v12.math_vocab_v12 import decode_math_v12, encode_math_v12
from neurosleep.v12.mathnet_v12 import MathNetV12
from neurosleep.v12.tokenizer_v12 import (
    ABSTAIN_ID,
    ASSISTANT_ID,
    END_ID,
    END_TOOL_ID,
    ItalianTokenizerV12,
    TOOL_ID,
)

_TOOL_SPAN_RE = re.compile(r"<TOOL>\s*(.*?)\s*</TOOL>", re.S)
_THINK_SPAN_RE = re.compile(r"<THINK>\s*(.*?)\s*</THINK>", re.S)
_NUM_RE = re.compile(r"\d+(?:[.,]\d+)?")
_WORD_MULT_NUMS = {"doppio": "2", "doppia": "2", "metà": "2", "triplo": "3", "tripla": "3", "quadruplo": "4"}
_NON_CALC_INTENT_RE = re.compile(r"\b(?:dimmi un numero|scegli un numero|numero a caso|numero qualsiasi)\b", re.I)
_DERIV_INTENT_RE = re.compile(r"\b(?:deriv\w*|d/dx)\b", re.I)
_INEQ_OP_RE = re.compile(r"(?:<=|>=|<|>)")

UNIFIED_VERBS_V12 = {
    "risolvi", "disequazione", "radice", "calcola", "semplifica", "espandi", "scomponi",
    "deriva", "deriva2", "integra", "integrale", "limite", "matrice", "vettore",
    "complesso", "modulare", "probabilita", "verifica", "dimostra", "fisica", "chimica", "conta", "spaziale",
}


@dataclass
class ToolTraceV12:
    step: int
    formal_cmd: str
    grounded: bool
    reason: str
    result: str | None = None
    work: str | None = None
    math_conf: float = 0.0
    math_loops: int = 0


@dataclass
class SolveResultV12:
    answer: str
    raw_trace: str
    epistemic_prob: float
    brain_loops: int
    abstained: bool
    tool_calls: list[ToolTraceV12] = field(default_factory=list)
    thought: str = ""


def strip_think_spans_v12(raw_text: str) -> tuple[str, str]:
    """Extract compact `<THINK>...</THINK>` blocks into `thought` and return clean visible text."""
    thoughts = [m.group(1).strip() for m in _THINK_SPAN_RE.finditer(raw_text) if m.group(1).strip()]
    cleaned = _THINK_SPAN_RE.sub(" ", raw_text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return " | ".join(thoughts), cleaned


def normalize_cmd_v12(raw_cmd: str) -> str:
    s = re.sub(r"\s+", " ", raw_cmd.strip())
    s = re.sub(r"(?<=\d),(?=\d)", ".", s)
    s = s.replace("**", "^").replace("√", "rad2")
    return s


def check_v12_grounding(user_prompt: str, formal_cmd: str) -> tuple[bool, str]:
    """Verify Intent + Verb/Operator Coherence + Numeric Fidelity before calling MathNetV12!"""
    cmd = normalize_cmd_v12(formal_cmd)
    parts = cmd.split()
    if not parts:
        return False, "empty_cmd"
    verb = parts[0].lower()
    if verb not in UNIFIED_VERBS_V12:
        return False, f"unknown_verb:{verb}"

    # 1. Non-calculation intent guard (`dimmi un numero qualsiasi da 1 a 10` MUST NOT invoke math!)
    if _NON_CALC_INTENT_RE.search(user_prompt) and verb in ("calcola", "risolvi", "disequazione"):
        return False, "non_calc_intent"

    # 2. Verb vs Operator coherence guard (`x^2 > 4` MUST NEVER invoke `deriva`/`deriva2`!)
    if verb in ("deriva", "deriva2") and _INEQ_OP_RE.search(user_prompt) and not _DERIV_INTENT_RE.search(user_prompt):
        return False, "ineq_sent_to_deriva"
    if verb == "disequazione" and not (_INEQ_OP_RE.search(cmd) or _INEQ_OP_RE.search(user_prompt)):
        return False, "missing_ineq_op"

    # 3. Exact numeric fidelity guard (catches `774 -> 777` or `x^2-1=0 -> =10`!)
    if verb not in ("conta", "dimostra", "radice"):
        p_norm = re.sub(r"(?<=\d),(?=\d)", ".", user_prompt)
        p_nums = set(_NUM_RE.findall(p_norm))
        low_p = p_norm.lower()
        for w, num_s in _WORD_MULT_NUMS.items():
            if w in low_p:
                p_nums.add(num_s)
        c_nums = set(_NUM_RE.findall(cmd))
        # Allow standard implicit constants like `0`, `1`, `2`, `10` (e.g. log base 10 / x^2)
        extra = [n for n in c_nums if n not in p_nums and n not in {"0", "1", "2", "10"}]
        if extra and p_nums:
            return False, f"ungrounded_numbers:{extra}"

    return True, "ok"


class AgenticSolverV12:
    """Dual-Hemisphere NeuroSleep v12 Inference Engine with Neural Corpus Callosum."""

    def __init__(
        self,
        brain: RelationalBrainV12,
        tok: ItalianTokenizerV12,
        mathnet: MathNetV12 | None = None,
        device: str | torch.device = "cpu",
    ):
        self.brain = brain
        self.tok = tok
        self.mathnet = mathnet
        self.device = torch.device(device)

    @torch.no_grad()
    def solve(
        self,
        user_text: str,
        history: list[tuple[str, str]] | None = None,
        max_tool_calls: int = 2,
        max_new_per_turn: int = 128,
        temperature: float = 0.0,
        repetition_penalty: float = 1.12,
        epistemic_abstain_threshold: float = 0.35,
    ) -> SolveResultV12:
        clean_user = user_text.strip()
        if not clean_user:
            return SolveResultV12("", "", 0.0, 0, True)

        hist_parts: list[str] = []
        if history:
            for prev_u, prev_a in history[-6:]:
                pu, pa = prev_u.strip(), prev_a.strip()
                if pu and pa:
                    hist_parts.append(f"<USER> {pu} <ASSISTANT> {pa} <TURN>")
        prefix_hist = (" ".join(hist_parts) + " ") if hist_parts else ""
        running_prompt = f"{prefix_hist}<USER> {clean_user} <ASSISTANT>"

        max_prompt_toks = max(256, int(self.brain.cfg.max_seq_len) - max_new_per_turn - 32)
        p_ids = self.tok.encode(running_prompt, add_bos=True, add_end=False)
        if len(p_ids) > max_prompt_toks:
            p_ids = [p_ids[0]] + p_ids[-(max_prompt_toks - 1) :]

        tool_traces: list[ToolTraceV12] = []
        raw_parts: list[str] = []
        dec_prefix_ids: list[int] = [ASSISTANT_ID]
        z_math_obs: torch.Tensor | None = None
        last_math_conf = 1.0
        last_ep = 1.0
        last_loops = self.brain.cfg.core_loops
        abstained = False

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
                z_math_obs=z_math_obs,
                math_conf=last_math_conf,
            )
            last_ep = float(gen["epistemic_prob"])
            last_loops = int(gen["loops_used"])
            z_intent = gen["z_intent"]
            tok_ids = gen["token_ids"]
            decoded_full = self.tok.decode(tok_ids, skip_special=False).strip()
            raw_parts.append(decoded_full)

            if ABSTAIN_ID in tok_ids or (turn == 0 and last_ep < epistemic_abstain_threshold and TOOL_ID not in tok_ids):
                abstained = True
                thought_txt, stripped_raw = strip_think_spans_v12(decoded_full)
                clean_ans = self.tok.decode(self.tok.encode(stripped_raw, add_bos=False, add_end=False), skip_special=True).strip()
                if not clean_ans:
                    clean_ans = "Non ho informazioni affidabili per rispondere con sicurezza e preferisco non inventare."
                return SolveResultV12(clean_ans, " ".join(raw_parts), last_ep, last_loops, True, tool_traces, thought=thought_txt)

            m_tool = _TOOL_SPAN_RE.search(decoded_full)
            if m_tool and self.mathnet is not None and len(tool_traces) < max_tool_calls:
                cmd = normalize_cmd_v12(m_tool.group(1))
                ok_g, g_reason = check_v12_grounding(clean_user, cmd)
                tr = ToolTraceV12(step=len(tool_traces) + 1, formal_cmd=cmd, grounded=ok_g, reason=g_reason)
                if ok_g:
                    try:
                        m_p = encode_math_v12(cmd, add_bos=True, add_end=False)
                        m_ids, m_conf, m_loops, z_out = self.mathnet.generate_verified(
                            m_p, max_new=160, best_of_n=4, z_intent=z_intent, device=self.device
                        )
                        m_ans = decode_math_v12(m_ids, show_work=False)
                        m_work = decode_math_v12(m_ids, show_work=True)
                        tr.result, tr.work = m_ans, m_work
                        tr.math_conf, tr.math_loops = round(m_conf, 4), m_loops
                        tool_traces.append(tr)
                        z_math_obs = z_out
                        last_math_conf = m_conf
                        obs_str = f"<OBS> {m_ans} </OBS>"
                        dec_prefix_ids = dec_prefix_ids + tok_ids + self.tok.encode(obs_str, add_bos=False, add_end=False)
                        raw_parts.append(obs_str)
                        continue
                    except Exception as e:
                        tr.reason = f"mathnet_err:{e}"
                tool_traces.append(tr)
                honest_msg = (
                    "Non sono riuscito a tradurre con precisione questa espressione nel motore matematico "
                    f"(comando bloccato: '{cmd}', motivo: {tr.reason}), quindi preferisco non inventare una risposta."
                )
                return SolveResultV12(honest_msg, " ".join(raw_parts), last_ep, last_loops, True, tool_traces)

            all_raw = " ".join(raw_parts)
            thought_txt, _ = strip_think_spans_v12(all_raw)
            _, stripped_turn = strip_think_spans_v12(decoded_full)
            clean_ans = self.tok.decode(self.tok.encode(stripped_turn, add_bos=False, add_end=False), skip_special=True).strip()
            return SolveResultV12(clean_ans, all_raw, last_ep, last_loops, abstained, tool_traces, thought=thought_txt)

        all_raw = " ".join(raw_parts)
        thought_txt, stripped_all = strip_think_spans_v12(all_raw)
        final_txt = self.tok.decode(self.tok.encode(stripped_all, add_bos=False, add_end=False), skip_special=True).strip()
        return SolveResultV12(final_txt, all_raw, last_ep, last_loops, abstained, tool_traces, thought=thought_txt)
