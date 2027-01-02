"""NeuroSleep v13-TIR — Agentic Solver with Hardened Python/SymPy Sandbox Execution & Compact `<THINK>` Parsing.

Runtime loop:
  1. LLM receives multi-turn prompt (`<USER> ... <ASSISTANT>`) and generates up to `</PYTHON>` or `<END>`.
  2. If `<PYTHON> code </PYTHON>` is emitted (and user did NOT forbid calculation):
       - Executes `code` inside `run_python_sandbox_v13` (AST-whitelisted, SymPy/math preloaded, timeout-guarded).
       - Injects `<OBS> output </OBS>` directly into the prompt and continues generation seamlessly!
  3. Extracts `<THINK>...</THINK>` into `SolveResultV13.thought` and returns crisp Italian `answer`!
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any

import torch

from neurosleep.v13.llm_v13 import NeuroSleepLLMv13
from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13
from neurosleep.v13.stats_corpus_v13 import apply_epistemic_calibration_v13
from neurosleep.v13.tokenizer_v13 import (
    ABSTAIN_ID,
    END_ID,
    END_PYTHON_ID,
    END_THINK_ID,
    PYTHON_ID,
    TokenizerV13,
)

_PY_SPAN_RE = re.compile(r"<PYTHON>\s*(.*?)\s*</PYTHON>", re.S)
_OBS_SPAN_RE = re.compile(r"<OBS>\s*(.*?)\s*</OBS>", re.S)
_THINK_SPAN_RE = re.compile(r"<THINK>\s*(.*?)\s*</THINK>", re.S)
_NON_CALC_INTENT_RE = re.compile(
    r"\b(?:dimmi un numero|scegli un numero|numero a caso|numero qualsiasi|non risolvere|non calcolare)\b",
    re.I,
)


@dataclass
class PythonToolTraceV13:
    step: int
    code: str
    ok: bool
    output: str
    error: str = ""


@dataclass
class SolveResultV13:
    answer: str
    raw_trace: str
    epistemic_prob: float
    abstained: bool
    tool_calls: list[PythonToolTraceV13] = field(default_factory=list)
    thought: str = ""
    uncertain: bool = False
    self_checked: bool = False


def strip_think_spans_v13(raw_text: str) -> tuple[str, str]:
    thoughts = [m.group(1).strip() for m in _THINK_SPAN_RE.finditer(raw_text) if m.group(1).strip()]
    cleaned = _THINK_SPAN_RE.sub(" ", raw_text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return " | ".join(thoughts), cleaned


class AgenticSolverV13:
    """Unified NeuroSleep v13-TIR Inference Engine (LLM + Hardened Python/SymPy Sandbox)."""

    def __init__(
        self,
        model: NeuroSleepLLMv13,
        tok: TokenizerV13,
        device: str | torch.device = "cpu",
        n_latent: int = 0,
        calibration: dict[str, Any] | None = None,
    ):
        self.model = model
        self.tok = tok
        self.device = torch.device(device)
        self.n_latent = n_latent
        self.calibration = calibration

    @torch.no_grad()
    def solve(
        self,
        user_text: str,
        history: list[tuple[str, str]] | None = None,
        max_tool_calls: int = 6,
        max_new_per_turn: int = 1536,
        temperature: float = 0.0,
        repetition_penalty: float = 1.08,
        epistemic_abstain_threshold: float | None = None,
        self_doubt_threshold: float | None = None,
        enable_self_doubt_recheck: bool = False,
        think_more: bool = False,
        _in_recheck: bool = False,
        _budget_forcing: bool = False,
    ) -> SolveResultV13:
        clean_user = user_text.strip()
        if not clean_user:
            return SolveResultV13("", "", 0.0, True)

        if epistemic_abstain_threshold is None:
            epistemic_abstain_threshold = float(
                self.calibration["conformal_threshold"] if self.calibration and "conformal_threshold" in self.calibration else 0.35
            )
        if self_doubt_threshold is None:
            self_doubt_threshold = float(
                self.calibration["self_doubt_threshold"] if self.calibration and "self_doubt_threshold" in self.calibration else 0.58
            )

        if think_more and not _in_recheck:
            return self._solve_think_more(
                clean_user,
                history=history,
                max_tool_calls=max_tool_calls,
                max_new_per_turn=max_new_per_turn,
                repetition_penalty=repetition_penalty,
                epistemic_abstain_threshold=epistemic_abstain_threshold,
                self_doubt_threshold=self_doubt_threshold,
            )

        hist_parts: list[str] = []
        if history:
            for prev_u, prev_a in history[-6:]:
                pu, pa = prev_u.strip(), prev_a.strip()
                if pu and pa:
                    hist_parts.append(f"<USER> {pu} <ASSISTANT> {pa} <TURN>")
        prefix_hist = (" ".join(hist_parts) + " ") if hist_parts else ""
        running_prompt = f"{prefix_hist}<USER> {clean_user} <ASSISTANT>"

        max_prompt_toks = max(512, int(self.model.cfg.max_seq_len) - min(max_new_per_turn, 1024) - 64)
        p_ids = self.tok.encode(running_prompt, add_bos=True, add_end=False)
        if len(p_ids) > max_prompt_toks:
            p_ids = [p_ids[0]] + p_ids[-(max_prompt_toks - 1) :]

        tool_traces: list[PythonToolTraceV13] = []
        raw_parts: list[str] = []
        last_ep = 1.0
        abstained = False
        cur_ids = list(p_ids)
        did_budget_nudge = False

        for turn in range(max_tool_calls + 1):
            stop_set = (END_ID, END_PYTHON_ID, END_THINK_ID) if (_budget_forcing and not did_budget_nudge and turn == 0) else (END_ID, END_PYTHON_ID)
            gen = self.model.generate(
                cur_ids,
                max_new=max_new_per_turn,
                temperature=temperature,
                repetition_penalty=repetition_penalty,
                stop_tokens=stop_set,
                n_latent=(self.n_latent if turn == 0 else 0),
                device=self.device,
            )
            if turn == 0:
                if "epistemic_logit" in gen and self.calibration:
                    last_ep = apply_epistemic_calibration_v13(float(gen["epistemic_logit"]), self.calibration)
                else:
                    last_ep = float(gen["epistemic_prob"])
            tok_ids = gen["token_ids"]
            decoded_full = self.tok.decode(tok_ids, skip_special=False).strip()

            # Optional Budget Forcing (ONLY when user explicitly turns on `think_more=True` and `</THINK>` closed too fast!)
            if _budget_forcing and (not did_budget_nudge) and tok_ids and tok_ids[-1] == END_THINK_ID:
                did_budget_nudge = True
                if len(decoded_full) < 40:
                    nudge = " Aspetta, ricontrollo C.E., segni, casi limite e verifico il risultato: "
                    raw_parts.append(self.tok.decode(tok_ids[:-1], skip_special=False).strip() + nudge)
                    cur_ids = cur_ids + tok_ids[:-1] + self.tok.encode(nudge, add_bos=False, add_end=False)
                    continue

            raw_parts.append(decoded_full)

            if ABSTAIN_ID in tok_ids or (turn == 0 and last_ep < epistemic_abstain_threshold and PYTHON_ID not in tok_ids):
                abstained = True
                thought_txt, stripped_raw = strip_think_spans_v13(decoded_full)
                clean_ans = self.tok.decode(self.tok.encode(stripped_raw, add_bos=False, add_end=False), skip_special=True).strip()
                if not clean_ans:
                    clean_ans = "Non ho informazioni affidabili per rispondere con sicurezza e preferisco non inventare."
                return SolveResultV13(clean_ans, " ".join(raw_parts), last_ep, True, tool_traces, thought=thought_txt)

            m_py = _PY_SPAN_RE.search(decoded_full)
            if m_py and len(tool_traces) < max_tool_calls and not _NON_CALC_INTENT_RE.search(clean_user):
                code = m_py.group(1).strip()
                sb = run_python_sandbox_v13(code)
                tr = PythonToolTraceV13(step=len(tool_traces) + 1, code=code, ok=sb.ok, output=sb.output, error=sb.error)
                tool_traces.append(tr)
                obs_text = sb.output if sb.ok else f"ERRORE: {sb.error}"
                obs_span = f" <OBS> {obs_text} </OBS>"
                raw_parts.append(obs_span.strip())
                cur_ids = cur_ids + tok_ids + self.tok.encode(obs_span, add_bos=False, add_end=False)
                if len(cur_ids) > max_prompt_toks:
                    cur_ids = [cur_ids[0]] + cur_ids[-(max_prompt_toks - 1) :]
                continue

            all_raw = " ".join(raw_parts)
            thought_txt, _ = strip_think_spans_v13(all_raw)
            _, stripped_turn = strip_think_spans_v13(decoded_full)
            clean_ans = self.tok.decode(self.tok.encode(stripped_turn, add_bos=False, add_end=False), skip_special=True).strip()
            has_verified_py = any(tc.ok for tc in tool_traces)
            is_uncertain = (not has_verified_py) and (epistemic_abstain_threshold <= last_ep < self_doubt_threshold)
            if is_uncertain and enable_self_doubt_recheck and (not _in_recheck) and clean_ans:
                # Active inference-time Self-Doubt pass: challenge our own draft before showing it!
                recheck_hist = list(history or []) + [(clean_user, clean_ans)]
                recheck_q = (
                    "Ricontrolla criticamente la tua risposta precedente: ci sono errori, C.E. mancanti o dati incerti? "
                    "Se era corretta confermala brevemente; se c'è un errore o non sei sicuro correggi o dillo onestamente."
                )
                rev = self.solve(
                    recheck_q,
                    history=recheck_hist,
                    max_tool_calls=max(1, max_tool_calls - len(tool_traces)),
                    max_new_per_turn=max_new_per_turn,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    epistemic_abstain_threshold=epistemic_abstain_threshold,
                    self_doubt_threshold=self_doubt_threshold,
                    enable_self_doubt_recheck=False,
                    _in_recheck=True,
                )
                rev.self_checked = True
                rev.uncertain = is_uncertain and (not any(tc.ok for tc in rev.tool_calls))
                return rev
            return SolveResultV13(clean_ans, all_raw, last_ep, abstained, tool_traces, thought=thought_txt, uncertain=is_uncertain, self_checked=_in_recheck)

        all_raw = " ".join(raw_parts)
        thought_txt, stripped_all = strip_think_spans_v13(all_raw)
        stripped_all = _OBS_SPAN_RE.sub(" ", _PY_SPAN_RE.sub(" ", stripped_all))
        final_txt = self.tok.decode(self.tok.encode(stripped_all, add_bos=False, add_end=False), skip_special=True).strip()
        return SolveResultV13(final_txt, all_raw, last_ep, abstained, tool_traces, thought=thought_txt)

    @torch.no_grad()
    def _solve_think_more(
        self,
        clean_user: str,
        history: list[tuple[str, str]] | None = None,
        max_tool_calls: int = 6,
        max_new_per_turn: int = 1536,
        repetition_penalty: float = 1.08,
        epistemic_abstain_threshold: float = 0.35,
        self_doubt_threshold: float = 0.58,
        best_of: int = 3,
    ) -> SolveResultV13:
        """Optional Test-Time Compute (`Pensa di più`): Budget Forcing + Best-of-3 verified `<PYTHON>` & majority voting!"""
        temps = [0.0] + [0.55] * max(0, best_of - 1)
        cands: list[SolveResultV13] = []
        for idx, t in enumerate(temps):
            cands.append(
                self.solve(
                    clean_user,
                    history=history,
                    max_tool_calls=max_tool_calls,
                    max_new_per_turn=max_new_per_turn,
                    temperature=t,
                    repetition_penalty=repetition_penalty,
                    epistemic_abstain_threshold=epistemic_abstain_threshold,
                    self_doubt_threshold=self_doubt_threshold,
                    enable_self_doubt_recheck=False,
                    think_more=False,
                    _in_recheck=True,
                    _budget_forcing=(idx == 0),
                )
            )

        # Signature for Bayesian Self-Consistency: prefer final verified sandbox `<OBS>` if present, else normalized answer
        sigs: list[str] = []
        log_weights: list[float] = []
        for c in cands:
            ok_obs = [tc.output.strip() for tc in c.tool_calls if tc.ok and tc.output.strip()]
            sig = ok_obs[-1] if ok_obs else re.sub(r"\s+", " ", c.answer.lower().strip())[:80]
            sigs.append(sig)
            has_ok_py = any(tc.ok for tc in c.tool_calls)
            has_err_py = any(not tc.ok for tc in c.tool_calls)
            lw = (
                (2.2 if has_ok_py else 0.0)
                - (2.0 if has_err_py else 0.0)
                + (0.4 if (c.tool_calls and not has_err_py) else 0.0)
                + (0.4 if c.thought else 0.0)
                + 1.0 * float(c.epistemic_prob)
            )
            log_weights.append(lw)

        # Posterior mass aggregation across identical answer clusters (Bayesian confidence-weighted majority vote!)
        max_lw = max(log_weights) if log_weights else 0.0
        cluster_mass: dict[str, float] = {}
        for sig, lw in zip(sigs, log_weights):
            key = sig or "__empty__"
            cluster_mass[key] = cluster_mass.get(key, 0.0) + math.exp(lw - max_lw)
        winning_sig = max(cluster_mass.items(), key=lambda kv: kv[1])[0]

        best_idx = 0
        best_lw = -1e9
        for i, (sig, lw) in enumerate(zip(sigs, log_weights)):
            key = sig or "__empty__"
            if key == winning_sig and lw > best_lw:
                best_lw = lw
                best_idx = i
        winner = cands[best_idx]
        winner.self_checked = True
        return winner
