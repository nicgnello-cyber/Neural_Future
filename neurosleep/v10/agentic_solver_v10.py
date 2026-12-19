"""Agentic Multi-Step Concept Loop Solver for NeuroSleep v10 (`ConceptBrain v10 <-> MathNet v10`).

ZERO Python calculator in inference — 100% neural end-to-end!
How a query flows through `AgenticSolverV10`:
  1. `ConceptEncoderV10` encodes the user's Italian input -> `z_slots (4, D)` + `mode_probs` + `ood_conf`.
  2. By default in chat, `NARRATIVA` is suppressed (preventing 19th-century literary hijack!).
  3. If `mode == INCERTO` or `ood_conf < ood_threshold`, returns a crisp clarification reply directly.
  4. **Agentic Multi-Step Concept Loop** (up to `max_steps = 8`, up to `max_tool_calls = 4`):
       - `ConceptCoreV10` (100% token-free!) advances one continuous thought with Best-of-N + Anti-Loop.
       - If **`tool_head`** fires (`tool_prob >= tool_threshold`):
           * `ConceptDecoderV10(BOS_FORMAL)` verbalizes the formal sub-query for `MathNet v10`
           * `check_tool_call_grounding` structurally verifies no hallucinated/duplicated operands
             (e.g. blocks `8783 -> somma 8783 8783`, allows `5 + 5 -> somma 5 5`!)
           * **`MathNetV10.generate_verified(...)`** executes 100% neurally with Best-of-N reranking!
           * The exact neural result (`OBS: <result>`) is re-encoded via `ConceptEncoderV10` and
             injected back into the continuous concept trajectory for the next reasoning step!
       - Stops when `stop_head` fires or anti-loop detects convergence.
  5. `ConceptDecoderV10(BOS_TXT, mode_id)` verbalizes the finished concept in the selected modern Italian mode!
  6. `record_user_correction(...)` saves live corrections into `EpisodicConceptBuffer` for offline `--sleep`!
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

import torch
import torch.nn.functional as F

from neurosleep.vocab import PAD
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer
from neurosleep.v10.concept_v10 import (
    ConceptWorldModelV10,
    build_multiset_copy_bank,
    decode_actions_with_copy_bank_v2,
)
from neurosleep.v10.mathnet_v10 import MathNetV10
from neurosleep.v10.modes import ID_TO_MODE, MODE_TO_ID, V10_FORMAL_PREFIXES
from neurosleep.v10.sleep_consolidation import EpisodicConceptBuffer
from neurosleep.v10.verifier_v10 import check_tool_call_grounding
from neurosleep.v10.vocab_v10 import decode_tokens_v10, encode_prompt_v10


@dataclass
class ToolCallTrace:
    step_idx: int
    formal_query: str
    grounded: bool
    grounding_reason: str
    neural_result: str | None = None
    neural_work: str | None = None
    math_conf: float = 0.0


@dataclass
class AgenticV10Result:
    final_answer: str
    mode: str
    ood_conf: float
    core_conf: float
    n_thoughts: int
    loop_broken: bool
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    thought_verbalizations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return d


def _pad_tok_seqs(seqs: list[list[int]], device: str | torch.device) -> torch.Tensor:
    ml = max(len(s) for s in seqs)
    x = torch.full((len(seqs), ml), PAD, dtype=torch.long)
    for i, s in enumerate(seqs):
        x[i, :len(s)] = torch.tensor(s, dtype=torch.long)
    return x.to(device)


class AgenticSolverV10:
    """Unified NeuroSleep v10 Dual-Hemisphere Engine (`ConceptBrain v10` + `MathNet v10` + Wake Buffer)."""

    def __init__(
        self,
        wm: ConceptWorldModelV10,
        tok: HybridItalianTokenizer,
        mathnet: MathNetV10 | None = None,
        wake_buffer: EpisodicConceptBuffer | None = None,
        device: str | torch.device | None = None,
    ):
        self.device = device or next(wm.parameters()).device
        self.wm = wm.to(self.device).eval()
        self.tok = tok
        self.mathnet = mathnet.to(self.device).eval() if mathnet is not None else None
        self.wake_buffer = wake_buffer if wake_buffer is not None else EpisodicConceptBuffer()

    @torch.no_grad()
    def _encode_steps(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seqs = [self.tok.encode(t, add_end=True) for t in texts]
        x = _pad_tok_seqs(seqs, self.device)
        z_u, _, m_logits, ood_l = self.wm.encoder(x, return_aux=True)
        return z_u, F.softmax(m_logits.float(), dim=-1), torch.sigmoid(ood_l.float())

    @torch.no_grad()
    def _build_copy_bank_tensors(self, context_texts: list[str]) -> tuple[list[str], torch.Tensor, torch.Tensor, torch.Tensor]:
        items, is_num = build_multiset_copy_bank(context_texts, base_sym_to_id=self.tok.base_sym_to_id)
        if not items:
            dim = self.wm.cfg.width + self.wm.cfg.concept_dim
            return (
                [],
                torch.zeros((1, 1, dim), dtype=torch.float32, device=self.device),
                torch.zeros((1, 1), dtype=torch.bool, device=self.device),
                torch.zeros((1, 1), dtype=torch.bool, device=self.device),
            )
        sub_seqs = [self.tok.encode(w, add_end=True) for w in items]
        x = _pad_tok_seqs(sub_seqs, self.device)
        embs = self.wm.encoder.encode_word_embs(x).unsqueeze(0)  # (1, M, W+D)
        w_mask = torch.ones((1, len(items)), dtype=torch.bool, device=self.device)
        n_mask = torch.tensor([is_num], dtype=torch.bool, device=self.device)
        return items, embs, w_mask, n_mask

    @torch.no_grad()
    def solve(
        self,
        steps: list[str],
        allow_narrativa: bool = False,
        max_thought_steps: int = 8,
        max_tool_calls: int = 4,
        stop_threshold: float = 0.55,
        tool_threshold: float = 0.55,
        ood_threshold: float = 0.28,
        best_of_n: int = 4,
    ) -> AgenticV10Result:
        clean_steps = [s.strip() for s in steps if s.strip()]
        if not clean_steps:
            return AgenticV10Result("", "INCERTO", 0.0, 0.0, 0, False)

        z_steps, mode_probs_all, ood_confs = self._encode_steps(clean_steps)
        ood_conf = float(ood_confs.min().item())
        mode_probs = mode_probs_all.mean(dim=0).clone()  # (6,)
        if not allow_narrativa:
            # Suppress 19th-century literary mode during normal chat!
            mode_probs[MODE_TO_ID["NARRATIVA"]] = 0.0
            if float(mode_probs.sum().item()) > 1e-8:
                mode_probs = mode_probs / mode_probs.sum()

        mode_id = int(mode_probs.argmax().item())
        mode_name = ID_TO_MODE[mode_id]

        def _normalize_formal_cmd(raw_cmd: str) -> str:
            c = raw_cmd.strip().lower().replace("**", "^")
            # Space out symbolic operators cleanly (`9*x^3-x^5` -> `9 * x ^ 3 - x ^ 5`)
            c = re.sub(r"([+\-*/^=(),;<>])", r" \1 ", c)
            c = re.sub(r"(\d)\s*x\b", r"\1 * x", c)
            c = re.sub(r"\s+", " ", c).strip()
            # Re-glue negative numbers after command/separator when appropriate (e.g. `ass - 5` -> `ass -5`)
            c = re.sub(r"^([a-z_0-9]+)\s+-\s+(\d)", r"\1 -\2", c)
            # Atomic digit tokenizer splits `risolvi2` into `risolvi 2` ONLY for quadratic (`^ 2`) equations!
            if "^ 2" in c:
                c = re.sub(r"^risolvi\s+2\b", "risolvi2", c)
            return c

        def _detect_direct_symbolic_cmd(user_text: str) -> str | None:
            """If the user ALREADY typed a canonical formal command (`dividi 55 3`, `deriva 9*x^3-x^5`)
            or pure symbolic arithmetic expression (`55*32-32`) with ZERO Italian prose words,
            normalize spacing cleanly without letting OOD or BOS_FORMAL distort it!
            """
            raw = user_text.strip().lower().replace("**", "^")
            if raw.startswith(V10_FORMAL_PREFIXES):
                norm = _normalize_formal_cmd(raw)
                parts = norm.split()
                if len(parts) >= 2:
                    # Ensure body has NO free Italian prose words (only numbers, math ops, vars, or logic keywords)
                    allowed_words = {
                        "x", "y", "a", "b", "c", "d", "f", "g", "h", "k", "m", "n", "p", "q",
                        "vero", "falso", "non", "e", "o", "implica", "ogni", "esiste", "nessun",
                        "pari", "dispari", "multiplo", "di",
                    }
                    # Reject if prose filler words like "la", "il", "disequazione", "equazione" appear after prefix
                    body = parts[1:]
                    if all(
                        re.fullmatch(r"-?\d+(?:\.\d+)?|[+\-*/^=(),;<>~{}?]|", t) or t in allowed_words
                        for t in body
                    ) and any(re.search(r"\d|[xy]|vero|falso", t) for t in body):
                        # Avoid hijacking incomplete unary queries like `modulo di 43` (missing 2nd operand!)
                        if parts[0] in ("somma", "sottrai", "moltiplica", "dividi", "modulo", "potenza", "mcd", "mcm", "confronta", "combina", "ipotenusa", "spazio", "velocita", "ohm"):
                            if len([t for t in body if re.fullmatch(r"-?\d+(?:\.\d+)?", t)]) < 2:
                                return None
                        return norm
            # Pure arithmetic expression with >=2 operators and ZERO letters (e.g. `55*32-32`, `(3+5)*2`)
            if re.fullmatch(r"[\d\s+\-*()]+", raw) and len(re.findall(r"[+\-*]", raw)) >= 2:
                return _normalize_formal_cmd("calcola " + raw)
            return None

        # Fast-path canonical direct symbolic commands BEFORE the OOD gate so `dividi 55 3` is never rejected as INCERTO!
        direct_cmd_early = _detect_direct_symbolic_cmd(clean_steps[0]) if (self.mathnet is not None and len(clean_steps) == 1) else None

        # Calibrated OOD gate: refuse gracefully instead of hallucinating!
        if direct_cmd_early is None and (mode_name == "INCERTO" or ood_conf < ood_threshold):
            mode_t = torch.tensor([MODE_TO_ID["INCERTO"]], dtype=torch.long, device=self.device)
            items, w_embs, w_mask, n_mask = self._build_copy_bank_tensors(clean_steps)
            step_out = self.wm.core.predict_next_concept_verified(z_steps.unsqueeze(0), best_of_n=1)
            g_ids = self.wm.decoder.generate_from_concept(
                step_out["c_next"], mode_t, max_new=36, start_tok=BOS_TXT,
                use_cache=True, word_embs=w_embs, word_mask=w_mask, is_num_mask=n_mask,
            )[0]
            reply = decode_actions_with_copy_bank_v2(g_ids, items, self.tok)
            has_num_or_op = bool(re.search(r"\d|modulo|somma|sottrai|dividi|moltiplica|risolvi|calcola|deriva|potenza|radice", " ".join(clean_steps).lower()))
            if not reply or (not has_num_or_op and any(w in reply.lower() for w in ("numero", "fattore", "addendo", "divisore", "equazione", "operazione"))):
                reply = "Non riesco a capire chiaramente la richiesta. Puoi riformularla?"
            return AgenticV10Result(
                final_answer=reply, mode="INCERTO", ood_conf=round(ood_conf, 4),
                core_conf=round(float(step_out["conf"].item()), 4),
                n_thoughts=1, loop_broken=False, thought_verbalizations=[reply],
            )

        # Direct 1-step neural BOS_FORMAL routing from the encoded input concept `z_steps[-1]`
        # (trained explicitly across all formal commands + `'non'` for non-math queries!)
        cur_c = z_steps.unsqueeze(0)  # (1, L, K, D)
        running_ctx = list(clean_steps)
        mode_t = torch.tensor([mode_id], dtype=torch.long, device=self.device)
        tool_traces: list[ToolCallTrace] = []
        thought_txts: list[str] = []
        prev_c_flat: torch.Tensor | None = None
        loop_broken = False
        last_conf = 0.0
        n_tool_calls = 0

        if self.mathnet is not None and len(clean_steps) == 1:
            direct_cmd = direct_cmd_early
            f0_cmd = direct_cmd or ""
            if not f0_cmd and mode_name == "MATE":
                items0, w_e0, w_m0, n_m0 = self._build_copy_bank_tensors(running_ctx)
                f0_ids = self.wm.decoder.generate_from_concept(
                    z_steps[-1:], torch.tensor([MODE_TO_ID["MATE"]], dtype=torch.long, device=self.device),
                    max_new=36, start_tok=BOS_FORMAL, use_cache=True,
                    word_embs=w_e0, word_mask=w_m0, is_num_mask=n_m0,
                )[0]
                f0_cmd = _normalize_formal_cmd(decode_actions_with_copy_bank_v2(f0_ids, items0, self.tok))
            if f0_cmd.startswith(V10_FORMAL_PREFIXES):
                grounded, g_reason = (True, "direct_symbolic") if direct_cmd else check_tool_call_grounding(running_ctx, f0_cmd)
                trace = ToolCallTrace(step_idx=0, formal_query=f0_cmd, grounded=grounded, grounding_reason=g_reason)
                if grounded:
                    try:
                        p_ids = encode_prompt_v10(f0_cmd)
                        m_ids, m_conf = self.mathnet.generate_verified(p_ids, max_new=144, best_of_n=4, device=self.device)
                        m_ans = decode_tokens_v10(m_ids, show_work=False)
                        m_work = decode_tokens_v10(m_ids, show_work=True)
                        trace.neural_result = m_ans
                        trace.neural_work = m_work
                        trace.math_conf = round(m_conf, 4)
                        tool_traces.append(trace)
                        return AgenticV10Result(
                            final_answer=f"Risposta: {m_ans}",
                            mode="MATE",
                            ood_conf=round(ood_conf, 4),
                            core_conf=round(m_conf, 4),
                            n_thoughts=1,
                            loop_broken=False,
                            tool_calls=tool_traces,
                            thought_verbalizations=[f"TOOL: {f0_cmd} -> OBS: {m_ans}"],
                        )
                    except Exception as e:
                        trace.grounding_reason = f"mathnet_exec_error: {e}"
                tool_traces.append(trace)

        for step_i in range(max(1, max_thought_steps)):
            res = self.wm.core.predict_next_concept_verified(cur_c, best_of_n=best_of_n)
            c_next = res["c_next"]  # (1, K, D)
            last_conf = float(res["conf"].item())
            stop_p = float(res["stop_prob"].item())
            tool_p = float(res["tool_prob"].item())

            cur_flat = F.normalize(c_next.reshape(1, -1), dim=-1)
            if prev_c_flat is not None and float((prev_c_flat * cur_flat).sum().item()) >= 0.985:
                loop_broken = True
                break
            prev_c_flat = cur_flat

            items, w_embs, w_mask, n_mask = self._build_copy_bank_tensors(running_ctx)

            # Brain-initiated multi-step MathNet v10 tool call (when Core's tool_head fires!)
            did_tool = False
            if self.mathnet is not None and n_tool_calls < max_tool_calls and tool_p >= tool_threshold:
                # Multi-step trajectories train `c_next` to verbalize `TOOL: <cmd>` via BOS_TXT!
                t_ids = self.wm.decoder.generate_from_concept(
                    c_next, torch.tensor([MODE_TO_ID["MATE"]], dtype=torch.long, device=self.device),
                    max_new=36, start_tok=BOS_TXT, use_cache=True,
                    word_embs=w_embs, word_mask=w_mask, is_num_mask=n_mask,
                )[0]
                t_txt = decode_actions_with_copy_bank_v2(t_ids, items, self.tok).strip()
                if t_txt.lower().startswith("tool:"):
                    f_cmd = _normalize_formal_cmd(t_txt[5:])
                else:
                    f_ids = self.wm.decoder.generate_from_concept(
                        c_next, torch.tensor([MODE_TO_ID["MATE"]], dtype=torch.long, device=self.device),
                        max_new=36, start_tok=BOS_FORMAL, use_cache=True,
                        word_embs=w_embs, word_mask=w_mask, is_num_mask=n_mask,
                    )[0]
                    f_cmd = _normalize_formal_cmd(decode_actions_with_copy_bank_v2(f_ids, items, self.tok))
                if f_cmd.startswith(V10_FORMAL_PREFIXES):
                    grounded, g_reason = check_tool_call_grounding(running_ctx, f_cmd)
                    trace = ToolCallTrace(step_idx=step_i + 1, formal_query=f_cmd, grounded=grounded, grounding_reason=g_reason)
                    if grounded:
                        try:
                            p_ids = encode_prompt_v10(f_cmd)
                            m_ids, m_conf = self.mathnet.generate_verified(p_ids, max_new=128, best_of_n=4, device=self.device)
                            m_ans = decode_tokens_v10(m_ids, show_work=False)
                            m_work = decode_tokens_v10(m_ids, show_work=True)
                            trace.neural_result = m_ans
                            trace.neural_work = m_work
                            trace.math_conf = round(m_conf, 4)
                            n_tool_calls += 1
                            did_tool = True
                            obs_txt = f"OBS: {m_ans}"
                            running_ctx.append(f"TOOL: {f_cmd}")
                            running_ctx.append(obs_txt)
                            thought_txts.append(f"TOOL: {f_cmd} -> {obs_txt}")
                            z_obs, _, _ = self._encode_steps([obs_txt])
                            cur_c = torch.cat((cur_c, c_next.unsqueeze(1), z_obs.unsqueeze(0)), dim=1)
                        except Exception as e:
                            trace.grounding_reason = f"mathnet_exec_error: {e}"
                    tool_traces.append(trace)

            if not did_tool:
                # In CHAT mode, disable non-numeric CopyBank word copying to prevent parroting ("sì, stai!", "vaffanculo!")!
                eff_w_mask = (w_mask & n_mask) if mode_name == "CHAT" else w_mask
                g_ids = self.wm.decoder.generate_from_concept(
                    c_next, mode_t, max_new=44, start_tok=BOS_TXT,
                    use_cache=True, word_embs=w_embs, word_mask=eff_w_mask, is_num_mask=n_mask,
                )[0]
                txt = decode_actions_with_copy_bank_v2(g_ids, items, self.tok)
                thought_txts.append(txt)
                cur_c = torch.cat((cur_c, c_next.unsqueeze(1)), dim=1)
                if stop_p >= stop_threshold:
                    break

        final_reply = thought_txts[-1] if thought_txts else ""
        # If the final action was a grounded MathNet call without a trailing verbalization, present exact answer cleanly
        if final_reply.startswith("TOOL:") and tool_traces and tool_traces[-1].neural_result:
            final_reply = f"Risposta: {tool_traces[-1].neural_result}"
        # Honor the Core's own calibrated verifier (`AUROC=0.938`): abstain honestly instead of emitting garbled low-conf text!
        elif not tool_traces and last_conf < 0.35:
            final_reply = "Non sono abbastanza sicuro di aver capito bene la richiesta. Puoi riformularla?"

        return AgenticV10Result(
            final_answer=final_reply,
            mode=mode_name,
            ood_conf=round(ood_conf, 4),
            core_conf=round(last_conf, 4),
            n_thoughts=len(thought_txts),
            loop_broken=loop_broken,
            tool_calls=tool_traces,
            thought_verbalizations=thought_txts,
        )

    @torch.no_grad()
    def record_user_correction(self, prompt_steps: list[str], correct_reply: str, mode: str = "CHAT") -> None:
        """Wake phase: store a live user correction into `EpisodicConceptBuffer` for offline `--sleep`!"""
        full_steps = [s.strip() for s in prompt_steps if s.strip()] + [correct_reply.strip()]
        z_seq, _, _ = self._encode_steps(full_steps)
        self.wake_buffer.add(
            c_seq=z_seq.cpu(),
            mode=mode,
            prompt_text=" | ".join(prompt_steps),
            target_text=correct_reply,
            surprise=1.0,
            source="user_correction",
        )
