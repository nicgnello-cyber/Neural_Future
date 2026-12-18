"""Dual-Stream Neural Solver for NeuroSleep v9: Concept World Model + Pretrained v7/v8 MathNet Co-Processor.

Architecture (ZERO Python calculator during inference — 100% neural!):
  Stream 1 — Concept Brain (`v9.2`):
    - `ConceptEncoder E_theta`: Italian text / premises -> continuous concept vectors in R^256
    - `PredictiveConceptCore W_theta` (100% TOKEN-FREE): thinks purely in continuous concept space
      with `DifferentiableSlotMemory`, `SparseMoEFFN`, Rectified Flow + Direct JEPA, Verify & Stop heads
    - `ConceptDecoder D_theta`: verbalizes finished concepts via 4 Concept Slots + Unordered Copy Bank
  Stream 2 — Precision Co-Processor (`v7` 100% Dense Shift-Pointer `8.06M` or `v8` Stage 5 `13.89M`):
    - Executed ONLY via neural `generate()` (ZERO Python arithmetic!) whenever a formal math/algebra
      operation (`somma`, `sottrai`, `moltiplica`, `dividi`, `risolvi`, `mcd`, `frazione`, `sistema`, ...)
      needs exact arbitrary-length digit-by-digit computation (up to 20 digits, 62 formal tasks!).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from neurosleep.models import MathNet, generate
from neurosleep.tasks import TaskConfig
from neurosleep.train import load_checkpoint
from neurosleep.vocab import decode_tokens, encode_prompt
from neurosleep.v9.dataset import load_jsonl
from neurosleep.v9.model import (
    ConceptConfig,
    ConceptWorldModel,
    decode_actions_with_word_bank,
)
from neurosleep.v9.tokenizer import HybridItalianTokenizer
from neurosleep.v9.train_v9 import (
    _ans_match_strict,
    _encode_texts_batched,
    _make_word_bank_tensors,
    _premise_prefix_steps,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_V9_CKPT = PROJECT_ROOT / "runs" / "v9_concept_wm" / "seed-1_v93" / "world_model.pt"
DEFAULT_V9_DATA = PROJECT_ROOT / "data_v9"
# Lesson from v8: v7 Stage 5 is 100% DENSE Shift-Pointers (best 20-digit precision co-processor!)
DEFAULT_MATH_CKPT = PROJECT_ROOT / "runs" / "v7_compositional" / "seed-1" / "stage5_unified_all62" / "model.pt"

# Extract formal commands WITHOUT any precomputed "= <ans>" for arith ops!
# Priority: full equations (`risolvi`) take precedence over intermediate `dividi`/`somma` helpers!
_RISOLVI_RE = re.compile(
    r"(risolvi\s+[^\n.|;?!]+?=\s*-?\d+(?:\s*[+-]\s*\d+\s*\*\s*x|\s*[+-]\s*\d+)?)",
    re.IGNORECASE,
)
_BINARY_OP_RE = re.compile(
    r"((?:somma|sottrai|moltiplica|dividi|confronta|mcd|mcm)\s+-?\d+\s+-?\d+)",
    re.IGNORECASE,
)
_DIRECT_FORMAL_PREFIXES = (
    "somma ", "sottrai ", "moltiplica ", "dividi ", "confronta ", "risolvi ", "valuta ",
    "mcd ", "mcm ", "logica ", "deduci ", "sillogismo ", "ordina ", "frazione ", "decimale ",
    "potenza ", "radice ", "modulo ", "calcola ", "disequazione ", "sistema ", "soddisfa ",
    "tautologia ", "quantifica ", "filtra ", "primo ", "fattorizza ", "sequenza ", "base8 ",
)


def extract_clean_formal_prompt(texts: list[str]) -> str | None:
    """Extract a clean formal math/algebra prompt (NEVER including any precomputed answer!)."""
    # 1. If user typed a direct v7/v8 formal command as the sole/last input, use it directly
    for s in reversed(texts):
        low = s.strip().lower().rstrip(".?!")
        if low.startswith(_DIRECT_FORMAL_PREFIXES):
            # Strip trailing "= <result>" for binary ops if present (keep "=" inside "risolvi ... = ...")
            if not low.startswith(("risolvi ", "sistema ", "disequazione ")):
                low = low.split("=")[0].strip()
            return re.sub(r"\s+", " ", low)

    # 2. Prefer full algebraic equation (`risolvi a * x ± b = c`) over intermediate helper steps!
    for s in texts:
        m = _RISOLVI_RE.search(s)
        if m is not None:
            return re.sub(r"\s+", " ", m.group(1).strip().lower().rstrip("."))

    # 3. Otherwise grab the latest binary arithmetic operation (WITHOUT its "= <result>")
    for s in reversed(texts):
        m = _BINARY_OP_RE.search(s)
        if m is not None:
            return re.sub(r"\s+", " ", m.group(1).strip().lower())

    return None


@dataclass
class DualStreamResult:
    final_answer: str
    concept_reply: str
    used_coprocessor: bool
    formal_query: str | None
    coprocessor_final: str | None
    coprocessor_work: str | None
    concept_conf: float
    core_cycles: int
    thought_steps: int
    thought_verbalizations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DualStreamWorldModel:
    """Unified NeuroSleep Dual-Stream Engine: v9 Concept Brain (100% token-free) + v7/v8 Dense Precision Co-Processor."""

    def __init__(
        self,
        v9_ckpt: Path = DEFAULT_V9_CKPT,
        data_dir: Path = DEFAULT_V9_DATA,
        math_ckpt: Path | None = DEFAULT_MATH_CKPT,
        device: str | None = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = HybridItalianTokenizer.load(Path(data_dir) / "tokenizer.json")

        payload = torch.load(v9_ckpt, map_location="cpu", weights_only=False)
        self.cfg = ConceptConfig(**payload["cfg"])
        self.wm = ConceptWorldModel(self.cfg).to(self.device).eval().requires_grad_(False)
        self.wm.load_state_dict(payload["world_model"])
        self._word_cache: dict[str, torch.Tensor] = {}

        self.math_model: MathNet | None = None
        self.math_task_cfg: TaskConfig | None = None
        self.math_ckpt_path: str | None = None
        if math_ckpt is not None and Path(math_ckpt).exists():
            self.math_model, _, self.math_task_cfg = load_checkpoint(Path(math_ckpt), device=self.device)
            self.math_model.eval().requires_grad_(False)
            self.math_ckpt_path = str(math_ckpt)

    @torch.no_grad()
    def _run_math_coprocessor(self, formal_prompt: str) -> tuple[str, str]:
        """Execute a formal command 100% neurally via pretrained v7/v8 MathNet (ZERO Python math!)."""
        assert self.math_model is not None and self.math_task_cfg is not None
        q = encode_prompt(formal_prompt)
        cmd = formal_prompt.strip().lower().split()[0]
        if cmd in ("risolvi", "valuta", "deduci", "ordina", "mcd", "logica", "sillogismo",
                   "decimale", "frazione", "sistema", "disequazione", "soddisfa", "tautologia",
                   "quantifica", "filtra", "mcm", "primo", "fattorizza", "sequenza"):
            max_new = max(220, len(q) * 7 + 48)
        else:
            mult = 8 if cmd in ("moltiplica", "dividi") else 6
            max_new = max(96 if cmd in ("moltiplica", "dividi") else 64, len(q) * mult + 40)
        toks = generate(self.math_model, [q], self.device, max_new=max_new)[0]
        final_str = decode_tokens(toks, show_work=False).strip()
        work_str = decode_tokens(toks, show_work=True).strip()
        # Clean formatting for exact division ("16 , 0" -> "16" when remainder is exact zero)
        if cmd == "dividi" and final_str.endswith(", 0"):
            final_str = final_str[:-3].strip()
        return final_str, work_str

    @torch.no_grad()
    def solve(
        self,
        steps: list[str],
        autonomous: bool = True,
        max_thought_steps: int = 4,
        stop_threshold: float = 0.55,
        use_coprocessor: bool = True,
        use_copy_bank: bool = True,
        allow_context_formal: bool = True,
    ) -> DualStreamResult:
        """Solve an Italian (or mixed Italian + formal) problem using Stream 1 (Concept Brain) + Stream 2 (v7/v8)."""
        clean_steps = [s.strip() for s in steps if s.strip()]
        if not clean_steps:
            return DualStreamResult("", "", False, None, None, None, 0.0, 0, 0, [])

        # Stream 1: Ears (E_theta) -> 100% Token-Free Brain (W_theta) -> Mouth (D_theta)
        c_steps = _encode_texts_batched(self.wm.encoder, self.tok, clean_steps, self.device).unsqueeze(0).to(self.device)
        if autonomous:
            c_hat, conf_t, cyc, n_th, trace = self.wm.core.think_until_answer(
                c_steps, max_thought_steps=max_thought_steps, stop_threshold=stop_threshold,
                n_flow_steps=8, deterministic=True,
            )
        else:
            c_hat, conf_t, cyc = self.wm.core.predict_next_concept(c_steps, n_flow_steps=8, deterministic=True)
            n_th = 1
            trace = [c_hat]

        if use_copy_bank:
            b_list, w_embs, w_mask = _make_word_bank_tensors(
                self.wm.encoder, self.tok, [clean_steps], self.device, word_cache=self._word_cache,
            )
            bwords = b_list[0]
        else:
            bwords = []
            w_embs = w_mask = None

        thought_txts: list[str] = []
        for z_t in trace:
            g_ids = self.wm.decoder.generate_from_concept(
                z_t, max_new=40, use_cache=True, word_embs=w_embs, word_mask=w_mask,
            )[0]
            txt = decode_actions_with_word_bank(g_ids, bwords, self.tok) if use_copy_bank else self.tok.decode(g_ids)
            thought_txts.append(txt)
        concept_reply = thought_txts[-1]

        # Stream 2: Neural Precision Co-Processor (v7/v8) for exact formal computations
        used_coproc = False
        coproc_final: str | None = None
        coproc_work: str | None = None
        formal_query: str | None = None
        final_answer = concept_reply

        if use_coprocessor and self.math_model is not None:
            search_pool = list(thought_txts)
            if allow_context_formal:
                search_pool = clean_steps + search_pool
            fq = extract_clean_formal_prompt(search_pool)
            if fq is not None:
                try:
                    coproc_final, coproc_work = self._run_math_coprocessor(fq)
                    if coproc_final:
                        used_coproc = True
                        formal_query = fq
                        final_answer = f"risposta: {coproc_final}"
                except Exception:
                    # Unknown token or unsupported syntax -> fall back cleanly to Concept Brain reply
                    pass

        return DualStreamResult(
            final_answer=final_answer,
            concept_reply=concept_reply,
            used_coprocessor=used_coproc,
            formal_query=formal_query,
            coprocessor_final=coproc_final,
            coprocessor_work=coproc_work,
            concept_conf=round(float(conf_t.item()), 4),
            core_cycles=int(cyc),
            thought_steps=int(n_th),
            thought_verbalizations=thought_txts,
        )


def evaluate_dual_stream(
    solver: DualStreamWorldModel,
    data_dir: Path = DEFAULT_V9_DATA,
    max_test: int = 120,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Strict held-out evaluation of Dual-Stream (v9.2 Concept Brain + pretrained v7/v8 Neural Co-Processor)."""
    t0 = time.perf_counter()
    te_chains = load_jsonl(Path(data_dir) / "chains_test.jsonl")[:max_test]
    hum_path = Path(data_dir) / "human_ood.jsonl"
    hum_chains = [r for r in load_jsonl(hum_path) if len(r.get("steps", [])) >= 2] if hum_path.exists() else []

    # 1. Held-out TEST (1-step E2E + Dual-Stream) AND Autonomous Premise-Only Multi-Step Dual-Stream!
    hits_1s, hits_auto, tot = 0, 0, 0
    by_dom_1s: dict[str, list[int]] = {}
    by_dom_auto: dict[str, list[int]] = {}
    coproc_used_1s = 0
    samples: list[dict[str, Any]] = []

    for idx, ch in enumerate(te_chains):
        dom = ch["domain"]
        r1 = solver.solve(ch["steps"][:-1], autonomous=False, use_coprocessor=True)
        prem = _premise_prefix_steps(ch)
        ra = solver.solve(prem, autonomous=True, max_thought_steps=4, use_coprocessor=True)
        ok1 = _ans_match_strict(r1.final_answer, ch["answer"])
        oka = _ans_match_strict(ra.final_answer, ch["answer"])
        tot += 1
        hits_1s += int(ok1)
        hits_auto += int(oka)
        coproc_used_1s += int(r1.used_coprocessor)
        by_dom_1s.setdefault(dom, []).append(int(ok1))
        by_dom_auto.setdefault(dom, []).append(int(oka))
        if idx < 18:
            samples.append(dict(
                domain=dom,
                ok=ok1,
                ok_auto=oka,
                used_coproc=r1.used_coprocessor,
                formal_query=r1.formal_query,
                expected=ch["steps"][-1],
                predicted=r1.final_answer,
                concept_only=r1.concept_reply,
                predicted_auto=ra.final_answer,
                coproc_work=r1.coprocessor_work,
            ))

    # 2. Handwritten HUMAN_OOD (15 zero-leakage cases)
    hum_hits, hum_auto_hits, hum_tot = 0, 0, 0
    hum_samples: list[dict[str, Any]] = []
    for ch in hum_chains:
        # Note: for human_ood, feed ONLY ch["steps"][:-1] (NOT ch["views"]!) so zero extra hints are leaked!
        r1 = solver.solve(ch["steps"][:-1], autonomous=False, use_coprocessor=True)
        ra = solver.solve(ch["steps"][:-1], autonomous=True, max_thought_steps=4, use_coprocessor=True)
        ok1 = _ans_match_strict(r1.final_answer, ch["answer"])
        oka = _ans_match_strict(ra.final_answer, ch["answer"])
        hum_tot += 1
        hum_hits += int(ok1)
        hum_auto_hits += int(oka)
        hum_samples.append(dict(
            id=ch.get("id", ""),
            domain=ch.get("domain", ""),
            ok=ok1,
            ok_auto=oka,
            used_coproc=ra.used_coprocessor,
            formal_query=ra.formal_query,
            expected=ch["steps"][-1],
            predicted_1step=r1.final_answer,
            predicted_auto=ra.final_answer,
            concept_only_auto=ra.concept_reply,
            thoughts=ra.thought_steps,
        ))

    acc_1s = round(hits_1s / max(tot, 1), 4)
    acc_auto = round(hits_auto / max(tot, 1), 4)
    hum_acc = round(hum_hits / max(hum_tot, 1), 4)
    hum_auto_acc = round(hum_auto_hits / max(hum_tot, 1), 4)
    dom_1s = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(by_dom_1s.items())}
    dom_auto = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(by_dom_auto.items())}

    report = dict(
        mode="dual_stream_v9_plus_mathnet",
        math_ckpt=solver.math_ckpt_path,
        n_test=tot,
        e2e_dual_stream_test_acc=acc_1s,
        e2e_dual_stream_by_domain=dom_1s,
        e2e_dual_stream_auto_test_acc=acc_auto,
        e2e_dual_stream_auto_by_domain=dom_auto,
        coprocessor_calls_test=coproc_used_1s,
        n_human=hum_tot,
        e2e_dual_stream_human_1step_acc=hum_acc,
        e2e_dual_stream_human_auto_acc=hum_auto_acc,
        eval_seconds=round(time.perf_counter() - t0, 1),
        samples=samples,
        human_samples=hum_samples,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
