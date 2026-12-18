"""Dual-Stream Neural Solver for NeuroSleep v9.4: Multi-Slot Concept Brain + Pretrained v7/v8 MathNet Co-Processor.

Architecture (ZERO Python calculator during inference — 100% neural!):
  Stream 1 — Multi-Slot Concept Brain (`v9.4`):
    - `ConceptEncoder E_theta`: Italian text -> K=3 orthogonal role-specialized concept slots `(K, D)`
    - `PredictiveConceptCore W_theta` (100% TOKEN-FREE): thinks purely in continuous concept space
    - `ConceptDecoder D_theta`:
        * `BOS_TXT` mode: verbalizes finished concepts via Slot-Selective Whole-Word Copy Bank
        * `BOS_FORMAL` mode: autonomously translates FREE Italian math/algebra prose into canonical
          formal commands (`somma`, `sottrai`, `moltiplica`, `dividi`, `confronta`, `risolvi`), or `"non"`
          when no precision co-processor is needed!
  Stream 2 — Precision Co-Processor (`v7` 100% Dense Shift-Pointer `8.06M` or `v8` Stage 5 `13.89M`):
    - Executed strictly via neural `generate()` (ZERO Python arithmetic!) up to 20 digits / 62 formal tasks!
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
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer
from neurosleep.v9.train_v9 import (
    _FORMAL_MATH_PREFIXES,
    _ans_match_strict,
    _encode_texts_batched,
    _make_word_bank_tensors,
    _norm_text,
    _premise_prefix_steps,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_V95_CKPT = PROJECT_ROOT / "runs" / "v9_concept_wm" / "seed-1_v95" / "world_model.pt"
_V95_DATA = PROJECT_ROOT / "data_v95_real"
DEFAULT_V9_CKPT = _V95_CKPT if _V95_CKPT.exists() else (PROJECT_ROOT / "runs" / "v9_concept_wm" / "seed-1_v94" / "world_model.pt")
DEFAULT_V9_DATA = _V95_DATA if _V95_DATA.exists() else (PROJECT_ROOT / "data_v9")
DEFAULT_MATH_CKPT = PROJECT_ROOT / "runs" / "v7_compositional" / "seed-1" / "stage5_unified_all62" / "model.pt"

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


_STRICT_BINARY_FULL_RE = re.compile(
    r"^(?:somma|sottrai|moltiplica|dividi|confronta|mcd|mcm)\s+-?\d+\s+-?\d+$",
    re.IGNORECASE,
)
_BINARY_PREFIXES = ("somma ", "sottrai ", "moltiplica ", "dividi ", "confronta ", "mcd ", "mcm ")


def _is_valid_v7_prompt(cmd_str: str) -> bool:
    """Return True iff `cmd_str` is strictly tokenizable by v7/v8's formal vocabulary."""
    try:
        encode_prompt(cmd_str)
        return True
    except Exception:
        return False


def extract_clean_formal_prompt(texts: list[str]) -> str | None:
    """Extract a clean formal math/algebra prompt (NEVER including any precomputed answer!)."""
    for s in reversed(texts):
        low = re.sub(r"\s+", " ", s.strip().lower().rstrip(".?!"))
        if low.startswith(_BINARY_PREFIXES):
            head = low.split("=")[0].strip()
            if _STRICT_BINARY_FULL_RE.match(head):
                return head
            continue
        if low.startswith(_DIRECT_FORMAL_PREFIXES):
            if not low.startswith(("risolvi ", "sistema ", "disequazione ")):
                low = low.split("=")[0].strip()
            if _is_valid_v7_prompt(low):
                return low

    for s in texts:
        m = _RISOLVI_RE.search(s)
        if m is not None:
            cand = re.sub(r"\s+", " ", m.group(1).strip().lower().rstrip("."))
            if _is_valid_v7_prompt(cand):
                return cand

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
    formal_source: str | None
    coprocessor_final: str | None
    coprocessor_work: str | None
    concept_conf: float
    core_cycles: int
    thought_steps: int
    thought_verbalizations: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DualStreamWorldModel:
    """Unified NeuroSleep v9.4 Dual-Stream Engine: Multi-Slot Concept Brain + Pretrained v7/v8 Co-Processor."""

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
    def translate_prose_to_formal(self, text: str) -> str | None:
        """100% neural `E_theta -> D_theta(BOS_FORMAL)` translation from FREE Italian prose to a v7/v8 command!"""
        z = _encode_texts_batched(self.wm.encoder, self.tok, [text], self.device).to(self.device)
        b_list, w_embs, w_mask = _make_word_bank_tensors(
            self.wm.encoder, self.tok, [[text]], self.device, word_cache=self._word_cache,
        )
        g_ids = self.wm.decoder.generate_from_concept(
            z, max_new=24, use_cache=True, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_FORMAL,
        )[0]
        pred = _norm_text(decode_actions_with_word_bank(g_ids, b_list[0], self.tok))
        if pred.startswith(_FORMAL_MATH_PREFIXES):
            return extract_clean_formal_prompt([pred])
        return None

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
        allow_neural_formal_translation: bool = True,
    ) -> DualStreamResult:
        """Solve an Italian (or free-prose math/algebra) problem using Stream 1 (Concept Brain) + Stream 2 (v7/v8)."""
        clean_steps = [s.strip() for s in steps if s.strip()]
        if not clean_steps:
            return DualStreamResult("", "", False, None, None, None, None, 0.0, 0, 0, [])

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
                z_t, max_new=40, use_cache=True, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_TXT,
            )[0]
            txt = decode_actions_with_word_bank(g_ids, bwords, self.tok) if use_copy_bank else self.tok.decode(g_ids)
            thought_txts.append(txt)
        concept_reply = thought_txts[-1]

        # Stream 2: Neural Precision Co-Processor (v7/v8) — triggered by explicit formal command OR BOS_FORMAL translation!
        used_coproc = False
        coproc_final: str | None = None
        coproc_work: str | None = None
        formal_query: str | None = None
        formal_source: str | None = None
        final_answer = concept_reply

        if use_coprocessor and self.math_model is not None:
            fq: str | None = None
            # Priority 1: explicit formal command already present in the input steps (e.g. "somma 2 2" or "risolvi ...")
            if allow_context_formal:
                fq = extract_clean_formal_prompt(clean_steps)
                if fq is not None:
                    formal_source = "formal_in_input"

            # Priority 2: 100% NEURAL free-prose/infix -> formal translation (`BOS_FORMAL`) BEFORE trusting thought_txts!
            # Prevents a hallucinated thought like "risolvi valeria * x + 2 = 2" from overriding "somma 2 2"!
            if fq is None and allow_neural_formal_translation:
                joined = " ".join(clean_steps)
                fq = self.translate_prose_to_formal(joined)
                if fq is None and len(clean_steps) > 1:
                    for st in clean_steps:
                        fq = self.translate_prose_to_formal(st)
                        if fq is not None:
                            break
                if fq is not None:
                    formal_source = "neural_bos_formal"

            # Priority 3: fallback to a clean formal command produced inside Core's thought verbalizations
            if fq is None:
                fq_th = extract_clean_formal_prompt(thought_txts)
                if fq_th is not None:
                    fq = fq_th
                    formal_source = "formal_in_thought"

            if fq is not None:
                try:
                    coproc_final, coproc_work = self._run_math_coprocessor(fq)
                    if coproc_final:
                        used_coproc = True
                        formal_query = fq
                        final_answer = f"risposta: {coproc_final}"
                except Exception:
                    formal_source = None

        return DualStreamResult(
            final_answer=final_answer,
            concept_reply=concept_reply,
            used_coprocessor=used_coproc,
            formal_query=formal_query,
            formal_source=formal_source,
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
    """Strict held-out evaluation of Dual-Stream (chains_test + human_ood + ZERO-HINT FREE-PROSE MATH/ALGEBRA!)."""
    t0 = time.perf_counter()
    te_chains = load_jsonl(Path(data_dir) / "chains_test.jsonl")[:max_test]
    te_clusters = load_jsonl(Path(data_dir) / "equivalence_test.jsonl")
    hum_path = Path(data_dir) / "human_ood.jsonl"
    hum_chains = [r for r in load_jsonl(hum_path) if len(r.get("steps", [])) >= 2] if hum_path.exists() else []

    # 1. Held-out TEST chains (1-step + Autonomous premise-only)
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
                formal_source=r1.formal_source,
                expected=ch["steps"][-1],
                predicted=r1.final_answer,
                concept_only=r1.concept_reply,
                predicted_auto=ra.final_answer,
            ))

    # 2. Handwritten HUMAN_OOD (chains + ZERO-HINT FREE-PROSE math/algebra!)
    hum_hits, hum_auto_hits, hum_tot = 0, 0, 0
    hum_samples: list[dict[str, Any]] = []
    hum_fp_hits, hum_fp_tot = 0, 0
    hum_fp_samples: list[dict[str, Any]] = []
    for ch in hum_chains:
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
            thoughts=ra.thought_steps,
        ))
        # ZERO-HINT FREE-PROSE test on human_ood arith_prose & algebra_prose: feed ONLY views[0] (pure Italian!)
        if ch.get("domain") in ("arith_prose", "algebra_prose") and ch.get("views"):
            prose_only = ch["views"][0]
            rfp = solver.solve(
                [prose_only], autonomous=False, use_coprocessor=True,
                allow_context_formal=False, allow_neural_formal_translation=True,
            )
            ok_fp = _ans_match_strict(rfp.final_answer, ch["answer"])
            hum_fp_tot += 1
            hum_fp_hits += int(ok_fp)
            hum_fp_samples.append(dict(
                id=ch.get("id", ""),
                prose=prose_only,
                neural_formal=rfp.formal_query,
                expected=ch["answer"],
                predicted=rfp.final_answer,
                ok=ok_fp,
            ))

    # 3. Held-out ZERO-HINT FREE-PROSE Math & Algebra Test (`equivalence_test.jsonl`, unseen prose + unseen numbers!)
    fp_math_items = [
        c for c in te_clusters
        if c.get("formal", "").strip().lower().startswith(_FORMAL_MATH_PREFIXES)
    ][:80]
    fp_hits, fp_tot = 0, 0
    fp_samples: list[dict[str, Any]] = []
    for idx, c in enumerate(fp_math_items):
        p_views = [v for v in c["views"] if not v.strip().lower().startswith(_FORMAL_MATH_PREFIXES)]
        if not p_views:
            continue
        prose = p_views[0]
        rfp = solver.solve(
            [prose], autonomous=False, use_coprocessor=True,
            allow_context_formal=False, allow_neural_formal_translation=True,
        )
        ok_fp = _ans_match_strict(rfp.final_answer, c["answer"])
        fp_tot += 1
        fp_hits += int(ok_fp)
        if idx < 12:
            fp_samples.append(dict(
                domain=c["domain"],
                prose=prose,
                expected_formal=c["formal"],
                neural_formal=rfp.formal_query,
                expected_ans=c["answer"],
                predicted=rfp.final_answer,
                ok=ok_fp,
            ))

    acc_1s = round(hits_1s / max(tot, 1), 4)
    acc_auto = round(hits_auto / max(tot, 1), 4)
    hum_acc = round(hum_hits / max(hum_tot, 1), 4)
    hum_auto_acc = round(hum_auto_hits / max(hum_tot, 1), 4)
    fp_acc = round(fp_hits / max(fp_tot, 1), 4) if fp_tot > 0 else 0.0
    hum_fp_acc = round(hum_fp_hits / max(hum_fp_tot, 1), 4) if hum_fp_tot > 0 else 0.0
    dom_1s = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(by_dom_1s.items())}
    dom_auto = {d: round(sum(v) / max(len(v), 1), 4) for d, v in sorted(by_dom_auto.items())}

    report = dict(
        mode="dual_stream_v94_plus_mathnet",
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
        free_prose_test_math_acc=fp_acc,
        free_prose_test_n=fp_tot,
        free_prose_human_math_acc=hum_fp_acc,
        free_prose_human_n=hum_fp_tot,
        eval_seconds=round(time.perf_counter() - t0, 1),
        samples=samples,
        human_samples=hum_samples,
        free_prose_samples=fp_samples,
        free_prose_human_samples=hum_fp_samples,
    )
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report
