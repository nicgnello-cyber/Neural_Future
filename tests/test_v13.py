"""Comprehensive Verification Suite for NeuroSleep v13-TIR (~730M Unified LLM + Safe Python/SymPy Sandbox)."""
from __future__ import annotations

import random
import re

import numpy as np
import torch

from neurosleep.v13.agentic_v13 import AgenticSolverV13, SolveResultV13, strip_think_spans_v13
from neurosleep.v13.cloud_corpus_v13 import build_cloud_corpus_v13, format_v13_pretrain_batch
from neurosleep.v13.corpus_v13 import (
    build_curated_pretrain_docs_v13,
    build_stratified_sft_v13,
    save_jsonl_v13,
)
from neurosleep.v13.eval_v13 import run_eval_v13
from neurosleep.v13.llm_v13 import (
    Int8LinearV13,
    LLM_PRESETS_V13,
    LLMConfigV13,
    NeuroSleepLLMv13,
    quantize_model_int8_v13,
)
from neurosleep.v13.math_logic_pack_v13 import (
    build_curated_advanced_math_logic_docs_v13,
    sample_advanced_logic_and_proofs_v13,
    sample_advanced_tir_math_v13,
    sample_deep_reasoning_sft_v13,
    sample_multiturn_math_python_sft_v13,
    sample_self_doubt_sft_v13,
)
from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13, validate_sandbox_ast_v13
from neurosleep.v13.stats_corpus_v13 import (
    DSIRImportanceResamplerV13,
    GoldilocksEntropyFilterV13,
    MinHashDeduplicatorV13,
    apply_epistemic_calibration_v13,
    calibrate_epistemic_conformal_v13,
)
from neurosleep.v13.structural_parse_v13 import (
    analyze_knowledge_doc_v13,
    analyze_math_doc_v13,
    analyze_python_deep_v13,
)
from neurosleep.v13.synergy_v13 import (
    build_curated_synergy_pretrain_docs_v13,
    sample_synergy_sft_v13,
)
from neurosleep.v13.tir_math_v13 import (
    _sample_tir_ce_equations_ineq_sft,
    _sample_tir_multistep_sft,
    _sample_tir_self_correction_sft,
    build_curated_sympy_pretrain_docs_v13,
    build_dpo_pairs_v13,
    sample_conceptual_math_proof_sft_v13,
    sample_tir_math_sft_v13,
)
from neurosleep.v13.tokenizer_v13 import (
    END_ID,
    END_PYTHON_ID,
    END_THINK_ID,
    PYTHON_ID,
    THINK_ID,
    TokenizerV13,
)
from neurosleep.v13.train_v13 import (
    ModelEMAV13,
    _sample_grpo_verifiable_task_v13,
    _score_grpo_rollout_v13,
    train_dpo_v13,
    train_grpo_v13,
    train_pretrain_v13,
    train_sft_v13,
)


def test_tokenizer_v13_atomic_symbols_and_protocol() -> None:
    tok = TokenizerV13.train_from_iterator(
        [
            "conta i simboli: +++++++++++",
            "risolvi 774*978 e x^2-1=0",
            "<THINK> ragiono </THINK> <PYTHON> solve(Eq(x**2 - 1, 0), x) </PYTHON> <OBS> [-1, 1] </OBS>",
        ],
        vocab_size=512,
        min_frequency=1,
    )
    assert len(tok.encode("+++++++++++")) == 11
    assert len(tok.encode("774+978")) == 7
    ids = tok.encode("<THINK> ok </THINK> <PYTHON> 1+1 </PYTHON>")
    assert THINK_ID in ids and END_THINK_ID in ids and PYTHON_ID in ids and END_PYTHON_ID in ids


def test_python_sandbox_v13_security_and_exact_sympy_math() -> None:
    # 1. Security: MUST block imports, file IO, dunder traversal, eval/exec, and exponent DoS!
    for bad in (
        "import os; os.system('echo hi')",
        "__import__('os').listdir('.')",
        "open('secret.txt').read()",
        "().__class__.__base__.__subclasses__()",
        "eval('1+1')",
        "10 ** 1000000",
    ):
        ok, _reason, _ = validate_sandbox_ast_v13(bad)
        assert not ok, f"Sandbox failed to reject dangerous code: {bad}"
        res = run_python_sandbox_v13(bad)
        assert not res.ok

    # 3. Unbounded `while` loops MUST be blocked statically by AST (zero zombie threads / GIL starvation)!
    t_res = run_python_sandbox_v13("x_i = 0\nwhile True:\n    x_i += 1", timeout_s=0.15)
    assert (not t_res.ok) and "forbidden_node:While" in t_res.error

    # 2. Exact mathematical accuracy (100.00% on every single v11 failure case!)
    assert run_python_sandbox_v13("774 * 978").output == "756972"
    assert run_python_sandbox_v13("3 + 3 * 34 - 5").output == "100"
    assert run_python_sandbox_v13("solve(Eq(x**2 - 1, 0), x)").output == "[-1, 1]"
    assert run_python_sandbox_v13("diff(ln(x), x)").output == "1/x"
    assert run_python_sandbox_v13("simplify(sqrt(12))").output == "2*sqrt(3)"
    assert run_python_sandbox_v13("len('+++++++++++')").output == "11"
    ineq = run_python_sandbox_v13("reduce_inequalities(x**2 > 4, x)")
    assert ineq.ok and "-2" in ineq.output and "2" in ineq.output
    cub = run_python_sandbox_v13("round(float(N(solve(Eq(x**3 + 11, 23), x)[0])), 4)")
    assert cub.ok and cub.output == "2.2894"


def test_llm_v13_doc_isolation_kv_cache_and_coconut_latent() -> None:
    torch.manual_seed(13)
    cfg = LLMConfigV13(vocab_size=256, width=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=128)
    model = NeuroSleepLLMv13(cfg).eval()

    # 1. Document-boundary `<END>` isolation: changing doc 1 MUST NOT alter doc 2 logits!
    seq_a = torch.tensor([[30, 31, 32, END_ID, 40, 41, 42, 43]])
    seq_b = torch.tensor([[90, 91, 92, END_ID, 40, 41, 42, 43]])
    with torch.no_grad():
        ha, _ = model.forward_hidden(seq_a, attn_mask=model._build_doc_causal_mask(seq_a))
        hb, _ = model.forward_hidden(seq_b, attn_mask=model._build_doc_causal_mask(seq_b))
    assert float((ha[0, 4:] - hb[0, 4:]).abs().max().item()) < 1e-5, "Cross-document leakage past <END>!"

    # 2. Incremental KV-cache MUST match full forward bit-close (< 1e-4)!
    x_full = torch.tensor([[2, 25, 30, 45, 50, 60]])
    with torch.no_grad():
        h_full, _ = model.forward_hidden(x_full)
        h_p, kvs = model.forward_hidden(x_full[:, :-1], pos_offset=0)
        h_last, _ = model.forward_hidden(x_full[:, -1:], past_kvs=kvs, pos_offset=x_full.size(1) - 1)
    assert float((h_full[:, -1:] - h_last).abs().max().item()) < 1e-4, "KV-cache mismatch vs full forward!"

    # 3. True Coconut continuous latent thoughts gradient flow (zero chunk bottleneck!)
    model.train()
    full_ids = torch.tensor([[2, 20, 21, 22, 30, 31, 1], [2, 25, 26, 27, 35, 36, 1]])
    loss_mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1], [0, 0, 0, 0, 1, 1, 1]])
    p_last = torch.tensor([3, 3])
    ep_t = torch.tensor([1.0, 0.0])
    loss, _ = model.forward_sft(full_ids, loss_mask, p_last, epistemic_targets=ep_t, n_latent=2)
    loss.backward()
    assert model.latent_thought_proj.weight.grad is not None
    assert model.epistemic_head[0].weight.grad is not None


def test_tir_math_conceptual_proofs_sft_and_dpo_v13() -> None:
    rng = random.Random(13)

    # 1. Pure Conceptual Math Proofs (NO `<PYTHON>` tool!)
    for _ in range(40):
        row = sample_conceptual_math_proof_sft_v13(rng)
        assert row["source"] == "math_conceptual"
        assert "<PYTHON>" not in row["response"]
        assert "<THINK>" in row["response"] and "</THINK>" in row["response"]

    # 2. Live Sandbox-Verified TIR Math (`<PYTHON>` + exact `<OBS>`, incl. 2-step & self-correction!)
    for _ in range(50):
        row = sample_tir_math_sft_v13(rng)
        assert row["source"] == "tir_python"
        py_blocks = re.findall(r"<PYTHON>\s*(.*?)\s*</PYTHON>", row["response"], re.S)
        obs_blocks = re.findall(r"<OBS>\s*(.*?)\s*</OBS>", row["response"], re.S)
        assert len(py_blocks) >= 1 and len(py_blocks) == len(obs_blocks)
        # Final `<PYTHON>` block MUST always execute cleanly and match final `<OBS>`!
        sb_last = run_python_sandbox_v13(py_blocks[-1])
        assert sb_last.ok and sb_last.output == obs_blocks[-1].strip()
        th, cleaned = strip_think_spans_v13(row["response"])
        assert len(th) > 4 and "<THINK>" not in cleaned

    # 2b. Dedicated checks for SymPy pretrain docs, 2-step multi-step TIR & sandbox self-correction!
    sympy_docs = build_curated_sympy_pretrain_docs_v13()
    assert len(sympy_docs) >= 3 and any("reduce_inequalities" in d for d in sympy_docs)
    for _ in range(15):
        ms = _sample_tir_multistep_sft(rng)
        assert len(re.findall(r"<PYTHON>", ms["response"])) == 2
        sc = _sample_tir_self_correction_sft(rng)
        assert len(re.findall(r"<PYTHON>", sc["response"])) == 2 and "ERRORE:" in sc["response"]
        last_py = re.findall(r"<PYTHON>\s*(.*?)\s*</PYTHON>", sc["response"], re.S)[-1]
        assert run_python_sandbox_v13(last_py).ok
    # 2d. Condizioni di Esistenza (C.E.) across fractional, radical & logarithmic equations/inequalities!
    for _ in range(30):
        ce_row = _sample_tir_ce_equations_ineq_sft(rng)
        assert "C.E." in ce_row["response"], f"Missing explicit C.E. in {ce_row}"
        m_py = re.search(r"<PYTHON>\s*(.*?)\s*</PYTHON>", ce_row["response"], re.S)
        m_obs = re.search(r"<OBS>\s*(.*?)\s*</OBS>", ce_row["response"], re.S)
        assert m_py and m_obs
        sb = run_python_sandbox_v13(m_py.group(1))
        assert sb.ok and sb.output == m_obs.group(1).strip()

    # 2c. Clean v13 pretrain formatting: unparsed docs have NO forced `[Cultura]` prefix!
    from neurosleep.v12.linguistic_parser_v12 import ItalianLinguisticAnalyzerV12
    an = ItalianLinguisticAnalyzerV12(prefer_spacy=False)
    clean_out, _ = format_v13_pretrain_batch(
        [("Cultura", "La Francia si trova nell'Europa occidentale e confina con l'Italia.")],
        an, parse_ratio=0.0, seed=13,
    )
    assert not clean_out[0].startswith("[Cultura]")
    parsed_out, _ = format_v13_pretrain_batch(
        [("Cultura", "La Francia si trova nell'Europa occidentale e confina con l'Italia.")],
        an, parse_ratio=1.0, seed=13,
    )
    assert "<PARSE>" in parsed_out[0] and "[None]" not in parsed_out[0]

    # 3. Stratified SFT balance & Python-Tool Protected DPO (>= 50% `<PYTHON>`)
    sft = build_stratified_sft_v13(total_rows=400, seed=13)
    tir_frac = sum(r["source"] in ("tir_python", "deep_reasoning") for r in sft) / len(sft)
    syn_frac = sum(r["source"] == "synergy" for r in sft) / len(sft)
    conc_frac = sum(r["source"] == "math_conceptual" for r in sft) / len(sft)
    py_frac = sum(r["source"].startswith("python_") for r in sft) / len(sft)
    assert 0.23 <= tir_frac <= 0.30, f"TIR+Deep frac drifted: {tir_frac:.2f}"
    assert 0.06 <= syn_frac <= 0.11, f"Synergy frac drifted: {syn_frac:.2f}"
    assert 0.07 <= conc_frac <= 0.12, f"Conceptual math frac drifted: {conc_frac:.2f}"
    assert 0.08 <= py_frac <= 0.15, f"Python coding frac drifted: {py_frac:.2f}"

    dpo = build_dpo_pairs_v13(count=100, seed=13)
    assert sum("<PYTHON>" in p["chosen"] for p in dpo) / len(dpo) >= 0.48


def test_full_3_stage_v13_pipeline_muon_resume_and_offline_corpus(tmp_path) -> None:
    data_dir = tmp_path / "data_v13"
    out_dir = tmp_path / "runs_v13"

    manifest = build_cloud_corpus_v13(
        out_dir=data_dir,
        train_target_tokens=8000,
        anneal_target_tokens=3000,
        val_target_tokens=1500,
        sft_total_rows=60,
        dpo_pairs_count=20,
        parse_ratio=0.35,
        batch_docs=40,
        offline_smoke=True,
        seed=13,
    )
    assert (data_dir / "tokenizer_v13.json").exists()
    assert (data_dir / "pretrain_train.bin").stat().st_size > 0
    assert (data_dir / "sft_train_v13.jsonl").exists()
    assert "Codice" in manifest["domain_counts"] and "Matematica" in manifest["domain_counts"]

    tok = TokenizerV13.load(data_dir / "tokenizer_v13.json")
    tiny_cfg = LLMConfigV13(vocab_size=tok.vocab_size, width=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=256)

    # Stage 1: Muon Pretrain with fast_causal + Selective Token Weighting + Weight EMA (steps 1..2 -> resume -> steps 3..4 + val_ppl + best.pt!)
    r1 = train_pretrain_v13(
        data_dir, out_dir, steps=2, seq_len=32, micro_batch=2, grad_accum=1,
        lr=3e-4, optimizer_name="muon", eval_every=2, selective_ratio=0.75, ema_decay=0.95,
        fast_causal=True, cfg_override=tiny_cfg, device="cpu",
    )
    assert r1["optimizer"] == "muon" and r1["fast_causal"] is True and r1["muon_params"] > 0 and r1["best_val_ppl"] is not None
    assert r1["ema_val_ppl"] is not None and r1["selective_ratio"] == 0.75
    assert (out_dir / "llm_v13_pretrain_best.pt").exists()
    r2 = train_pretrain_v13(
        data_dir, out_dir, steps=4, seq_len=32, micro_batch=2, grad_accum=1,
        lr=3e-4, optimizer_name="muon", eval_every=2, fast_causal=True, cfg_override=tiny_cfg,
        resume=out_dir / "llm_v13_pretrain.pt", device="cpu",
    )
    assert r2["resumed_from"] == 2 and r2["steps"] == 4

    # Stage 2: SFT (with Coconut latent step n_latent=1 + val_lm + Weight EMA + Split Conformal Calibration + true SFT resume!)
    rs1 = train_sft_v13(data_dir, out_dir / "llm_v13_pretrain.pt", out_dir, steps=2, micro_batch=2, grad_accum=1, lr=3e-4, n_latent=1, eval_every=2, device="cpu")
    assert rs1["steps"] == 2 and rs1["best_val_lm"] is not None and rs1["calibration"] is not None and (out_dir / "llm_v13_sft_best.pt").exists()
    rs2 = train_sft_v13(data_dir, out_dir / "llm_v13_sft.pt", out_dir, steps=3, micro_batch=2, grad_accum=1, lr=3e-4, n_latent=1, eval_every=2, device="cpu")
    assert rs2["resumed_from"] == 2 and rs2["steps"] == 3

    # Stage 3: Verified GRPO RL (`train_grpo_v13`)
    rg = train_grpo_v13(data_dir, out_dir / "llm_v13_sft_best.pt", out_dir, steps=2, group_size=2, grpo_max_new=16, lr=1e-5, device="cpu")
    assert rg["steps"] == 2 and (out_dir / "llm_v13_grpo.pt").exists()

    # Stage 4: Short DPO (must preserve Conformal calibration!)
    rd = train_dpo_v13(data_dir, out_dir / "llm_v13_grpo.pt", out_dir, steps=2, micro_batch=2, grad_accum=1, lr=5e-5, device="cpu")
    assert rd["steps"] == 2 and (out_dir / "llm_v13_dpo.pt").exists()

    # Stage 5: Permanent Eval Gate (`eval_v13.py`) + Active Self-Doubt & `think_more` smoke!
    ev = run_eval_v13(data_dir, out_dir / "llm_v13_dpo.pt", out_path=out_dir / "eval_v13.json", max_new=8, device="cpu")
    assert (out_dir / "eval_v13.json").exists() and 0.0 <= ev["epistemic_auroc"] <= 1.0 and "self_doubt_pushback_acc" in ev
    assert ev["calibration"] is not None and "conformal_threshold" in ev["calibration"]

    ck = torch.load(out_dir / "llm_v13_dpo.pt", map_location="cpu", weights_only=False)
    assert ck.get("calibration") is not None
    model = NeuroSleepLLMv13(LLMConfigV13(**ck["cfg"])).eval()
    model.load_state_dict(ck["model"])
    solver = AgenticSolverV13(model, tok, device="cpu", n_latent=1, calibration=ck.get("calibration"))
    res = solver.solve("Quanto fa 774*978?", max_new_per_turn=10, enable_self_doubt_recheck=True)
    res_tm = solver.solve("Risolvi x^2-1=0", max_new_per_turn=10, think_more=True)
    assert isinstance(res.answer, str) and isinstance(res.uncertain, bool)
    assert isinstance(res_tm.answer, str) and res_tm.self_checked is True


def test_frontier720m_v13_fits_rtx3050_4gb_bf16() -> None:
    """Verify exact ~733M inference param count of NeuroSleep v13 dense AND < 2.0 GB BF16 VRAM on local RTX 3050 4 GB!"""
    cfg = LLMConfigV13(vocab_size=32768, **LLM_PRESETS_V13["frontier720m"])
    model = NeuroSleepLLMv13(cfg)
    ps = model.param_summary()
    n_params = ps["inference_total"]
    print(f"\n[v13-Dense SCALE] frontier720m inference={n_params:,} (~{n_params/1e6:.1f}M) | +MTP={ps['total']:,}")
    assert 700_000_000 <= n_params <= 760_000_000, f"Unexpected param count: {n_params:,}"
    model.drop_mtp_for_inference()

    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        _ = model.generate([2, 4, 50, 51, 52, 5], max_new=12, n_latent=1, device="cuda")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[RTX 3050 4GB BF16 INFERENCE] NeuroSleep v13 Dense ({n_params/1e6:.1f}M) peak_vram={peak_gb:.2f} GB (< 2.0 GB!)")
    assert peak_gb < 2.0, f"v13-Dense exceeded safe 4 GB RTX 3050 margin: {peak_gb:.2f} GB!"
    del model
    torch.cuda.empty_cache()


def test_math_logic_expansion_pack_v13() -> None:
    """Verify ALL 7 advanced TIR math/logic families (LIVE in SymPy sandbox) + ALL 7 pure logic/proof families!"""
    docs = build_curated_advanced_math_logic_docs_v13()
    assert len(docs) >= 5 and any("De Morgan" in d for d in docs) and any("disuguaglianza triangolare" in d for d in docs)

    rng = random.Random(2026)
    seen_tir_subs: set[str] = set()
    for _ in range(90):
        row = sample_advanced_tir_math_v13(rng)
        seen_tir_subs.add(row["subsource"])
        m_py = re.search(r"<PYTHON>\s*(.*?)\s*</PYTHON>", row["response"], re.S)
        m_obs = re.search(r"<OBS>\s*(.*?)\s*</OBS>", row["response"], re.S)
        assert m_py and m_obs
        sb = run_python_sandbox_v13(m_py.group(1))
        assert sb.ok and sb.output == m_obs.group(1).strip(), f"Sandbox mismatch on {row['subsource']}: {m_py.group(1)}"
    assert seen_tir_subs == {
        "tir_abs_exp",
        "tir_geometry",
        "tir_prob_stat",
        "tir_trig_complex",
        "tir_function_study",
        "tir_numtheory",
        "tir_zebra_logic",
    }, f"Missing advanced TIR subfamilies: {seen_tir_subs}"

    logic_texts = [sample_advanced_logic_and_proofs_v13(rng) for _ in range(80)]
    assert all(r["source"] == "math_conceptual" and "<PYTHON>" not in r["response"] and "<THINK>" in r["response"] for r in logic_texts)
    joined_resp = " ".join(r["response"] for r in logic_texts)
    for marker in ("Modus Tollens", "De Morgan", "Furfante", "disuguaglianza triangolare", "induzione", "irrazionale"):
        assert marker.lower() in joined_resp.lower(), f"Missing logic/proof coverage marker: {marker}"


def test_domain_specific_structural_parse_v13() -> None:
    """Verify deterministic `<PARSE>` equivalents across Python AST v2, Mathematics & History/Geo/Science/Philosophy!"""
    # 1. Python AST v2: nested loops -> O(n^2) + I/O flow + raised exception!
    py_nested = (
        "def coppie_somma(xs, target):\n"
        "    if not xs:\n"
        "        raise ValueError('vuota')\n"
        "    res = []\n"
        "    for i in range(len(xs)):\n"
        "        for j in range(i + 1, len(xs)):\n"
        "            if xs[i] + xs[j] == target:\n"
        "                res.append((xs[i], xs[j]))\n"
        "    return res\n"
    )
    py_an = analyze_python_deep_v13(py_nested)
    assert "O(n^2)" in py_an["complessita"]
    assert "ValueError" in py_an["flusso"] and "return" in py_an["flusso"]

    # 2. Math Structural `<PARSE>`: detects equation + C.E. (denominator & sqrt & log) + Hypothesis->Conclusion!
    math_doc = (
        "Supponiamo di dover risolvere l'equazione fratta con logaritmo ln(x - 2) / (x - 5) = sqrt(x + 1). "
        "Imponiamo prima le condizioni di esistenza e quindi troviamo la soluzione reale."
    )
    m_an = analyze_math_doc_v13(math_doc)
    assert m_an is not None
    assert "equazione" in m_an["tipo"] and "logaritmo" in m_an["tipo"]
    assert "denominatore != 0" in m_an["ce"] and "radicando >= 0" in m_an["ce"] and "argomento log > 0" in m_an["ce"]
    assert "Ipotesi" in m_an["struttura"]

    # 3. Knowledge Structural `<PARSE>`: History timeline, Geography spatial links, Chemistry units & Philosophy!
    h_an = analyze_knowledge_doc_v13(
        "Dopo la Rivoluzione Francese del 1789, il Risorgimento portò all'Unità d'Italia nel 1861 con Camillo Cavour e Giuseppe Garibaldi, perché il Regno di Sardegna guidò il processo.",
        domain="Storia",
    )
    assert h_an is not None and "1789 -> 1861" in h_an["riepilogo"]

    g_an = analyze_knowledge_doc_v13(
        "L'Italia si trova a sud dell'Austria e a nord della Libia, confina con Francia e Svizzera e la sua capitale è Roma.",
        domain="Geografia",
    )
    assert g_an is not None and "Relazioni spaziali:" in g_an["riepilogo"]

    c_an = analyze_knowledge_doc_v13(
        "La combustione del metano CH4 con ossigeno O2 produce CO2 e H2O liberando energia in joule e variando il pH della soluzione in mol.",
        domain="Chimica",
    )
    assert c_an is not None and "CH4" in c_an["riepilogo"] and "pH" in c_an["riepilogo"]

    p_an = analyze_knowledge_doc_v13(
        "Immanuel Kant supera razionalismo ed empirismo sviluppando l'etica fondata sull'imperativo categorico e la sua epistemologia critica.",
        domain="Filosofia",
    )
    assert p_an is not None and "etica" in p_an["riepilogo"] and "epistemologia" in p_an["riepilogo"]


def test_self_doubting_and_multiturn_math_python_v13() -> None:
    """Verify calibrated Self-Doubting (internal traps, honest uncertainty, balanced pushback) & 2-turn Math/Python follow-ups!"""
    rng = random.Random(77)
    doubt_rows = [sample_self_doubt_sft_v13(rng) for _ in range(50)]
    assert all(r["source"] == "self_doubt" and "<THINK>" in r["response"] for r in doubt_rows)
    assert any(not r["answerable"] and "<ABSTAIN>" in r["response"] for r in doubt_rows), "Missing calibrated uncertainty!"
    assert any("<TURN>" in r["prompt"] and "Hai ragione" in r["response"] for r in doubt_rows), "Missing pushback self-correction!"
    assert any("<TURN>" in r["prompt"] and "confermo" in r["response"] for r in doubt_rows), "Missing anti-sycophancy confirmation!"
    for r in doubt_rows:
        m_py = re.search(r"<PYTHON>\s*(.*?)\s*</PYTHON>", r["response"], re.S)
        m_obs = re.search(r"<OBS>\s*(.*?)\s*</OBS>", r["response"], re.S)
        if m_py and m_obs:
            sb = run_python_sandbox_v13(m_py.group(1))
            assert sb.ok and sb.output == m_obs.group(1).strip()

    mt_rows = [sample_multiturn_math_python_sft_v13(rng) for _ in range(30)]
    assert all(r["source"] == "multiturn_math_py" and "<TURN>" in r["prompt"] for r in mt_rows)
    assert any("def " in r["response"] and "if not xs" in r["response"] for r in mt_rows)
    assert any("<PYTHON>" in r["response"] for r in mt_rows)

    # Deep multi-step structured `<THINK>` SFT examples (5+ reasoning steps, live sandbox verified!)
    deep_rows = [sample_deep_reasoning_sft_v13(rng) for _ in range(25)]
    assert all(r["source"] == "deep_reasoning" and len(r["response"]) > 350 for r in deep_rows)
    assert any("1." in r["response"] and "5." in r["response"] for r in deep_rows)
    for r in deep_rows:
        py_bs = re.findall(r"<PYTHON>\s*(.*?)\s*</PYTHON>", r["response"], re.S)
        obs_bs = re.findall(r"<OBS>\s*(.*?)\s*</OBS>", r["response"], re.S)
        for pb, ob in zip(py_bs, obs_bs):
            sb = run_python_sandbox_v13(pb)
            assert sb.ok and sb.output == ob.strip()


def test_synergy_cross_pillar_pack_v13() -> None:
    """Verify ALL 7 cross-pillar synergistic tasks (live SymPy/Python verified!) & curated synergy pretrain docs."""
    sdocs = build_curated_synergy_pretrain_docs_v13()
    assert len(sdocs) >= 4 and any("3,6" in d for d in sdocs) and any("De Morgan" in d for d in sdocs)

    rng = random.Random(2027)
    seen_subs: set[str] = set()
    for _ in range(90):
        row = sample_synergy_sft_v13(rng)
        seen_subs.add(row["subsource"])
        assert row["source"] == "synergy" and "<THINK>" in row["response"]
        m_py = re.search(r"<PYTHON>\s*(.*?)\s*</PYTHON>", row["response"], re.S)
        m_obs = re.search(r"<OBS>\s*(.*?)\s*</OBS>", row["response"], re.S)
        if m_py and m_obs:
            sb = run_python_sandbox_v13(m_py.group(1))
            assert sb.ok and sb.output == m_obs.group(1).strip(), f"Synergy sandbox mismatch ({row['subsource']}): {m_py.group(1)}"
    assert seen_subs == {
        "syn_unit_trap",
        "syn_sci_sim",
        "syn_data_rag",
        "syn_bool_demorgan",
        "syn_unit_tests",
        "syn_hist_geo",
        "syn_compare",
    }, f"Missing synergy subfamilies: {seen_subs}"


def test_v13_max_moe_mtp_resformer_int8_and_grpo_py_tests() -> None:
    """Verify Fine-Grained MoE Aux-Loss-Free bias, MTP-2, Value Residual KV-cache, INT8 accuracy, Cosmopedia cleanliness & Python assert GRPO!"""
    torch.manual_seed(2028)
    cfg = LLMConfigV13(
        vocab_size=256, width=64, n_layers=3, n_heads=4, n_kv_heads=2, ffn_dim=128,
        n_routed_experts=4, moe_top_k=2, expert_ffn_dim=64, shared_ffn_dim=64,
        max_seq_len=128, use_value_residual=True, use_mtp=True,
    )
    model = NeuroSleepLLMv13(cfg)
    ps = model.param_summary()
    assert ps["total"] > ps["inference_total"] > ps["active_per_token"] and ps["mtp"] > 0

    # 1. Pretrain forward: MTP-2 loss + Value Residual grad + Aux-Loss-Free MoE expert_bias update!
    model.train()
    xb = torch.randint(10, 200, (2, 24))
    bias_before = model.layers[0].ffn.expert_bias.clone()  # type: ignore[union-attr]
    loss, m = model.forward_pretrain(xb, fast_causal=True)
    assert "mtp" in m and m["mtp"] > 0.0
    loss.backward()
    assert model.mtp_head is not None and model.mtp_head.proj.weight.grad is not None
    assert model.layers[1].attn.v_res_logit.grad is not None  # type: ignore[union-attr]
    bias_after = model.layers[0].ffn.expert_bias  # type: ignore[union-attr]
    assert not torch.equal(bias_before, bias_after), "Aux-Loss-Free MoE expert_bias did not update!"

    # 2. Value Residual + MoE KV-cache incremental equivalence (< 1e-4)!
    model.eval()
    x_seq = torch.randint(10, 200, (1, 8))
    with torch.no_grad():
        h_full, _ = model.forward_hidden(x_seq)
        _, kvs = model.forward_hidden(x_seq[:, :-1], pos_offset=0)
        h_step, _ = model.forward_hidden(x_seq[:, -1:], past_kvs=kvs, pos_offset=x_seq.size(1) - 1)
    assert float((h_full[:, -1:] - h_step).abs().max().item()) < 1e-4, "MoE+ResFormer KV-cache mismatch!"

    # 3. Pure-PyTorch INT8 quantization accuracy (> 0.999 cosine similarity, preserves lm_head & router!)
    with torch.no_grad():
        ref_logits = model.lm_head(h_full).float()
    model.drop_mtp_for_inference()
    assert model.mtp_head is None
    quantize_model_int8_v13(model)
    assert isinstance(model.layers[0].attn.q_proj, Int8LinearV13)
    assert isinstance(model.layers[0].ffn.router, torch.nn.Linear)  # type: ignore[union-attr]
    assert isinstance(model.lm_head, torch.nn.Linear)
    with torch.no_grad():
        hq, _ = model.forward_hidden(x_seq)
        q_logits = model.lm_head(hq).float()
    cos_sim = float(torch.nn.functional.cosine_similarity(ref_logits.reshape(-1), q_logits.reshape(-1), dim=0).item())
    assert cos_sim > 0.999, f"INT8 logit cosine similarity too low: {cos_sim:.5f}"

    # 4. Cosmopedia-v2 English textbook cleanliness (never runs Italian grammar parser!)
    from neurosleep.v12.linguistic_parser_v12 import ItalianLinguisticAnalyzerV12
    an = ItalianLinguisticAnalyzerV12(prefer_spacy=False)
    en_out, _ = format_v13_pretrain_batch(
        [("Textbook_EN", "Newton's second law states that force equals mass times acceleration.")],
        an, parse_ratio=1.0, seed=13,
    )
    assert "<PARSE>" not in en_out[0]

    # 5. Rich Italian external SFT share (~26% when >= 500 external rows provided)
    fake_ext = [{"prompt": f"Domanda {i}", "response": f"Risposta naturale numero {i}.", "answerable": True, "source": "mmmlu_it"} for i in range(600)]
    sft_rich = build_stratified_sft_v13(total_rows=500, seed=13, external_human_rows=fake_ext)
    ext_frac = sum(r["source"] == "mmmlu_it" for r in sft_rich) / len(sft_rich)
    assert 0.24 <= ext_frac <= 0.34, f"Rich Italian external SFT share unexpected: {ext_frac:.2f}"

    # 6. Full-Suite 18-family GRPO tasks + LIVE Python `assert` unit-test grading!
    rng = random.Random(303)
    seen_kinds = {_sample_grpo_verifiable_task_v13(rng)["kind"] for _ in range(300)}
    assert {"fratta_ce", "log_ce", "sqrt_ce", "unit_kmh", "zebra_3", "py_somma_pari", "py_due_somma"}.issubset(seen_kinds)

    py_task = {
        "kind": "py_somma_pari",
        "prompt": "Scrivi `def somma_pari(xs):`",
        "fn_name": "somma_pari",
        "py_asserts": "assert somma_pari([1, 2, 3, 4]) == 6\nassert somma_pari([]) == 0",
        "require_ce": False,
        "require_py": False,
    }
    good_res = SolveResultV13(
        answer="Ecco la funzione:\n```python\ndef somma_pari(xs):\n    return sum(x for x in xs if x % 2 == 0)\n```",
        thought="Sommo solo i numeri pari gestendo lista vuota.",
        raw_trace="<THINK> Sommo solo i numeri pari gestendo lista vuota. </THINK> ```python\ndef somma_pari(xs):\n    return sum(x for x in xs if x % 2 == 0)\n```",
        epistemic_prob=0.99, abstained=False, tool_calls=[],
    )
    bad_res = SolveResultV13(
        answer="```python\ndef somma_pari(xs):\n    return sum(xs)\n```",
        thought="Sommo tutto.",
        raw_trace="<THINK> Sommo tutto. </THINK> ```python\ndef somma_pari(xs):\n    return sum(xs)\n```",
        epistemic_prob=0.99, abstained=False, tool_calls=[],
    )
    assert _score_grpo_rollout_v13(good_res, py_task) >= 0.99
    assert _score_grpo_rollout_v13(bad_res, py_task) <= 0.20


def test_max1700m_moe_v13_fits_rtx3050_4gb_int8() -> None:
    """Verify exact ~1.65B Fine-Grained MoE (~632M active) param counts AND < 2.4 GB INT8 VRAM on RTX 3050 4 GB!"""
    cfg = LLMConfigV13(vocab_size=32768, **LLM_PRESETS_V13["max1700m_moe"])
    model = NeuroSleepLLMv13(cfg)
    ps = model.param_summary()
    print(
        f"\n[v13-Max MoE SCALE] total(+MTP)={ps['total']/1e9:.3f}B | "
        f"inference={ps['inference_total']/1e9:.3f}B | active/token={ps['active_per_token']/1e6:.1f}M | MTP={ps['mtp']/1e6:.1f}M"
    )
    assert 1_550_000_000 <= ps["inference_total"] <= 1_750_000_000, f"Unexpected MoE inference params: {ps}"
    assert 580_000_000 <= ps["active_per_token"] <= 690_000_000, f"Unexpected MoE active params: {ps}"

    model.drop_mtp_for_inference()
    quantize_model_int8_v13(model)

    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        _ = model.generate([2, 4, 50, 51, 52, 5], max_new=12, n_latent=0, device="cuda")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[RTX 3050 4GB INT8 INFERENCE] NeuroSleep v13-Max MoE ({ps['inference_total']/1e9:.2f}B / {ps['active_per_token']/1e6:.0f}M active) peak_vram={peak_gb:.2f} GB (< 2.4 GB!)")
    assert peak_gb < 2.4, f"v13-Max MoE INT8 exceeded safe 4 GB RTX 3050 margin: {peak_gb:.2f} GB!"
    del model
    torch.cuda.empty_cache()


def test_statistical_quality_layer_entropy_minhash_dsir_ema_and_conformal_v13() -> None:
    """Verify ALL 4 statistical upgrades: Goldilocks Entropy, MinHash LSH, DSIR Importance Resampling,
    Selective Token Weighting, Weight EMA & Split Conformal Temperature Calibration!
    """
    # 1. Goldilocks Shannon Entropy & 3-gram diversity filter
    ef = GoldilocksEntropyFilterV13()
    good_it = (
        "La seconda legge della dinamica di Newton stabilisce che la forza risultante applicata a un corpo "
        "è uguale al prodotto della sua massa per l'accelerazione. In chimica la conservazione della massa "
        "impone che il numero di atomi di ciascun elemento resti invariato tra reagenti e prodotti."
    )
    spam_rep = "offerta speciale clicca subito " * 40
    # Synthesize extreme high-entropy random symbol noise (> 5.8 bits/char)
    rng = random.Random(42)
    alphabet = [chr(c) for c in range(33, 127)] + [chr(c) for c in range(161, 255)]
    gibberish = "".join(rng.choice(alphabet) for _ in range(800))
    assert ef.allow(good_it, is_code=False) is True
    assert ef.allow(spam_rep, is_code=False) is False
    assert ef.allow(gibberish, is_code=False) is False

    # 2. Probabilistic MinHash LSH near-duplicate detection
    mh = MinHashDeduplicatorV13(seed=13)
    base_doc = (
        "Nel 1861 il Regno di Sardegna completò il processo del Risorgimento portando all'Unità d'Italia "
        "sotto la guida politica di Camillo Benso di Cavour e l'impresa militare di Giuseppe Garibaldi in Sicilia."
    )
    near_dup = base_doc.replace("Sicilia", "Sicilia meridionale")
    other_doc = (
        "La fotosintesi clorofilliana converte anidride carbonica e acqua in glucosio e ossigeno grazie "
        "all'energia luminosa assorbita dai cloroplasti delle cellule vegetali."
    )
    assert mh.allow(base_doc) is True
    assert mh.allow(base_doc) is False, "Exact duplicate missed by MinHash LSH!"
    assert mh.allow(near_dup) is False, "Near-duplicate missed by MinHash LSH!"
    assert mh.allow(other_doc) is True

    # 3. DSIR Importance Resampling (scores high-IQ science/math higher than unrelated web fluff!)
    gold_docs = build_curated_pretrain_docs_v13(include_paired_parse_ratio=0.0, seed=13)
    dsir = DSIRImportanceResamplerV13(gold_docs=gold_docs, seed=13)
    fluff = "ciao amici oggi vlog shopping scarpe scontate coupon unboxing super offerta lampo codice sconto " * 4
    # Seed background with web-like mix
    for _ in range(30):
        dsir.log_importance(fluff, update_bg=True)
    w_good = dsir.log_importance(good_it, update_bg=False)
    w_fluff = dsir.log_importance(fluff, update_bg=False)
    assert w_good > w_fluff, f"DSIR failed to prefer high-IQ prose over web fluff: {w_good:.4f} vs {w_fluff:.4f}"

    # 4. Goldilocks Selective Token Weighting + Weight EMA
    torch.manual_seed(99)
    cfg = LLMConfigV13(vocab_size=256, width=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=64, use_mtp=False)
    m = NeuroSleepLLMv13(cfg).train()
    xb = torch.randint(10, 200, (2, 24))
    loss_sel, met = m.forward_pretrain(xb, fast_causal=True, selective_ratio=0.65)
    assert "sel_lm" in met and "outlier_frac" in met and abs(met["sel_lm"] - met["lm"]) > 1e-4
    loss_sel.backward()

    ema = ModelEMAV13(m, decay=0.9)
    ema.update(m)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(1.0)
    ema.update(m)
    ema_sd = ema.state_dict_like(m)
    raw_sd = m.state_dict()
    diff_norm = float((ema_sd["embed.weight"].float() - raw_sd["embed.weight"].float()).abs().mean().item())
    assert 0.05 < diff_norm < 0.99, f"EMA smoothing did not interpolate weights properly: diff={diff_norm}"

    # 5. Post-hoc Temperature Scaling + Split Conformal Epistemic Calibration
    # Simulate an overconfident uncalibrated head: high logits even on uncertain items
    raw_logits = [6.0, 5.5, 4.8, 4.2, 3.5, 2.8, 2.2, 1.8, 1.2, 0.9, 0.5, 0.1, -0.2, -0.8, -1.5, -2.5, -3.5, -4.0]
    labels =     [1,   1,   1,   1,   1,   1,   1,   0,   1,   0,   0,   0,    0,    0,    0,    0,    0,    0]
    cal = calibrate_epistemic_conformal_v13(raw_logits, labels, alpha=0.05)
    assert cal["ece_after"] <= cal["ece_before"] + 0.02, f"Calibration degraded ECE: {cal}"
    assert 0.20 <= cal["conformal_threshold"] <= 0.85
    p_hi = apply_epistemic_calibration_v13(5.0, cal)
    p_lo = apply_epistemic_calibration_v13(-3.0, cal)
    assert p_hi > 0.75 and p_lo < 0.25
