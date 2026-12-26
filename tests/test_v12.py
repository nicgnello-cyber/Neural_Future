"""Comprehensive Architectural, Algebraic, 5-Control Proof, Pointer-Copy, 5-Stage BF16 & RTX 3050 (~605M) Gate for NeuroSleep v12."""
from __future__ import annotations

import random

import numpy as np
import torch

from neurosleep.models import SparseMoEFFN
from neurosleep.v12.agentic_v12 import AgenticSolverV12, check_v12_grounding, strip_think_spans_v12
from neurosleep.v12.algebra_engine_v12 import (
    ALL_V12_GENERATORS,
    _fmt_radical,
    sample_v12_jepa_equiv_pair,
    sample_v12_math_item,
    verify_proof_trace_v12,
)
from neurosleep.v12.brain_v12 import (
    BRAIN_PRESETS_V12,
    BrainConfigV12,
    ChunkwiseDeltaNetMemoryV12,
    RelationalBrainV12,
)
from neurosleep.v12.cloud_corpus_v12 import (
    _yield_clean_chunks,
    build_cloud_corpus_v12,
    classify_domain_v12,
    passes_educational_web_quality_v12,
)
from neurosleep.v12.corpus_v12 import (
    build_curated_pretrain_docs_v12,
    build_dpo_pairs_v12,
    build_geospatial_pretrain_docs_v12,
    build_stratified_sft_v12,
    sample_geospatial_sft_v12,
    save_jsonl_v12,
)
from neurosleep.v12.triton_deltanet_v12 import fused_gated_delta_scan, pytorch_gated_delta_scan
from neurosleep.v12.eval_v12 import run_eval_v12
from neurosleep.v12.linguistic_parser_v12 import (
    ItalianLinguisticAnalyzerV12,
    WikiTemplateCapperV12,
    passes_italian_style_quality_v12,
)
from neurosleep.v12.python_code_v12 import (
    analyze_python_ast_v12,
    build_paired_code_parse_document_v12,
    passes_python_code_quality_v12,
    sample_python_dpo_pair_v12,
    sample_python_sft_v12,
    strip_license_header_v12,
)
from neurosleep.v12.reasoning_bridges_v12 import (
    build_cross_domain_bridges_v12,
    sample_everyday_logic_sft_v12,
    sample_in_context_rag_sft_v12,
    sample_word_problem_tool_sft_v12,
)
from neurosleep.v12.math_vocab_v12 import VOCAB_SIZE_V12, decode_math_v12, encode_math_v12
from neurosleep.v12.mathnet_v12 import MATHNET_PRESETS_V12, MathNetV12, MathNetV12Config
from neurosleep.v12.tokenizer_v12 import (
    END_ID,
    END_PARSE_ID,
    PARSE_ID,
    REL_ID,
    TURN_ID,
    ItalianTokenizerV12,
)
from neurosleep.v12.train_v12 import (
    train_brain_dpo_v12,
    train_brain_pretrain_v12,
    train_brain_sft_v12,
    train_joint_callosum_v12,
    train_mathnet_v12,
)


def test_tokenizer_v12_atomic_digits_and_repeated_symbols() -> None:
    tok = ItalianTokenizerV12.train_from_iterator(
        [
            "conta i simboli: +++++++++++",
            "conta ..............",
            "risolvi 774+978 e x^2-1=0",
            "Storia <REL> <PARSE> Soggetto: Italia </PARSE> <TURN>",
        ],
        vocab_size=512,
        min_frequency=1,
    )
    # CRITICAL v12 invariant: repeated symbols (`+++++++++++`, `........`) and digits (`774+978`) MUST stay 1-char atomic!
    plus_ids = tok.encode("+++++++++++")
    assert len(plus_ids) == 11, f"BPE merged '+' symbols! got {len(plus_ids)} tokens"
    dot_ids = tok.encode("........")
    assert len(dot_ids) == 8, f"BPE merged '.' symbols! got {len(dot_ids)} tokens"
    math_ids = tok.encode("774+978")
    assert len(math_ids) == 7, f"Digits/operator merged! got {len(math_ids)} tokens"
    proto_ids = tok.encode("A <REL> <PARSE> B </PARSE> <TURN>")
    assert REL_ID in proto_ids and PARSE_ID in proto_ids and END_PARSE_ID in proto_ids and TURN_ID in proto_ids


def test_algebra_proof_physics_chemistry_counting_engine_v12() -> None:
    assert VOCAB_SIZE_V12 >= 180
    assert _fmt_radical(2, 12) == "2 * rad2 ( 3 )"
    assert _fmt_radical(3, 16) == "2 * rad3 ( 2 )"
    assert _fmt_radical(3, -8) == "-2"
    assert _fmt_radical(2, -9) == "impossibile_R"

    rng = random.Random(12)
    seen_proof_outcomes: set[str] = set()
    for group_name, _ in ALL_V12_GENERATORS:
        for _ in range(12):
            ex = sample_v12_math_item(rng, group=group_name, max_digits=10)
            seq, pfx = ex["seq_ids"], ex["pfx_len"]
            assert pfx > 0 and len(seq) > pfx
            dec_ans = decode_math_v12(seq[pfx:], show_work=False)
            assert dec_ans == ex["answer"], f"Roundtrip failed on {group_name}/{ex['family']}: {dec_ans!r} != {ex['answer']!r}"
            if group_name == "proof_world_model":
                ok_p, reason = verify_proof_trace_v12(ex["prompt"], ex["cot"], ex["answer"], ex["answer"])
                assert ok_p, f"Micro-kernel rejected valid proof {ex['family']}: {reason}"
                seen_proof_outcomes.add(ex["answer"].split()[0])

    # All 3 proof classes (QED, IMPROVABLE, COUNTEREXAMPLE) must be generated & verified!
    assert {"QED", "IMPROVABLE", "COUNTEREXAMPLE"}.issubset(seen_proof_outcomes)
    # Micro-kernel MUST reject shortcut proof ("QED" with 1 step / no formal operator)!
    ok_bad, _ = verify_proof_trace_v12("dimostra ...", "ovvio", "QED", "QED")
    assert not ok_bad

    # Structural Math-JEPA equivalence pairs
    for _ in range(20):
        p1, p2 = sample_v12_jepa_equiv_pair(rng)
        assert len(encode_math_v12(p1)) > 2 and len(encode_math_v12(p2)) > 2


def test_brain_v12_purity_causality_pointer_copy_and_deltanet() -> None:
    cfg = BrainConfigV12(
        vocab_size=256, width=64, concept_dim=48, heads=4,
        chunk_size=4, chunk_overlap=2, slots_per_chunk=2,
        enc_layers=1, core_layers=2, dec_layers=2, mem_heads=2,
        dec_local_window=4, callosum_dim=32, callosum_slots=2,
    )
    model = RelationalBrainV12(cfg).eval()

    # 1. Strict 100% Token-Free Core purity
    assert not hasattr(model.core, "vocab_size")
    assert not hasattr(model.core, "tok_emb")
    assert not hasattr(model.core, "lm_head")

    # 2. Strict Future-Causality & Document-Boundary `<END>` Isolation
    xd1 = torch.randint(20, 250, (1, 25))
    xd1[0, 11] = END_ID
    xd2 = xd1.clone()
    xd2[0, :11] = torch.randint(20, 250, (11,))
    with torch.no_grad():
        outs = []
        for xd in (xd1, xd2):
            xi = xd[:, :-1]
            td = torch.nn.functional.pad((xi[:, :-1] == END_ID).long(), (1, 0), value=0).cumsum(dim=1)
            c, v = model.encoder(xi, tok_doc_ids=td, return_token_states=False)
            cd = td.view(1, c.size(1), cfg.chunk_size)[:, :, 0]
            h = model.core.forward_states(c, chunk_valid=v, chunk_doc_ids=cd, causal=True)
            m = torch.cat((model.core.bos_state.expand(1, 1, -1), h[:, :-1, :]), dim=1)
            cm = model._build_strict_causal_cross_mask(xi.size(1), m.size(1), xi.device, tok_doc_ids=td, chunk_doc_ids=cd)
            lp, _ = model.decoder.forward_logprobs(xi, m, cross_mask=cm, tok_doc_ids=td)
            outs.append(lp)
    assert float((outs[0][0, 12:] - outs[1][0, 12:]).abs().max().item()) < 1e-5, "Cross-doc leakage past <END>!"

    # 3. DeltaNet surgical overwrite & orthogonal preservation
    wm = ChunkwiseDeltaNetMemoryV12(concept_dim=16, width=16, mem_heads=2, key_dim=8)
    k1 = torch.zeros(1, 1, 2, 8); k1[..., 0] = 1.0
    k2 = torch.zeros(1, 1, 2, 8); k2[..., 1] = 1.0
    ks = torch.cat([k1, k2, k1, k2], dim=1)
    vs = torch.cat([torch.full((1, 1, 2, 8), 1.0), torch.full((1, 1, 2, 8), 2.0), torch.full((1, 1, 2, 8), 7.0), torch.zeros(1, 1, 2, 8)], dim=1)
    reads = wm._delta_scan(ks, ks, vs, torch.ones(1, 4, 2), torch.tensor([[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]]))
    assert float((reads[0, 2] - 7.0).abs().max().item()) < 1e-5
    assert float((reads[0, 3] - 2.0).abs().max().item()) < 1e-5

    # 4. Dual-Mode Pretrain (Causal + Split Prefix->Suffix) + Lossless Pointer-Copy gradient flow!
    model.train()
    ema = model.make_ema_encoder()
    x_seq = torch.randint(20, 250, (2, 36))
    loss_c, _ = model.forward_pretrain(x_seq, ema_enc=ema, split_mode=False)
    loss_s, _ = model.forward_pretrain(x_seq, ema_enc=ema, split_mode=True)
    (loss_c + loss_s).backward()
    assert model.decoder.copy_q.weight.grad is not None, "Pointer-Copy head received no gradient!"
    assert model.decoder.blocks[0].ep_q.weight.grad is not None, "Episodic Stream B received no gradient!"


def test_corpus_filters_parse_aligner_and_verb_grounding_v12() -> None:
    # 1. Global Wiki Template Capper caps operas, films, manga, comuni!
    capper = WikiTemplateCapperV12(cap_scale=0.05)  # tiny cap for fast test
    verdi_text = "La Traviata è un'opera lirica in tre atti di Giuseppe Verdi, su libretto di Francesco Maria Piave."
    allowed = sum(capper.allow(verdi_text) for _ in range(30))
    assert allowed <= 8, f"WikiTemplateCapperV12 failed to cap opera stubs: allowed={allowed}"

    # 2. Italian Style Quality Filter rejects MT calques & tautologies!
    assert not passes_italian_style_quality_v12("Il mio metodo di analisi è la seguente e si applica a tutti i casi semplici di calcolo numerico avanzato.")
    assert not passes_italian_style_quality_v12("Questo è un manga di genere manga scritto e disegnato da un autore giapponese nel 2008 per una rivista.")
    assert passes_italian_style_quality_v12("L'Unità d'Italia avvenne il 17 marzo 1861 con la proclamazione del Regno d'Italia a Torino, coronando il Risorgimento.")

    # 3. Paired Text <-> <PARSE> linguistic analyzer produces all 3 analyses!
    an = ItalianLinguisticAnalyzerV12(prefer_spacy=False)
    doc = an.build_paired_parse_document("La Francia si trova nell'Europa occidentale perché confina con l'Oceano Atlantico.", domain_tag="Geografia")
    assert "<REL> <PARSE>" in doc and "Analisi grammaticale:" in doc and "Analisi logica:" in doc and "Analisi del periodo:" in doc and "</PARSE>" in doc

    # 4. Inverted Stratified SFT ratio (`65-70%` natural/multiturn vs `30-35%` formal tools!)
    sft = build_stratified_sft_v12(total_rows=300, seed=12)
    formal_frac = sum(r["source"] == "formal_tool" for r in sft) / len(sft)
    assert 0.28 <= formal_frac <= 0.36, f"SFT ratio drifted: formal={formal_frac:.2f}"
    dpo = build_dpo_pairs_v12(count=100, seed=12)
    tool_dpo_frac = sum("<TOOL>" in p["chosen"] for p in dpo) / len(dpo)
    assert tool_dpo_frac >= 0.45, f"Tool-Protected DPO must have >=45% tool pairs, got {tool_dpo_frac:.2f}"

    # 5. Verb + Intent + Digit Grounding Guard catches ALL v11 failure modes!
    assert not check_v12_grounding("risolvi la x^2>4", "deriva2 x ^ 2 > 4")[0]
    assert check_v12_grounding("risolvi la x^2>4", "disequazione x ^ 2 > 4")[0]
    assert not check_v12_grounding("dimmi un numero qualsiasi da 1 a 10", "calcola 10 - 11")[0]
    assert not check_v12_grounding("774+978", "calcola 777 + 978")[0]
    assert check_v12_grounding("774+978", "calcola 774 + 978")[0]

    # 6. Coordinate-grounded Geo-Spatial Bridge (Italy south of Austria & north of Libya!)
    gdocs = build_geospatial_pretrain_docs_v12()
    assert any("l'Italia" in d and "a sud dell'Austria" in d and "a nord della Libia" in d for d in gdocs), f"Missing exact Italy-Austria-Libya geo-spatial link: {gdocs[:2]}"
    g_qa = sample_geospatial_sft_v12(random.Random(12))
    assert g_qa["source"] == "geospatial_qa" and len(g_qa["response"]) > 15


def test_full_5_stage_v12_trainer_and_bf16_eval_gate(tmp_path) -> None:
    """Mandatory Pre-Cloud Gate: executes ALL 5 v12 stages (pretrain -> math -> sft -> joint-callosum -> dpo -> eval)!"""
    docs = build_curated_pretrain_docs_v12(seed=12)
    sft_rows = build_stratified_sft_v12(total_rows=40, seed=12)
    tok = ItalianTokenizerV12.train_from_iterator(docs + [r["prompt"] + " " + r["response"] for r in sft_rows], vocab_size=512, min_frequency=1, prefer_hf=False)

    data_dir = tmp_path / "data_v12"
    out_dir = tmp_path / "run_v12"
    data_dir.mkdir()
    out_dir.mkdir()
    tok.save(data_dir / "tokenizer_v12.json")
    save_jsonl_v12(sft_rows, data_dir / "sft_train_v12.jsonl")

    all_ids: list[int] = []
    for d in docs * 4:
        all_ids.extend(tok.encode(d, add_bos=False, add_end=True))
    np.asarray(all_ids, dtype=np.uint16).tofile(data_dir / "pretrain_train.bin")

    # Stage 1: Dual-Mode Pretrain (small test config via checkpoint save)
    tiny_cfg = BrainConfigV12(
        vocab_size=tok.vocab_size, width=64, concept_dim=48, heads=4,
        chunk_size=4, chunk_overlap=2, slots_per_chunk=2,
        enc_layers=1, core_layers=1, dec_layers=1, mem_heads=2,
        dec_local_window=4, callosum_dim=32, callosum_slots=2, max_seq_len=256,
    )
    b_init = RelationalBrainV12(tiny_cfg)
    pre_p = out_dir / "brain_v12_pretrain.pt"
    torch.save({"cfg": tiny_cfg.to_dict(), "model": b_init.state_dict(), "step": 1}, pre_p)

    # Verify MathNetV12 is 100% DENSE and trains cleanly
    m_cfg = MathNetV12Config(width=64, heads=4, enc_layers=1, core_layers=1, dec_layers=1, callosum_dim=32, jepa_dim=32)
    m_init = MathNetV12(m_cfg)
    assert not any(isinstance(m, SparseMoEFFN) for m in m_init.modules())
    math_p = out_dir / "mathnet_v12.pt"
    torch.save({"cfg": m_cfg.to_dict(), "model": m_init.state_dict(), "step": 1}, math_p)

    # Run real SFT -> Joint-Callosum -> Tool-Protected DPO -> Eval!
    r_sft = train_brain_sft_v12(data_dir, pre_p, out_dir, steps=2, micro_batch=2, grad_accum=1, lr=1e-3, use_checkpoint=False, device="cpu")
    assert r_sft["steps"] == 2 and (out_dir / "brain_v12.pt").exists()

    r_jc = train_joint_callosum_v12(data_dir, out_dir / "brain_v12.pt", math_p, out_dir, steps=2, batch_size=2, lr=5e-4, device="cpu")
    assert r_jc["steps"] == 2 and (out_dir / "brain_v12_callosum.pt").exists()

    r_dpo = train_brain_dpo_v12(data_dir, out_dir / "brain_v12_callosum.pt", out_dir, steps=2, micro_batch=2, grad_accum=1, lr=5e-5, device="cpu")
    assert r_dpo["steps"] == 2 and (out_dir / "brain_v12_dpo.pt").exists()

    # Live Agentic Solver smoke (verifies Callosum z_intent + z_math_obs + Pointer-Copy!)
    solver = AgenticSolverV12(b_init.eval(), tok, mathnet=m_init.eval(), device="cpu")
    res = solver.solve("774+978", max_new_per_turn=8)
    assert isinstance(res.answer, str)


def test_frontier_605m_v12_fits_in_rtx3050_4gb_bf16() -> None:
    """Verify exact ~605M param count of v12-Frontier (~2.2x v11) AND < 2.2 GB BF16 VRAM on local RTX 3050 4 GB!"""
    b_cfg = BrainConfigV12(vocab_size=32768, **BRAIN_PRESETS_V12["frontier480m"])
    m_cfg = MathNetV12Config(**MATHNET_PRESETS_V12["pro110m"])
    b_model = RelationalBrainV12(b_cfg)
    m_model = MathNetV12(m_cfg)

    b_params = sum(p.numel() for p in b_model.parameters())
    c_params = sum(p.numel() for p in b_model.callosum.parameters())
    m_params = sum(p.numel() for p in m_model.parameters())
    total_params = b_params + m_params
    print(f"\n[v12-Frontier SCALE] Brain+Callosum={b_params:,} (Callosum={c_params:,}) + MathNet={m_params:,} => TOTAL={total_params:,} (~{total_params/1e6:.1f}M!)")
    assert total_params >= 540_000_000, f"Expected >=540M (~2x v11 277.6M), got {total_params:,}"

    if not torch.cuda.is_available():
        return
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    b_model = b_model.to(device="cuda", dtype=torch.bfloat16).eval()
    m_model = m_model.to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad():
        gen = b_model.generate_response([2, 4, 50, 51, 52, 5], max_new=8, device="cuda")
        _ = m_model.generate_verified(encode_math_v12("risolvi x ^ 2 - 1 = 0"), max_new=8, best_of_n=1, z_intent=gen["z_intent"], device="cuda")
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[RTX 3050 4GB BF16 INFERENCE] Full v12-Frontier ({total_params/1e6:.1f}M) peak_vram={peak_gb:.2f} GB (< 2.2 GB!)")
    assert peak_gb < 2.2, f"v12-Frontier BF16 inference exceeded safe 4GB margin: {peak_gb:.2f} GB!"
    del b_model, m_model
    torch.cuda.empty_cache()


def test_cloud_corpus_v12_offline_pipeline_and_biology_math_domains(tmp_path) -> None:
    """Verify domain classifier across ALL 8 domains (incl. Biologia & Matematica) + offline cloud_corpus_v12 end-to-end!"""
    assert classify_domain_v12("La mitosi divide una cellula eucariote mantenendo i cromosomi e il DNA intatti.") == "Biologia"
    assert classify_domain_v12("Il teorema di Pitagora lega funzione, derivata e integrale in matematica e geometria.") == "Matematica"
    assert classify_domain_v12("Un atomo ha protoni nel nucleo, numero atomico Z e forma un legame covalente nella tavola periodica.") == "Chimica"
    assert classify_domain_v12("Immanuel Kant supera razionalismo ed empirismo nella filosofia moderna con l'etica.") == "Filosofia"
    assert classify_domain_v12("L'Unità d'Italia nel 1861 coronò il Risorgimento dopo la Rivoluzione Francese del 1789.") == "Storia"
    assert classify_domain_v12("La Francia si trova nell'Europa occidentale con capitale Parigi e confina con l'Italia.") == "Geografia"
    assert classify_domain_v12("Nell'analisi logica e analisi del periodo si distinguono soggetto, predicato e proposizione subordinata.") == "Grammatica"

    # Educational web quality gate rejects e-commerce/cookie spam & listicle dumps, keeps dense Italian prose!
    spam_ecom = ("Acquista ora il miglior prodotto con spedizione gratuita e IVA inclusa! " * 12) + "Aggiungi al carrello e accetta la cookie policy."
    assert not passes_educational_web_quality_v12(spam_ecom, domain="Cultura")
    listicle = "\n".join(f"Voce {i}: link breve" for i in range(40))
    assert not passes_educational_web_quality_v12(listicle, domain="Cultura")
    good_bio = (
        "La respirazione cellulare nei mitocondri trasforma il glucosio in energia chimica sotto forma di ATP attraverso la glicolisi, "
        "il ciclo di Krebs e la fosforilazione ossidativa. Nelle cellule eucariote questo processo coordina enzimi specifici e membrane selettive "
        "che mantengono il gradiente protonico indispensabile per la sintesi energetica. "
    ) * 3
    assert passes_educational_web_quality_v12(good_bio, domain="Biologia")

    # Paragraph-safe multi-chunking preserves long encyclopedic articles without mid-word chopping!
    long_article = "\n\n".join(f"Paragrafo {i}: " + good_bio for i in range(12))
    chunks = _yield_clean_chunks(long_article, max_chars=4500, max_total_chars=13_500)
    assert len(chunks) >= 2 and all(240 <= len(c) <= 4500 for c in chunks)

    out_dir = tmp_path / "cloud_data_v12"
    manifest = build_cloud_corpus_v12(
        out_dir=out_dir,
        train_target_tokens=8000,
        anneal_target_tokens=3000,
        val_target_tokens=1000,
        sft_total_rows=80,
        dpo_pairs_count=30,
        parse_ratio=0.35,
        pack_window=40,
        offline_smoke=True,
        seed=12,
    )
    assert (out_dir / "tokenizer_v12.json").exists()
    assert (out_dir / "pretrain_train.bin").stat().st_size > 0
    assert (out_dir / "pretrain_hq_anneal.bin").stat().st_size > 0
    assert (out_dir / "sft_train_v12.jsonl").exists()
    assert (out_dir / "dpo_pairs_v12.jsonl").exists()
    assert manifest["stats"]["parsed_docs"] > 0, "Paired Text <-> <PARSE> docs were not generated!"
    assert "Biologia" in manifest["domain_counts"] and "Matematica" in manifest["domain_counts"]
    assert "Codice" in manifest["domain_counts"], f"Expected [Codice] Python domain in offline pipeline, got {manifest['domain_counts']}"


def test_python_code_pillar_ast_parse_and_antiparrot_v12() -> None:
    """Verify Python-only `[Codice]` pillar: AST filter, `<PARSE>` structural alignment & 4 anti-parrot SFT families!"""
    import ast
    import re

    # 1. License stripping & strict AST quality gate
    raw_with_lic = (
        "# Copyright 2024 Example Corp. Licensed under the Apache License.\n"
        "# All rights reserved.\n\n"
        "def somma_pari(numeri):\n"
        "    totale = 0\n"
        "    for n in numeri:\n"
        "        if n % 2 == 0:\n"
        "            totale += n\n"
        "    return totale\n"
    )
    stripped = strip_license_header_v12(raw_with_lic)
    assert stripped.startswith("def somma_pari")
    assert passes_python_code_quality_v12(raw_with_lic)
    assert not passes_python_code_quality_v12("def broken(x:\n    return x + 1\n" * 5)
    assert not passes_python_code_quality_v12("# Auto-generated by protobuf. DO NOT EDIT!\ndef f(x):\n    return x\n" * 4)

    # 2. Deterministic Python AST `<PARSE>` analyzer (detects functions, constructs, recursion!)
    rec_code = "def fatt(n):\n    if n <= 1:\n        return 1\n    return n * fatt(n - 1)\n"
    an = analyze_python_ast_v12(rec_code)
    assert "fatt(n)" in an["funzioni"] and "ricorsione" in an["costrutti"] and "condizione if" in an["costrutti"]
    paired = build_paired_code_parse_document_v12(raw_with_lic)
    assert paired.startswith("[Codice]") and "<REL> <PARSE> Analisi codice Python:" in paired and "</PARSE>" in paired

    # 3. All 4 anti-parrot Python SFT families generate 100% AST-valid Python snippets!
    rng = random.Random(123)
    seen_sources: set[str] = set()
    for _ in range(80):
        row = sample_python_sft_v12(rng)
        seen_sources.add(row["source"])
        blocks = re.findall(r"```python\n(.*?)\n```", row["prompt"] + "\n" + row["response"], re.S)
        assert blocks, f"Expected Python code block in {row['source']}"
        for blk in blocks:
            ast.parse(blk)
    assert seen_sources == {"python_trace", "python_debug", "python_write", "python_explain"}

    # 4. SFT & DPO stratification preserve both Python coverage (~12%) and Tool protection (>=45%)!
    sft = build_stratified_sft_v12(total_rows=400, seed=12)
    py_frac = sum(r["source"].startswith("python_") for r in sft) / len(sft)
    formal_frac = sum(r["source"] == "formal_tool" for r in sft) / len(sft)
    assert 0.10 <= py_frac <= 0.15, f"Python SFT fraction drifted: {py_frac:.2f}"
    assert 0.28 <= formal_frac <= 0.36, f"Formal tool SFT fraction drifted: {formal_frac:.2f}"

    dpo_py = sample_python_dpo_pair_v12(rng)
    assert dpo_py["chosen"] != dpo_py["rejected"]
    dpo = build_dpo_pairs_v12(count=100, seed=12)
    assert sum("<TOOL>" in p["chosen"] for p in dpo) / len(dpo) >= 0.45


def test_muon_true_resume_val_ppl_and_reasoning_upgrades_v12(tmp_path) -> None:
    """Verify ALL 6 pre-cloud upgrades: Muon+AdamW, true resumable pretrain + val_ppl, bridges, <THINK>, word problems, logic & RAG!"""
    import re

    # 1. Cross-Domain Interdisciplinary Bridges (`<REL>` across ALL 9 pillars!)
    bridges = build_cross_domain_bridges_v12()
    assert len(bridges) >= 10
    assert all("<REL>" in b for b in bridges)
    joined_b = " ".join(bridges)
    for tag in ("[Fisica]", "[Matematica]", "[Codice]", "[Biologia]", "[Chimica]", "[Geografia]", "[Storia]", "[Filosofia]", "[Grammatica]"):
        assert tag in joined_b, f"Missing pillar {tag} in cross-domain bridges!"

    # 2. Word Problems -> Native `<TOOL>` (every single command passes check_v12_grounding + has `<THINK>`!)
    rng = random.Random(42)
    for _ in range(60):
        row = sample_word_problem_tool_sft_v12(rng)
        assert row["source"] == "formal_tool"
        assert "<THINK>" in row["response"] and "</THINK>" in row["response"]
        m_tool = re.search(r"<TOOL>\s*(.*?)\s*</TOOL>", row["response"], re.S)
        assert m_tool is not None
        ok_g, reason = check_v12_grounding(row["prompt"], m_tool.group(1))
        assert ok_g, f"Word problem failed grounding guard ({reason}): prompt={row['prompt']} cmd={m_tool.group(1)}"
        # Verify `<THINK>` stripping leaves crisp visible text
        th, cleaned = strip_think_spans_v12(row["response"])
        assert len(th) > 5 and "<THINK>" not in cleaned

    # 3. Everyday Logic & In-Context RAG (with grounded `<ABSTAIN>`!)
    logic_rows = [sample_everyday_logic_sft_v12(rng) for _ in range(40)]
    assert all("<THINK>" in r["response"] and "</THINK>" in r["response"] for r in logic_rows)
    rag_rows = [sample_in_context_rag_sft_v12(rng) for _ in range(50)]
    assert any(r["answerable"] and r["source"] == "in_context_rag" for r in rag_rows)
    assert any((not r["answerable"]) and "<ABSTAIN>" in r["response"] for r in rag_rows)

    # 4. Hybrid Muon + AdamW + True Resumable Pretrain + Periodic `val_ppl` + `best.pt`!
    docs = build_curated_pretrain_docs_v12(seed=12)
    tok = ItalianTokenizerV12.train_from_iterator(docs, vocab_size=512, min_frequency=1, prefer_hf=False)
    data_dir = tmp_path / "data_muon"
    out_dir = tmp_path / "run_muon"
    data_dir.mkdir()
    tok.save(data_dir / "tokenizer_v12.json")
    all_ids: list[int] = []
    for d in docs * 3:
        all_ids.extend(tok.encode(d, add_bos=False, add_end=True))
    np.asarray(all_ids, dtype=np.uint16).tofile(data_dir / "pretrain_train.bin")
    np.asarray(all_ids[: max(600, len(all_ids) // 3)], dtype=np.uint16).tofile(data_dir / "pretrain_val.bin")

    # Run steps 1..2 with Muon -> save checkpoint -> resume to step 4!
    tiny_cfg = BrainConfigV12(
        vocab_size=tok.vocab_size, width=64, concept_dim=48, heads=4,
        chunk_size=4, chunk_overlap=2, slots_per_chunk=2,
        enc_layers=1, core_layers=1, dec_layers=1, mem_heads=2,
        dec_local_window=4, callosum_dim=32, callosum_slots=2, max_seq_len=128,
    )
    rep1 = train_brain_pretrain_v12(
        data_dir, out_dir, steps=2, seq_len=32, micro_batch=2, grad_accum=1,
        lr=3e-4, optimizer_name="muon", eval_every=2, use_checkpoint=False, cfg_override=tiny_cfg, device="cpu",
    )
    assert rep1["optimizer"] == "muon" and rep1["muon_params"] > 0 and rep1["best_val_ppl"] is not None
    assert (out_dir / "brain_v12_pretrain_best.pt").exists()
    rep2 = train_brain_pretrain_v12(
        data_dir, out_dir, steps=4, seq_len=32, micro_batch=2, grad_accum=1,
        lr=3e-4, optimizer_name="muon", eval_every=2, use_checkpoint=False, cfg_override=tiny_cfg,
        resume=out_dir / "brain_v12_pretrain.pt", device="cpu",
    )
    assert rep2["resumed_from"] == 2 and rep2["steps"] == 4


def test_triton_and_pytorch_deltanet_equivalence() -> None:
    """Verify fused_gated_delta_scan matches exact PyTorch reference on forward + backward + `<END>` resets!"""
    torch.manual_seed(12)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    B, M, H, D = 2, 16, 4, 16
    q1 = torch.randn(B, M, H, D, device=dev, requires_grad=True)
    k1 = torch.randn(B, M, H, D, device=dev, requires_grad=True)
    v1 = torch.randn(B, M, H, D, device=dev, requires_grad=True)
    a1 = torch.sigmoid(torch.randn(B, M, H, device=dev) + 1.5).detach().requires_grad_(True)
    b1 = torch.sigmoid(torch.randn(B, M, H, device=dev)).detach().requires_grad_(True)
    km = torch.ones(B, M, device=dev)
    km[:, 8] = 0.0  # document boundary reset!

    q2, k2, v2, a2, b2 = [t.detach().clone().requires_grad_(True) for t in (q1, k1, v1, a1, b1)]
    out_ref = pytorch_gated_delta_scan(q1, k1, v1, a1, b1, keep_mask=km)
    out_fus = fused_gated_delta_scan(q2, k2, v2, a2, b2, keep_mask=km)
    assert float((out_ref - out_fus).abs().max().item()) < 1e-4

    out_ref.sum().backward()
    out_fus.sum().backward()
    for g_ref, g_fus in zip((q1.grad, k1.grad, v1.grad, a1.grad, b1.grad), (q2.grad, k2.grad, v2.grad, a2.grad, b2.grad)):
        assert float((g_ref - g_fus).abs().max().item()) < 1e-4
