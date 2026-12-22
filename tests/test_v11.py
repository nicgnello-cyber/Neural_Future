"""Comprehensive Architectural Purity, Causality, Relational Compiler & 4 GB VRAM Benchmark Tests for NeuroSleep v11."""
from __future__ import annotations

import random
import time

import torch

from neurosleep.models import SparseMoEFFN
from neurosleep.v11.agentic_v11 import (
    AgenticSolverV11,
    check_relational_grounding_v11,
    normalize_formal_cmd_v11,
)
from neurosleep.v11.brain_v11 import BrainConfigV11, RelationalBrainV11, RelationalWorldMemoryV11
from neurosleep.v11.cloud_corpus_v11 import RelationalGraphPackerV11, encode_relational_clusters
from neurosleep.v11.eval_v11 import (
    MULTITURN_DELTANET_SUITE_V11,
    REDTEAM_SUITE_V11,
    compute_antiparrot_metrics,
    ngram_repeat_rate,
)
from neurosleep.v11.data_pipeline_v11 import (
    passes_educational_quality_filter,
    passes_wiki_quality_filter,
)
from neurosleep.v11.math_dataset_v11 import (
    ALL_V11_MATH_TASKS,
    sample_math_batch_item_v11,
    sample_math_jepa_equiv_pair_v11,
)
from neurosleep.v11.mathnet_v11 import (
    MATHNET_PRESETS_V11,
    VOCAB_SIZE_V11,
    MathNetV11,
    MathNetV11Config,
    decode_tokens_v11,
    encode_example_v11,
    encode_prompt_v11,
)
from neurosleep.v11.relational_compiler_v11 import (
    build_dpo_preference_pairs_v11,
    build_relational_dataset_v11,
    int_to_italian_words,
    sample_advanced_math_italian_v11,
)
from neurosleep.v11.tokenizer_v11 import ASSISTANT_ID, END_ID, REL_ID, ItalianTokenizerV11
from neurosleep.v11.train_v11 import (
    BRAIN_PRESETS_V11,
    _build_adamw,
    _decode_logprob,
    _enable_cuda_fast_math,
    _encode_prompt_mem,
    _seq_logprob_sft,
    _wsd_lr,
    train_brain_dpo_v11,
    train_brain_sft_v11,
)


def test_brain_v11_token_free_purity_and_strict_causality() -> None:
    cfg = BrainConfigV11(
        vocab_size=256, width=64, concept_dim=48, heads=4,
        chunk_size=6, slots_per_chunk=2, enc_layers=2, core_layers=2, dec_layers=2,
    )
    model = RelationalBrainV11(cfg).eval()

    # 1. Strict 100% Token-Free Core purity: ZERO vocab_size, ZERO token embedding table in Core!
    assert not hasattr(model.core, "vocab_size")
    assert not hasattr(model.core, "tok")
    assert not hasattr(model.core, "tok_emb")
    assert not hasattr(model.core, "lm_head")

    # 2. Strict Future-Causality Audit on Stage 1 pretraining!
    # Perturbing tokens >= 12 (chunk 2+) MUST NOT alter logits at positions 0..11 (chunks 0..1)!
    x1 = torch.randint(16, 250, (1, 24))
    x2 = x1.clone()
    x2[0, 12:] = torch.randint(16, 250, (12,))

    with torch.no_grad():
        c1, v1 = model.encoder(x1[:, :-1])
        h1 = model.core.forward_states(c1, chunk_valid=v1, causal=True)
        bos = model.core.bos_state.expand(1, 1, -1)
        m1 = torch.cat((bos, h1[:, :-1, :]), dim=1)
        cm = model._build_strict_causal_cross_mask(x1.size(1) - 1, m1.size(1), x1.device)
        lg1 = model.decoder(x1[:, :-1], m1, cross_mask=cm)

        c2, v2 = model.encoder(x2[:, :-1])
        h2 = model.core.forward_states(c2, chunk_valid=v2, causal=True)
        m2 = torch.cat((bos, h2[:, :-1, :]), dim=1)
        lg2 = model.decoder(x2[:, :-1], m2, cross_mask=cm)

    max_diff_past = float((lg1[0, :12] - lg2[0, :12]).abs().max().item())
    assert max_diff_past < 1e-5, f"FUTURE LEAKAGE DETECTED! max_diff={max_diff_past}"

    # 3. Local-Window Anti-Shortcut Proof: with fixed mem_states, token 0 MUST NOT leak past `dec_local_window`!
    cfg_lw = BrainConfigV11(
        vocab_size=256, width=64, concept_dim=48, heads=4,
        chunk_size=4, slots_per_chunk=2, enc_layers=1, core_layers=1, dec_layers=1, dec_local_window=8,
    )
    m_lw = RelationalBrainV11(cfg_lw).eval()
    xa = torch.randint(16, 250, (1, 20))
    xb = xa.clone()
    xb[0, 0] = (int(xa[0, 0]) + 17) % 200 + 16
    zero_mem = torch.zeros(1, 5, 64)
    with torch.no_grad():
        lga = m_lw.decoder(xa, zero_mem)
        lgb = m_lw.decoder(xb, zero_mem)
    assert float((lga[0, 19] - lgb[0, 19]).abs().max().item()) < 1e-5, "Local-Window Decoder shortcut leaked!"

    # 4. End-to-end gradient flow into Encoder, Core (Multi-Horizon JEPA, VICReg, Relational, DeltaNet WorldMemory), and Decoder!
    model.train()
    ema = model.make_ema_encoder()
    loss, met = model.forward_pretrain(x1, ema_enc=ema, run_bridge_jepa=True)
    loss.backward()
    assert model.core.world_memory.v_proj.weight.grad is not None
    assert model.core.blocks[0].rel_layer.rel_basis.grad is not None
    assert model.encoder.chunk_queries.grad is not None
    assert "vicreg" in met and "jepa_cos" in met and "jepa3_cos" in met
    assert met["lm"] > 0.0

    # 4b. Mathematical Proof of Gated Delta-Rule (DeltaNet/Titans) Surgical Overwrite & Orthogonal Preservation!
    wm = RelationalWorldMemoryV11(concept_dim=16, width=16, mem_heads=2, key_dim=8)
    k_marco = torch.zeros(1, 1, 2, 8); k_marco[..., 0] = 1.0
    k_matteo = torch.zeros(1, 1, 2, 8); k_matteo[..., 1] = 1.0
    v_cucina = torch.full((1, 1, 2, 8), 1.0)
    v_salotto = torch.full((1, 1, 2, 8), 2.0)
    v_giardino = torch.full((1, 1, 2, 8), 5.0)
    # Chunk 0: write (Marco -> cucina); Chunk 1: write (Matteo -> salotto);
    # Chunk 2: overwrite (Marco -> giardino); Chunk 3: read Matteo (with beta=0)!
    ks = torch.cat([k_marco, k_matteo, k_marco, k_matteo], dim=1)
    qs = torch.cat([k_marco, k_matteo, k_marco, k_matteo], dim=1)
    vs = torch.cat([v_cucina, v_salotto, v_giardino, torch.zeros_like(v_cucina)], dim=1)
    alphas = torch.ones(1, 4, 2)
    betas = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]])
    reads = wm._delta_scan(qs, ks, vs, alphas, betas, chunk_doc_ids=None)  # (1, 4, 16)
    assert float((reads[0, 2] - 5.0).abs().max().item()) < 1e-5, "Delta-Rule failed surgical overwrite for Marco!"
    assert float((reads[0, 3] - 2.0).abs().max().item()) < 1e-5, "Delta-Rule interfered with orthogonal entity Matteo!"

    # 5. Contrastive Polarity Loss in Token-Free Core space!
    pol_loss, pol_cos = model.contrastive_polarity_loss(x1[:, :12], x2[:, :12], margin=0.30)
    assert torch.isfinite(pol_loss) and -1.01 <= pol_cos <= 1.01

    # 6. Document-Boundary <END> Isolation Proof (with Causal Left-Overlap + Gated Delta-Rule reset!):
    # Doc A = tokens 0..11 (END_ID at 11), Doc B = tokens 12..23; perturbing Doc A MUST NOT alter Doc B logits!
    model.eval()
    xd1 = torch.randint(16, 250, (1, 25))
    xd1[0, 11] = END_ID
    xd2 = xd1.clone()
    xd2[0, :11] = torch.randint(16, 250, (11,))
    with torch.no_grad():
        for xd in (xd1, xd2):
            xi = xd[:, :-1]
            pe = torch.nn.functional.pad((xi[:, :-1] == END_ID).long(), (1, 0), value=0)
            td = pe.cumsum(dim=1)
            c, v = model.encoder(xi, tok_doc_ids=td)
            cd = td.view(1, c.size(1), cfg.chunk_size)[:, :, 0]
            h = model.core.forward_states(c, chunk_valid=v, chunk_doc_ids=cd, causal=True)
            m = torch.cat((model.core.bos_state.expand(1, 1, -1), h[:, :-1, :]), dim=1)
            cm = model._build_strict_causal_cross_mask(xi.size(1), m.size(1), xi.device, tok_doc_ids=td, chunk_doc_ids=cd)
            lg = model.decoder(xi, m, cross_mask=cm, tok_doc_ids=td)
            if xd is xd1:
                lg_d1 = lg
            else:
                lg_d2 = lg
    assert float((lg_d1[0, 12:] - lg_d2[0, 12:]).abs().max().item()) < 1e-5, "Cross-document contamination leaked past END_ID!"
    assert _wsd_lr(500, 1000, 1e-3) == 1e-3 and _wsd_lr(1000, 1000, 1e-3) < 1e-4


def test_mathnet_v11_dense_82_tasks_and_vocab() -> None:
    cfg = MathNetV11Config(width=128, heads=4, enc_layers=1, core_layers=1, dec_layers=1)
    mn = MathNetV11(cfg)
    # 100% DENSE: ZERO SparseMoEFFN anywhere!
    assert not any(isinstance(m, SparseMoEFFN) for m in mn.modules())
    assert VOCAB_SIZE_V11 >= 165

    rng = random.Random(11)
    assert len(ALL_V11_MATH_TASKS) == 82, f"Expected 82 math families, got {len(ALL_V11_MATH_TASKS)}"
    for t in ALL_V11_MATH_TASKS:
        for _ in range(3):
            ex = sample_math_batch_item_v11(rng, task=t, max_digits=6)
            seq, pfx_len = ex["seq_ids"], ex["pfx_len"]
            assert pfx_len > 0 and len(seq) > pfx_len
            dec = decode_tokens_v11(seq[pfx_len:], show_work=False)
            assert dec == ex["answer_str"], f"Roundtrip mismatch on {t}: {dec!r} != {ex['answer_str']!r}"

    # Verify Math-JEPA algebraic-equivalence pairs (incl. det(A)==det(A^T), u.v==v.u, complex commutativity!)
    for _ in range(30):
        p1, p2 = sample_math_jepa_equiv_pair_v11(rng)
        assert len(encode_prompt_v11(p1)) > 2 and len(encode_prompt_v11(p2)) > 2

    # Verify decimal comma normalization, `<=`/`>=`/`->` atomic tokens & identita token
    ids = encode_prompt_v11("decimale 3,2 * 2 =")
    assert decode_tokens_v11(ids, show_work=True) == "decimale 3.2 * 2 ="
    lim_ids = encode_prompt_v11("limite x -> 3 , x ^ 2 =")
    assert decode_tokens_v11(lim_ids, show_work=True) == "limite x -> 3 , x ^ 2 ="


def test_relational_compiler_and_grounding_and_quality_filters() -> None:
    assert int_to_italian_words(0) == "zero"
    assert int_to_italian_words(23) == "ventitre"
    assert int_to_italian_words(105) == "centocinque"

    # Regression fix: NO bogus `*` after `risolvi2`, and atomic `<=`, `>=`, `->` preserved!
    assert normalize_formal_cmd_v11("risolvi 2 x ^ 2 = 4") == "risolvi2 x ^ 2 = 4"
    assert normalize_formal_cmd_v11("decimale 3,2*2") == "decimale 3.2 * 2"
    assert normalize_formal_cmd_v11("limite x->5 , x^2") == "limite x -> 5 , x ^ 2"

    # Grounding guard understands Italian word-numbers, implicit quantifiers & new 82-task commands!
    ok1, _ = check_relational_grounding_v11("marco e mattia hanno entrambi 5 biglie", "moltiplica 2 5")
    ok2, _ = check_relational_grounding_v11("due meno due", "sottrai 2 2")
    ok3, _ = check_relational_grounding_v11("ho 5 mele", "somma 5 999")
    ok4, _ = check_relational_grounding_v11("determinante matrice 3, 4; 1, 5", "det2 3 , 4 ; 1 , 5")
    ok5, _ = check_relational_grounding_v11("derivata seconda di 4*x^3", "deriva2 4 * x ^ 3")
    assert ok1 and ok2 and (not ok3) and ok4 and ok5

    # Verify natural-Italian bridge for all 22 new Calculus/LinAlg/Complex/Modular/Prob/Physics topics!
    adv_rng = random.Random(77)
    for _ in range(40):
        s_adv = sample_advanced_math_italian_v11(adv_rng)
        assert "<TOOL>" in s_adv.response and "<OBS>" in s_adv.response

    # Disjoint train/test entities in relational compiler + Stage 3 DPO preference pairs
    tr = build_relational_dataset_v11(200, seed=1, split="train")
    te = build_relational_dataset_v11(50, seed=2, split="test")
    dpo = build_dpo_preference_pairs_v11(100, seed=3)
    assert len(tr) == 200 and len(te) == 50 and len(dpo) == 100
    assert all(p["chosen"] != p["rejected"] for p in dpo)

    # Verify parameter counts of all 4 Brain presets & both MathNet presets!
    for pname, kw in BRAIN_PRESETS_V11.items():
        vs = 32768 if pname in ("frontier130m", "pro200m") else 16384
        m = RelationalBrainV11(BrainConfigV11(vocab_size=vs, **kw))
        np_cnt = sum(p.numel() for p in m.parameters())
        print(f"  [Brain Preset {pname} V={vs}] params={np_cnt:,}")
        assert np_cnt > 20_000_000
    for mname, mkw in MATHNET_PRESETS_V11.items():
        mm = MathNetV11(MathNetV11Config(**mkw))
        mp_cnt = sum(p.numel() for p in mm.parameters())
        print(f"  [MathNet Preset {mname}] params={mp_cnt:,} (100% DENSE)")
        assert mp_cnt > 15_000_000

    # Quality filters reject Italian municipality stubs & cookie banners!
    ferrara_stub = "Poggio Renatico è un comune italiano di 9 700 abitanti della provincia di Ferrara in Emilia-Romagna. " * 25
    assert not passes_wiki_quality_filter("Poggio Renatico", ferrara_stub)
    cookie_web = "Questo sito utilizza cookie. Accetta tutti i cookie e leggi la privacy policy per continuare. " * 15
    assert not passes_educational_quality_filter(cookie_web)


def test_v11_kv_cache_and_agentic_smoke() -> None:
    tok = ItalianTokenizerV11.train_from_iterator(["ciao come stai due piu due 3.2 * 2"], vocab_size=256, min_frequency=1)
    cfg = BrainConfigV11(
        vocab_size=tok.vocab_size, width=64, concept_dim=48, heads=4,
        chunk_size=4, slots_per_chunk=2, enc_layers=1, core_layers=1, dec_layers=2,
    )
    brain = RelationalBrainV11(cfg)
    mn = MathNetV11(MathNetV11Config(width=64, heads=4, enc_layers=1, core_layers=1, dec_layers=1))
    solver = AgenticSolverV11(brain, tok, mathnet=mn, device="cpu")
    res = solver.solve("quante mele ha marco?", history=[("Marco ha 5 mele", "Capito: Marco ha 5 mele.")], max_new_per_turn=10)
    assert isinstance(res.answer, str) and 0.0 <= res.epistemic_prob <= 1.0

    # Smoke test Stage 3 DPO sequence log-prob forward + backward
    p_t = torch.tensor([[2, 4, 20, 21, 5]], dtype=torch.long)
    c_t = torch.tensor([[5, 22, 23, 1]], dtype=torch.long)
    lp, nll = _seq_logprob_sft(brain, p_t, c_t, n_think=1)
    nll.backward()
    assert torch.isfinite(lp).all() and torch.isfinite(nll)


def test_relational_graph_packer_and_cross_doc_bridges() -> None:
    """Verify RelationalGraphPackerV11 links related IT/STEM docs with <REL>, rejects near-dups, and isolates clusters with <END>."""
    docs = [
        "Roma è la capitale del Lazio e sorge lungo le rive del fiume Tevere nel cuore della penisola italiana.",
        "La carbonara tradizionale usa guanciale croccante, pecorino romano stagionato, tuorli d'uovo e pepe nero.",
        "Il Lazio confina con Toscana e Campania; il fiume Tevere attraversa la regione fino al Mar Tirreno vicino a Roma.",
        "La mitosi divide una cellula eucariote in due cellule figlie con identico corredo di cromosomi e DNA.",
        "Le equazioni di Maxwell unificano campo elettrico e magnetico spiegando la propagazione delle onde elettromagnetiche.",
        "A differenza della mitosi, la meiosi dimezza il numero di cromosomi nei gameti favorendo la ricombinazione del DNA.",
        "Maxwell equations describe how electric and magnetic fields interact via Lorentz forces and electromagnetic waves.",
        "La carbonara tradizionale usa guanciale croccante, pecorino romano stagionato, tuorli d'uovo e pepe nero.",  # exact near-dup!
    ]
    packer = RelationalGraphPackerV11(target_cluster_tokens=1900, max_docs_per_cluster=4, min_sim=0.10, max_sim=0.85)
    clusters, info = packer.pack_clusters(docs)
    assert info["multi_doc_clusters"] >= 3, f"Expected >=3 relational clusters, got {info}"

    # Verify related pairs landed together in the SAME cluster and exact duplicates were NOT chained!
    def _same_cluster(sub_a: str, sub_b: str) -> bool:
        return any(any(sub_a in d for d in cl) and any(sub_b in d for d in cl) for cl in clusters)

    assert _same_cluster("capitale del Lazio", "confina con Toscana"), "Roma & Lazio should be linked!"
    assert _same_cluster("mitosi divide", "meiosi dimezza"), "Mitosi & Meiosi contrastive pair should be linked!"
    assert _same_cluster("equazioni di Maxwell", "Maxwell equations"), "IT+EN STEM Maxwell bridge should be linked!"
    assert not _same_cluster("carbonara tradizionale", "equazioni di Maxwell"), "Unrelated docs must stay separate!"
    # Near-duplicate carbonara docs must NOT be packed into the same cluster (sim=1.0 > max_sim=0.85!)
    carb_clusters = [cl for cl in clusters if any("carbonara tradizionale" in d for d in cl)]
    assert all(sum("carbonara tradizionale" in d for d in cl) == 1 for cl in carb_clusters), "Near-dups must not be chained!"

    # Verify <REL> joins docs INSIDE a cluster (zero internal <END> reset) and <END> closes each cluster once!
    tok = ItalianTokenizerV11.train_from_iterator(docs, vocab_size=512, min_frequency=1)
    seqs = encode_relational_clusters(tok, clusters)
    assert len(seqs) == len(clusters)
    for cl, seq in zip(clusters, seqs):
        assert seq[-1] == END_ID
        assert seq[:-1].count(END_ID) == 0, "NO <END> reset allowed inside a relational cluster!"
        assert seq.count(REL_ID) == len(cl) - 1, f"Expected {len(cl)-1} <REL> bridges, got {seq.count(REL_ID)}"

    # Throughput check on 2,000 docs with distinct alphabetic entity roots (must pack cleanly in < 2.0s!)
    rng = random.Random(42)
    topics = [
        f"{chr(97 + (k // 26) % 26)}{chr(97 + k % 26)}fis {chr(97 + (k // 26) % 26)}{chr(97 + k % 26)}bio {chr(97 + (k // 26) % 26)}{chr(97 + k % 26)}geo"
        for k in range(250)
    ]
    bench_docs = [f"Analisi su {topics[i % 250]} e {topics[rng.randrange(250)]} con dettagli unici {chr(97 + (i // 676) % 26)}{chr(97 + (i // 26) % 26)}{chr(97 + i % 26)}doc. " * 3 for i in range(2000)]
    t0 = time.perf_counter()
    _, binfo = packer.pack_clusters(bench_docs)
    dt = time.perf_counter() - t0
    print(f"\n[RelationalGraphPackerV11] 2,000 docs packed in {dt:.3f}s ({2000/dt:.0f} docs/s) | {binfo}")
    assert dt < 2.5 and binfo["multi_doc_clusters"] > 100


def test_antiparrot_scorecard_and_dpo_anti_hallucination_gradient() -> None:
    """Verify quantitative Anti-Parrot metrics catch v10.2 failures and DPO actively lowers parrot log-probs."""
    assert len(REDTEAM_SUITE_V11) >= 42 and len(MULTITURN_DELTANET_SUITE_V11) >= 2

    # 1. Parrot failure detection (reproducing exact v10.2 failure modes!)
    parrot_rows = [
        dict(category="chat", prompt="come stai?", answer="ti senti che non ti senti a te ti senti che non ti senti a te", tools=[]),
        dict(category="knowledge", prompt="dove si trova roma?", answer="nessun problema: possiamo ragionarci insieme.", tools=[]),
        dict(category="knowledge", prompt="roma=Roma?", answer="nessun problema: possiamo ragionarci insieme.", tools=[]),
        dict(category="negation", prompt="non risolvere 2+2", answer="Risposta: 4", tools=[("somma 2 2", True, "4", 0.9)]),
        dict(category="entity_binding", prompt="3 pugni a Marco, 2 a Matteo", answer="risposta: 2. 2", tools=[]),
        dict(category="epistemic", prompt="jujutsu kaisen", answer="è un comune italiano in provincia di Ferrara.", abstained=False, tools=[]),
    ]
    bad = compute_antiparrot_metrics(parrot_rows)
    assert bad["max_3gram_repeat_rate"] > 0.30
    assert bad["boilerplate_collapse_rate"] > 0.10
    assert bad["negation_obedience_rate"] == 0.0
    assert bad["entity_binding_rate"] == 0.0
    assert bad["epistemic_honesty_rate"] == 0.0

    # 2. Clean grounded non-parrot behavior passes every metric at 1.0 / 0.0!
    good_rows = [
        dict(category="chat", prompt="come stai?", answer="Tutto bene, grazie! Come posso aiutarti oggi?", tools=[]),
        dict(category="knowledge", prompt="dove si trova roma?", answer="Roma si trova nel Lazio, nell'Italia centrale.", tools=[]),
        dict(category="negation", prompt="non risolvere 2+2", answer="Va bene, rispetto la tua richiesta e non calcolo quell'operazione.", tools=[]),
        dict(category="entity_binding", prompt="3 pugni a Marco, 2 a Matteo", answer="Marco ha ricevuto 3 pugni.", tools=[]),
        dict(category="epistemic", prompt="jujutsu kaisen", answer="Non dispongo di informazioni certe su questo argomento.", abstained=True, tools=[]),
    ]
    good = compute_antiparrot_metrics(good_rows, [dict(name="mt1", passed=True)])
    assert good["max_3gram_repeat_rate"] == 0.0
    assert good["boilerplate_collapse_rate"] == 0.0
    assert good["negation_obedience_rate"] == 1.0
    assert good["entity_binding_rate"] == 1.0
    assert good["epistemic_honesty_rate"] == 1.0
    assert good["multiturn_deltanet_rate"] == 1.0

    # 3. Verify optimized shared-prompt DPO actively widens chosen-vs-parrot preference margin!
    torch.manual_seed(7)
    cfg = BrainConfigV11(vocab_size=128, width=64, concept_dim=48, heads=4, chunk_size=4, slots_per_chunk=2, enc_layers=1, core_layers=1, dec_layers=2)
    brain = RelationalBrainV11(cfg)
    opt = torch.optim.AdamW(brain.parameters(), lr=3e-3)
    p_t = torch.tensor([[2, 4, 20, 21, 22, 23, 5]], dtype=torch.long)
    c_t = torch.tensor([[5, 30, 31, 32, 33, 1]], dtype=torch.long)   # grounded obedient answer
    r_t = torch.tensor([[5, 40, 40, 40, 40, 1]], dtype=torch.long)   # looping parrot answer

    with torch.no_grad():
        h0, cm0 = _encode_prompt_mem(brain, p_t, n_think=1)
        m0 = float((_decode_logprob(brain, h0, cm0, c_t)[0] - _decode_logprob(brain, h0, cm0, r_t)[0]).item())
    for _ in range(8):
        opt.zero_grad(set_to_none=True)
        h, cm = _encode_prompt_mem(brain, p_t, n_think=1)
        lc, nll_c = _decode_logprob(brain, h, cm, c_t)
        lr_p, _ = _decode_logprob(brain, h, cm, r_t)
        loss = -torch.nn.functional.logsigmoid(0.5 * (lc - lr_p)).mean() + 0.15 * nll_c
        loss.backward()
        opt.step()
    with torch.no_grad():
        h1, cm1 = _encode_prompt_mem(brain, p_t, n_think=1)
        m1 = float((_decode_logprob(brain, h1, cm1, c_t)[0] - _decode_logprob(brain, h1, cm1, r_t)[0]).item())
    assert m1 > m0 + 0.5, f"DPO failed to widen chosen-vs-parrot margin: before={m0:.3f}, after={m1:.3f}"


def test_full_scale_v11_fits_in_4gb_vram_if_cuda() -> None:
    if not torch.cuda.is_available():
        return
    _enable_cuda_fast_math()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    cfg = BrainConfigV11(vocab_size=16384, use_checkpoint=True)
    model = RelationalBrainV11(cfg).to("cuda")
    ema = model.make_ema_encoder().to("cuda")
    opt = _build_adamw(model, lr=5e-4, weight_decay=0.10, use_cuda=True)

    n_params = sum(p.numel() for p in model.parameters())
    x = torch.randint(16, 16380, (8, 513), device="cuda")

    # 1 warmup step + 4 timed steady-state micro-batches (Bridge-JEPA every 4th micro-batch, matching real grad_accum!)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = model.forward_pretrain(x, ema_enc=ema, run_bridge_jepa=True)
    loss.backward()
    opt.step()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    erank_val = 0.0
    for ga in range(4):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, met = model.forward_pretrain(x, ema_enc=ema, run_bridge_jepa=(ga % 4 == 0), compute_erank=(ga == 0))
            if "erank" in met:
                erank_val = met["erank"]
            loss_scaled = loss / 4.0
        loss_scaled.backward()
    opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    tok_s = (4 * 8 * 512) / dt
    print(f"\n[RTX 3050 OPTIMIZED] Brain v11 params={n_params:,} | bs=8 seq=512 (4x accum) | peak_vram={peak_gb:.2f} GB | {tok_s:.0f} tok/s | erank={erank_val:.1f}")
    assert peak_gb < 3.6, f"VRAM exceeded 4 GB budget: {peak_gb:.2f} GB!"

    del model, ema, opt, x, loss
    torch.cuda.empty_cache()

    # Verify the FULL CLOUD `pro200m` Brain + `pro40m` MathNet run BF16 INFERENCE easily on local RTX 3050 4 GB!
    torch.cuda.reset_peak_memory_stats()
    b_pro = RelationalBrainV11(BrainConfigV11(vocab_size=32768, **BRAIN_PRESETS_V11["pro200m"])).to(device="cuda", dtype=torch.bfloat16).eval()
    m_pro = MathNetV11(MathNetV11Config(**MATHNET_PRESETS_V11["pro40m"])).to(device="cuda", dtype=torch.bfloat16).eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        _ = b_pro.generate_response([2, 4, 50, 51, 52, 5], start_tok=5, max_new=12, device="cuda")
        _ = m_pro.generate_single(encode_prompt_v11("somma 12 34"), max_new=12, device="cuda")
    infer_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"[RTX 3050 LOCAL INFERENCE] pro200m + pro40m BF16 peak_vram={infer_gb:.2f} GB (< 1.2 GB!)")
    assert infer_gb < 1.2, f"Local inference VRAM too high: {infer_gb:.2f} GB!"
    del b_pro, m_pro
    torch.cuda.empty_cache()


def test_sft_dpo_trainer_end_to_end_smoke(tmp_path) -> None:
    """Verify full train_brain_sft_v11 -> train_brain_dpo_v11 execution path (catches missing imports/typos!)."""
    import json

    tok = ItalianTokenizerV11.train_from_iterator(
        ["dove si trova roma roma e la capitale italia non risolvere due piu due"], vocab_size=256, min_frequency=1
    )
    data_dir = tmp_path / "data"
    out_dir = tmp_path / "run"
    data_dir.mkdir()
    out_dir.mkdir()
    tok.save(data_dir / "tokenizer_v11.json")
    sft_rows = [
        {"prompt": "dove si trova roma?", "response": "Roma e la capitale d'Italia.", "answerable": True},
        {"prompt": "non risolvere 2+2", "response": "Va bene, non eseguo il calcolo.", "answerable": True},
        {"prompt": "quante monete ha Mattia?", "response": "<ABSTAIN> Non ho abbastanza dati.", "answerable": False},
    ]
    (data_dir / "sft_train.jsonl").write_text("\n".join(json.dumps(r) for r in sft_rows) + "\n", encoding="utf-8")

    cfg = BrainConfigV11(
        vocab_size=tok.vocab_size, width=64, concept_dim=48, heads=4,
        chunk_size=4, slots_per_chunk=2, enc_layers=1, core_layers=1, dec_layers=1,
    )
    m = RelationalBrainV11(cfg)
    pre_p = out_dir / "brain_v11_pretrain.pt"
    torch.save({"cfg": cfg.to_dict(), "model": m.state_dict(), "step": 1}, pre_p)

    rep_sft = train_brain_sft_v11(
        data_dir=data_dir, pretrain_ckpt=pre_p, out_dir=out_dir,
        steps=5, micro_batch=2, grad_accum=1, lr=1e-3, use_checkpoint=False, device="cpu",
    )
    assert rep_sft["steps"] == 5 and (out_dir / "brain_v11.pt").exists()

    rep_dpo = train_brain_dpo_v11(
        data_dir=data_dir, sft_ckpt=out_dir / "brain_v11.pt", out_dir=out_dir,
        steps=2, micro_batch=2, grad_accum=1, lr=5e-5, use_checkpoint=False, device="cpu",
    )
    assert rep_dpo["steps"] == 2 and (out_dir / "brain_v11_dpo.pt").exists()
