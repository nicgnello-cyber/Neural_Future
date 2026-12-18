"""Unit & architectural purity tests for NeuroSleep v9 (Concept World Model)."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

import torch

from neurosleep.models import SparseMoEFFN
from neurosleep.vocab import END, PAD, TOKEN_TO_ID as SYM_TO_ID
from neurosleep.v9.dataset import (
    V9_DOMAINS,
    audit_zero_leakage,
    generate_v9_corpus,
    sample_equivalence_cluster,
    sample_state_chain,
)
from neurosleep.v9.model import (
    ConceptConfig,
    ConceptDecoder,
    ConceptEncoder,
    ConceptWorldModel,
    DensePointerBridge,
    PredictiveConceptCore,
    build_unordered_copy_bank,
    build_unordered_word_bank,
    concept_encoder_loss,
    decode_actions_with_word_bank,
    effective_rank,
    encode_target_with_word_bank,
    slot_diversity_loss,
)
from neurosleep.v9.build_corpus_it import (
    build_real_italian_v9_corpus,
    convert_gsm8k_italian,
    convert_paws_italian,
    convert_squad_italian,
    convert_xnli_italian,
    ingest_local_txt_folder,
)
from neurosleep.v9.dual_stream import extract_clean_formal_prompt
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer
from neurosleep.v9.train_v9 import (
    _ans_match_strict,
    train_v9_core,
    train_v9_decoder,
    train_v9_encoder,
    train_v9_pointer_bridge,
)


class NeuroSleepV9Test(unittest.TestCase):
    def test_hybrid_tokenizer_atomic_digits_and_roundtrip(self):
        samples = [
            "Marco ha 4767 mele e ne regala 125 a Sara.",
            "risolvi 3 * x + 15 = 42",
            "Se piove forte, allora la strada si bagna.",
            "Tutti i mammiferi sono animali; nessun pesce è un mammifero.",
        ] * 5
        tok = HybridItalianTokenizer.fit(samples, target_vocab=320, min_freq=2)
        self.assertGreater(tok.vocab_size, 120)

        # Digits MUST NEVER be merged by BPE — every digit stays its exact 0..9 ID!
        # Unicode superscripts like ² / ³ MUST NOT crash int()!
        ids_num = tok.encode("somma 47671903 25", add_end=False)
        self.assertEqual(ids_num[0], SYM_TO_ID["somma"])
        self.assertEqual(ids_num[1:9], [4, 7, 6, 7, 1, 9, 0, 3])
        self.assertGreater(len(tok.encode("volume 12 m³ e area 5 m²")), 3)
        self.assertEqual(ids_num[9:11], [2, 5])

        # JSON save/load roundtrip preserves exact encoding & decoding
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tok.json"
            tok.save(p)
            tok2 = HybridItalianTokenizer.load(p)
            s = "Marco ha 4767 mele e ne regala 125 a Sara."
            self.assertEqual(tok.encode(s), tok2.encode(s))
            dec = tok2.decode(tok2.encode(s))
            self.assertIn("4767", dec)
            self.assertIn("125", dec)
            self.assertIn("marco", dec)

            # Consistent BPE-dropout: lossless decode, atomic digits, identical split for repeated words!
            ids_dp1 = tok2.encode("Marco porta Marco con 4767 mele.", bpe_dropout=0.45, word_dropout_seed=4242)
            ids_dp2 = tok2.encode("Marco porta Marco con 4767 mele.", bpe_dropout=0.45, word_dropout_seed=4242)
            self.assertEqual(ids_dp1, ids_dp2)
            dec_dp = tok2.decode(ids_dp1)
            self.assertIn("4767", dec_dp)
            self.assertIn("marco", dec_dp)
            self.assertIn("mele", dec_dp)

    def test_dataset_zero_leakage_across_all_6_domains(self):
        rng = random.Random(9009)
        tr_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(180)]
        te_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(90)]
        tr_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(180)]
        te_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(90)]
        audit = audit_zero_leakage(tr_cl, te_cl, tr_ch, te_ch)
        self.assertTrue(audit["passed"], f"Leakage detected: {audit}")
        self.assertEqual(audit["exact_text_overlaps"], 0)
        self.assertEqual(audit["leaked_test_entities"], [])

    def test_predictive_concept_core_is_token_free_and_strictly_causal(self):
        torch.manual_seed(9)
        cfg = ConceptConfig(
            vocab_size=256, concept_dim=32, width=32, heads=2,
            enc_layers=2, n_concept_slots=3, core_layers=2, core_loops=2,
            core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
            n_memory_slots=4, dec_layers=2, pointer_layers=2,
        )
        core = PredictiveConceptCore(cfg)

        # Architectural guarantee: ZERO vocabulary embeddings or vocab-sized output heads inside the Brain!
        for name, mod in core.named_modules():
            if isinstance(mod, torch.nn.Embedding):
                self.assertNotEqual(mod.num_embeddings, cfg.vocab_size, f"Vocab embedding leaked into Core: {name}")
            if isinstance(mod, torch.nn.Linear):
                self.assertNotEqual(mod.out_features, cfg.vocab_size, f"Vocab head leaked into Core: {name}")

        # Zero future-step leakage across multi-slot `(B, L, K, D)` concept sequences (including Slot Memory!)
        core.eval()
        c1 = torch.nn.functional.normalize(torch.randn(2, 5, 3, 32), dim=-1)
        c2 = c1.clone()
        c2[:, 4, :, :] = torch.nn.functional.normalize(torch.randn(2, 3, 32), dim=-1)
        with torch.no_grad():
            h1 = core.encode_context(c1, n_cycles=2)
            h2 = core.encode_context(c2, n_cycles=2)
        self.assertTrue(torch.allclose(h1[:, :4], h2[:, :4], atol=1e-5), "Future-concept leakage in PredictiveConceptCore!")

        # Flow-Matching + Verify Head + Stop Head + MoE backprop check
        core.train()
        lens = torch.tensor([5, 4], dtype=torch.long)
        loss, met = core.forward_loss(c1, lens, n_cycles=2, rollout_prob=1.0)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIn("flow_mse", met)
        self.assertIn("verify_acc", met)
        self.assertIn("stop_acc", met)
        loss.backward()
        self.assertIsNotNone(core.slot_memory.init_slots.grad)
        self.assertIsNotNone(core.flow_head.v_out.weight.grad)
        self.assertIsNotNone(core.verify_head[0].weight.grad)
        self.assertIsNotNone(core.stop_head[0].weight.grad)
        self.assertIsNotNone(core.core_alpha.grad)

        # Adaptive ODE Next-Concept Prediction + autonomous think_until_answer rollout on (B, L, K, D)
        core.eval()
        c_hat, conf, used_cyc = core.predict_next_concept(c1[:, :3], n_flow_steps=4, min_cycles=2, max_cycles=3)
        self.assertEqual(c_hat.shape, (2, 3, 32))
        self.assertTrue(torch.allclose(c_hat.norm(dim=-1), torch.ones(2, 3), atol=1e-4))
        self.assertGreaterEqual(used_cyc, 2)
        self.assertLessEqual(used_cyc, 3)
        thoughts = core.think_concepts(c1[:, :3], n_thought_steps=3, n_flow_steps=4)
        self.assertEqual(len(thoughts), 3)
        self.assertEqual(thoughts[-1].shape, (2, 3, 32))
        c_fin, conf_fin, tot_cyc, n_th, tr = core.think_until_answer(c1[:1, :2], max_thought_steps=3, n_flow_steps=4)
        self.assertEqual(c_fin.shape, (1, 3, 32))
        self.assertGreaterEqual(n_th, 1)
        self.assertLessEqual(n_th, 3)
        self.assertEqual(len(tr), n_th)

    def test_encoder_decoder_purity_and_dense_pointer_bridge(self):
        torch.manual_seed(19)
        cfg = ConceptConfig(
            vocab_size=256, concept_dim=32, width=32, heads=2,
            enc_layers=2, n_concept_slots=3, core_layers=2, core_loops=2,
            core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
            n_memory_slots=4, dec_layers=2, pointer_layers=2,
        )
        # 1. Multi-Slot ConceptEncoder InfoNCE + VICReg + Slot Orthogonality + Effective Rank
        enc = ConceptEncoder(cfg)
        xa = torch.randint(0, 200, (6, 10))
        xb = torch.randint(0, 200, (6, 12))
        za_u, za_r = enc(xa, return_raw=True)
        zb_u, zb_r = enc(xb, return_raw=True)
        self.assertEqual(za_u.shape, (6, 3, 32))
        loss, met = concept_encoder_loss(za_u, zb_u, za_r, zb_r)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(effective_rank(torch.cat((za_u, zb_u), dim=0)), 1.5)
        self.assertGreaterEqual(float(slot_diversity_loss(za_u).item()), 0.0)
        loss.backward()
        self.assertIsNotNone(enc.pool_score.weight.grad)
        self.assertIsNotNone(enc.slot_queries.grad)

        # 2. Multi-Slot ConceptDecoder zero future leakage + bit-exact KV-cache parity (BOS_TXT & BOS_FORMAL!)
        dec = ConceptDecoder(cfg).eval()
        with torch.no_grad():
            dec.head.weight[PAD].zero_()
        c = torch.nn.functional.normalize(torch.randn(2, 3, 32), dim=-1)
        x1 = torch.tensor([[BOS_TXT, 1, 2, 3, 4, 5], [BOS_TXT, 6, 7, 8, 9, 1]], dtype=torch.long)
        x2 = x1.clone()
        x2[:, 4] = 20
        with torch.no_grad():
            o1 = dec(c, x1)
            o2 = dec(c, x2)
        self.assertTrue(torch.allclose(o1[:, :4], o2[:, :4], atol=1e-5), "Future leakage in ConceptDecoder!")
        g_cached = dec.generate_from_concept(c, max_new=12, use_cache=True)
        g_full = dec.generate_from_concept(c, max_new=12, use_cache=False)
        self.assertEqual(g_cached, g_full, "ConceptDecoder KV-cache mismatch (no copy)!")

        # 2b. Unordered Whole-Word Copy Bank is 100% permutation-invariant + lossless roundtrip + bit-exact KV-cache!
        wb1 = build_unordered_word_bank([
            "Edoardo entra in osservatorio portando la lanterna.",
            "Edoardo va in serra.",
        ])
        wb2 = build_unordered_word_bank([
            "Edoardo va in serra.",
            "Edoardo entra in osservatorio portando la lanterna.",
        ])
        self.assertEqual(wb1, wb2, "Whole-Word Copy Bank leaked sentence order!")
        self.assertIn("osservatorio", wb1)
        self.assertIn("lanterna", wb1)
        self.assertIn("serra", wb1)

        tok_mini = HybridItalianTokenizer.fit([
            "Risposta: la lanterna si trova in osservatorio.",
            "Edoardo va in serra.",
        ] * 3, target_vocab=256, min_freq=2)
        acts = encode_target_with_word_bank("Risposta: la lanterna si trova in osservatorio.", wb1, tok_mini)
        self.assertTrue(any(a >= tok_mini.vocab_size for a in acts), "Expected whole-word COPY action!")
        dec_txt = decode_actions_with_word_bank(acts[1:], wb1, tok_mini)
        self.assertIn("lanterna", dec_txt)
        self.assertIn("osservatorio", dec_txt)

        # Bit-exact KV-cache parity WITH Whole-Word Copy Bank (including COPY_WORD action feedback!)
        w_embs = torch.randn(2, 5, cfg.width + cfg.concept_dim)
        w_mask = torch.tensor([[True, True, True, False, False], [True, True, False, False, False]])
        # Force high copy_bias so decoder genuinely picks COPY_WORD actions during KV-cache parity test!
        with torch.no_grad():
            dec.copy_bias.fill_(8.0)
        gc_cached = dec.generate_from_concept(c, max_new=12, use_cache=True, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_FORMAL)
        gc_full = dec.generate_from_concept(c, max_new=12, use_cache=False, word_embs=w_embs, word_mask=w_mask, start_tok=BOS_FORMAL)
        self.assertEqual(gc_cached, gc_full, "ConceptDecoder KV-cache mismatch WITH Whole-Word Copy Bank (BOS_FORMAL)!")
        self.assertTrue(any(tid >= cfg.vocab_size for seq in gc_cached for tid in seq), "Copy actions were not exercised!")

        # 3. DensePointerBridge MUST contain ZERO SparseMoEFFN modules (v8 lesson!) + exact token generation
        bridge = DensePointerBridge(cfg).eval()
        self.assertFalse(any(isinstance(m, SparseMoEFFN) for m in bridge.modules()))
        h = torch.randn(2, 10, 32)
        pfx = torch.tensor([5, 6], dtype=torch.long)
        h_mut = h.clone()
        h_mut[:, 8, :] += 10.0
        with torch.no_grad():
            b1 = bridge(h, pfx, concept_cond=c)
            b2 = bridge(h_mut, pfx, concept_cond=c)
        self.assertTrue(torch.allclose(b1[:, :8], b2[:, :8], atol=1e-5), "Future leakage in DensePointerBridge!")
        gen_b = bridge.generate_exact([1, 2, 3, 4], concept_cond=c[:1], max_new=6)
        self.assertGreater(len(gen_b), 0)

    def test_end_to_end_3phase_v9_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data_v9"
            run_dir = root / "run_v9"
            meta = generate_v9_corpus(
                data_dir,
                n_train_clusters=60, n_test_clusters=24,
                n_train_chains=60, n_test_chains=24,
                seed=77,
            )
            self.assertTrue(meta["audit"]["passed"])
            self.assertTrue((data_dir / "human_ood.jsonl").exists())

            tiny_cfg = dict(
                concept_dim=32, width=32, heads=2,
                enc_layers=2, core_layers=2, core_loops=2,
                core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
                n_memory_slots=4, dec_layers=2, pointer_layers=2,
            )
            rep_e = train_v9_encoder(data_dir, run_dir, steps=3, batch_size=12, cfg_overrides=tiny_cfg, device="cpu")
            self.assertTrue((run_dir / "encoder.pt").exists())
            self.assertIn("effective_rank", rep_e["eval_test"])

            rep_c = train_v9_core(data_dir, run_dir / "encoder.pt", run_dir, steps=3, batch_size=12, device="cpu")
            self.assertTrue((run_dir / "core.pt").exists())
            self.assertIn("final_cos", rep_c["eval_test"])

            rep_d = train_v9_decoder(
                data_dir, run_dir / "encoder.pt", run_dir / "core.pt", run_dir,
                steps=3, batch_size=12, device="cpu",
            )
            self.assertTrue((run_dir / "world_model.pt").exists())
            self.assertGreater(len(rep_d["e2e_samples"]), 0)
            self.assertIn("z_shuffled_ablation_acc", rep_d)
            self.assertIn("e2e_autonomous_multistep_acc", rep_d)
            self.assertIn("formal_translation_eval", rep_d)

            rep_b = train_v9_pointer_bridge(
                data_dir, run_dir / "world_model.pt", run_dir,
                steps=3, batch_size=12, device="cpu",
            )
            self.assertTrue((run_dir / "bridge_report.json").exists())
            self.assertIn("e2e_dual_stream_test_acc", rep_b)

        # Verify strict word-boundary answer matcher (zero substring false positives!)
        self.assertTrue(_ans_match_strict("Risposta: no", "no"))
        self.assertTrue(_ans_match_strict("Risposta: 34.", "34"))
        self.assertTrue(_ans_match_strict("Risposta: la lanterna si trova in osservatorio.", "in osservatorio"))
        self.assertFalse(_ans_match_strict("risposta: il forno resta tiepido .", "no"))
        self.assertFalse(_ans_match_strict("la quantità risultante vale 199 .", "9"))
        self.assertFalse(_ans_match_strict("la posizione di il serbatoio .", "si"))
        self.assertFalse(_ans_match_strict("risposta: -9", "9"))
        self.assertTrue(_ans_match_strict("risposta: -9", "-9"))

        # Verify formal query extractor NEVER leaks precomputed answers and prioritizes full equations!
        self.assertEqual(
            extract_clean_formal_prompt([
                "Problema: il quintuplo di un numero diminuito di 29 vale 51.",
                "Forma simbolica: risolvi 5 * x - 29 = 51",
                "Divido per il coefficiente 5: dividi 80 5 = 16.",
            ]),
            "risolvi 5 * x - 29 = 51",
        )
        self.assertEqual(
            extract_clean_formal_prompt(["Stato finale: sottrai 82 48 = 34 cristalli."]),
            "sottrai 82 48",
        )
        self.assertIsNone(extract_clean_formal_prompt(["Edoardo entra in osservatorio portando la lanterna."]))
        # Informal prose starting with formal keyword must NOT bypass neural BOS_FORMAL!
        self.assertIsNone(extract_clean_formal_prompt(["somma 2 + 2"]))
        self.assertIsNone(extract_clean_formal_prompt(["dividi 20 per 4"]))
        self.assertEqual(extract_clean_formal_prompt(["somma 2 2"]), "somma 2 2")
        self.assertEqual(extract_clean_formal_prompt(["risolvi 2 * x = 1"]), "risolvi 2 * x = 1")

    def test_real_italian_corpus_builder_and_leakage_guard(self):
        # 1. PAWS-X Italian converter (paraphrases + hard negatives)
        pcl, pch = convert_paws_italian([
            {"sentence1": "Il fiume scorre verso nord.", "sentence2": "Verso nord scorre il fiume.", "label": 1},
            {"sentence1": "Il cane insegue il gatto.", "sentence2": "Il gatto insegue il cane.", "label": 0},
        ], "train")
        self.assertEqual(len(pcl), 1)
        self.assertEqual(len(pch), 2)
        self.assertEqual(pch[0]["answer"], "si")
        self.assertEqual(pch[1]["answer"], "no")

        # 2. XNLI Italian converter (entailment / neutral / contradiction)
        xcl, xch = convert_xnli_italian([
            {"premise": "Un bambino corre nel parco.", "hypothesis": "Una persona si muove all'aperto.", "label": 0},
            {"premise": "Un bambino corre nel parco.", "hypothesis": "Il bambino mangia una pizza.", "label": 1},
            {"premise": "Un bambino corre nel parco.", "hypothesis": "Nessuno si trova nel parco.", "label": 2},
        ], "train")
        self.assertEqual(len(xcl), 1)
        self.assertEqual([c["answer"] for c in xch], ["si", "non determinabile", "no"])

        # 3. SQuAD-it converter
        sch = convert_squad_italian([{
            "context": "Roma fu fondata secondo la tradizione nel 753 a.C. sul colle Palatino. La città divenne poi capitale dell'Impero.",
            "question": "In quale anno fu fondata Roma?",
            "answers": {"text": ["753 a.C."]},
        }], "train")
        self.assertEqual(len(sch), 1)
        self.assertEqual(sch[0]["answer"], "753 a.C.")

        # 4. GSM8K Italian converter (strips <<...>> calculator tags cleanly)
        gch = convert_gsm8k_italian([{
            "question": "Sara compra 3 libri da 12 euro ciascuno. Quanto spende in totale?",
            "answer": "Spende 3 * 12 = <<3*12=36>>36 euro in totale.\n#### 36",
        }], "train")
        self.assertEqual(len(gch), 1)
        self.assertEqual(gch[0]["answer"], "36")
        self.assertNotIn("<<", " ".join(gch[0]["steps"]))

        # 5. Offline full builder + local .txt ingestion + strict forbidden test-entity leakage filter!
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            raw_dir = root / "raw_it"
            out_dir = root / "out_real"
            raw_dir.mkdir()
            # Include one clean paragraph and one poisoned with held-out synthetic test entity "Valeria" / "osservatorio"
            (raw_dir / "storia.txt").write_text(
                "Il vento soffia forte sopra la collina verde. "
                "Gli uccelli volano alti nel cielo azzurro. "
                "I pescatori rientrano nel piccolo porto calmo. "
                "La sera porta un silenzio dolce sulle case. "
                "Valeria entra in osservatorio con la lanterna accesa. "
                "Il cielo notturno brilla pieno di stelle lontane. "
                "Un treno passa lentamente lungo la valle. "
                "Le luci del borgo si riflettono sul lago.",
                encoding="utf-8",
            )
            # Also verify real PDF ingestion (with hyphenated line break + page number cleanup!)
            import pymupdf
            pdf_doc = pymupdf.open()
            page = pdf_doc.new_page()
            page.insert_text(
                (50, 72),
                "Il metodo scienti-\nfico nasce dall'osservazione attenta dei fenomeni.\n"
                "Ogni ipotesi deve essere verificata con esperimenti ripetibili.\n"
                "I dati raccolti permettono di costruire teorie coerenti.\n"
                "Quando un risultato contraddice la teoria occorre aggiornarla.\n12\n",
            )
            pdf_doc.save(str(raw_dir / "manuale.pdf"))
            pdf_doc.close()

            loc_tr, loc_te = ingest_local_txt_folder(raw_dir)
            self.assertGreater(len(loc_tr), 1)
            self.assertTrue(any("scientifico" in " ".join(c["steps"]) for c in loc_tr))

            rep = build_real_italian_v9_corpus(
                out_dir=out_dir,
                raw_dir=raw_dir,
                vocab_size=512,
                n_synth_train_clusters=60,
                n_synth_test_clusters=24,
                n_synth_train_chains=60,
                n_synth_test_chains=24,
                offline_only=True,
                seed=123,
            )
            self.assertTrue(rep["synthetic_audit"]["passed"])
            self.assertEqual(rep["full_leaked_test_entities"], [])
            self.assertTrue((out_dir / "chains_test_synth.jsonl").exists())
            self.assertTrue((out_dir / "tokenizer.json").exists())


if __name__ == "__main__":
    unittest.main()
