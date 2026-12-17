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
    concept_encoder_loss,
    effective_rank,
)
from neurosleep.v9.tokenizer import BOS_TXT, HybridItalianTokenizer
from neurosleep.v9.train_v9 import _ans_match_strict, train_v9_core, train_v9_decoder, train_v9_encoder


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
        ids_num = tok.encode("somma 47671903 25", add_end=False)
        self.assertEqual(ids_num[0], SYM_TO_ID["somma"])
        self.assertEqual(ids_num[1:9], [4, 7, 6, 7, 1, 9, 0, 3])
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
            enc_layers=2, core_layers=2, core_loops=2,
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

        # Zero future-concept leakage (including through DifferentiableSlotMemory!)
        core.eval()
        c1 = torch.nn.functional.normalize(torch.randn(2, 5, 32), dim=-1)
        c2 = c1.clone()
        c2[:, 4, :] = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
        with torch.no_grad():
            h1 = core.encode_context(c1, n_cycles=2)
            h2 = core.encode_context(c2, n_cycles=2)
        self.assertTrue(torch.allclose(h1[:, :4], h2[:, :4], atol=1e-5), "Future-concept leakage in PredictiveConceptCore!")

        # Flow-Matching + Verify Head + MoE backprop check
        core.train()
        lens = torch.tensor([5, 4], dtype=torch.long)
        loss, met = core.forward_loss(c1, lens, n_cycles=2)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertIn("flow_mse", met)
        self.assertIn("verify_acc", met)
        loss.backward()
        self.assertIsNotNone(core.slot_memory.init_slots.grad)
        self.assertIsNotNone(core.flow_head.v_out.weight.grad)
        self.assertIsNotNone(core.verify_head[0].weight.grad)
        self.assertIsNotNone(core.core_alpha.grad)

        # Adaptive ODE Next-Concept Prediction + multi-step latent thinking rollout
        core.eval()
        c_hat, conf, used_cyc = core.predict_next_concept(c1[:, :3], n_flow_steps=4, min_cycles=2, max_cycles=3)
        self.assertEqual(c_hat.shape, (2, 32))
        self.assertTrue(torch.allclose(c_hat.norm(dim=-1), torch.ones(2), atol=1e-4))
        self.assertGreaterEqual(used_cyc, 2)
        self.assertLessEqual(used_cyc, 3)
        thoughts = core.think_concepts(c1[:, :3], n_thought_steps=3, n_flow_steps=4)
        self.assertEqual(len(thoughts), 3)
        self.assertEqual(thoughts[-1].shape, (2, 32))

    def test_encoder_decoder_purity_and_dense_pointer_bridge(self):
        torch.manual_seed(19)
        cfg = ConceptConfig(
            vocab_size=256, concept_dim=32, width=32, heads=2,
            enc_layers=2, core_layers=2, core_loops=2,
            core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
            n_memory_slots=4, dec_layers=2, pointer_layers=2,
        )
        # 1. ConceptEncoder InfoNCE + VICReg + Effective Rank
        enc = ConceptEncoder(cfg)
        xa = torch.randint(0, 200, (6, 10))
        xb = torch.randint(0, 200, (6, 12))
        za_u, za_r = enc(xa, return_raw=True)
        zb_u, zb_r = enc(xb, return_raw=True)
        loss, met = concept_encoder_loss(za_u, zb_u, za_r, zb_r)
        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(effective_rank(torch.cat((za_u, zb_u), dim=0)), 1.5)
        loss.backward()
        self.assertIsNotNone(enc.pool_score.weight.grad)

        # 2. ConceptDecoder zero future leakage + bit-exact KV-cache parity
        dec = ConceptDecoder(cfg).eval()
        with torch.no_grad():
            dec.head.weight[PAD].zero_()
        c = torch.nn.functional.normalize(torch.randn(2, 32), dim=-1)
        x1 = torch.tensor([[BOS_TXT, 1, 2, 3, 4, 5], [BOS_TXT, 6, 7, 8, 9, 1]], dtype=torch.long)
        x2 = x1.clone()
        x2[:, 4] = 20
        with torch.no_grad():
            o1 = dec(c, x1)
            o2 = dec(c, x2)
        self.assertTrue(torch.allclose(o1[:, :4], o2[:, :4], atol=1e-5), "Future leakage in ConceptDecoder!")
        g_cached = dec.generate_from_concept(c, max_new=12, use_cache=True)
        g_full = dec.generate_from_concept(c, max_new=12, use_cache=False)
        self.assertEqual(g_cached, g_full, "ConceptDecoder KV-cache mismatch!")

        # 3. DensePointerBridge MUST contain ZERO SparseMoEFFN modules (v8 lesson!)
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

        # Verify strict word-boundary answer matcher (zero substring false positives!)
        self.assertTrue(_ans_match_strict("Risposta: no", "no"))
        self.assertTrue(_ans_match_strict("Risposta: 34.", "34"))
        self.assertTrue(_ans_match_strict("Risposta: la lanterna si trova in osservatorio.", "in osservatorio"))
        self.assertFalse(_ans_match_strict("risposta: il forno resta tiepido .", "no"))
        self.assertFalse(_ans_match_strict("la quantità risultante vale 199 .", "9"))
        self.assertFalse(_ans_match_strict("la posizione di il serbatoio .", "si"))


if __name__ == "__main__":
    unittest.main()
