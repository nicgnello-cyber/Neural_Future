"""Unit & architectural purity tests for NeuroSleep v10 ConceptBrain, Sleep Consolidation, and Agentic Solver."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from neurosleep.vocab import PAD
from neurosleep.v9.tokenizer import BOS_FORMAL, BOS_TXT, HybridItalianTokenizer
from neurosleep.v10.agentic_solver_v10 import AgenticSolverV10
from neurosleep.v10.build_corpus_v10 import build_v10_corpus
from neurosleep.v10.concept_v10 import (
    ConceptConfigV10,
    ConceptDecoderV10,
    ConceptEncoderV10,
    ConceptWorldModelV10,
    PredictiveConceptCoreV10,
    build_multiset_copy_bank,
    concept_encoder_v10_loss,
    decode_actions_with_copy_bank_v2,
    encode_target_with_copy_bank_v2,
)
from neurosleep.v10.mathnet_v10 import MathNetV10, MathNetV10Config
from neurosleep.v10.modes import MODE_TO_ID
from neurosleep.v10.sleep_consolidation import (
    EpisodicConceptBuffer,
    run_sleep_consolidation,
)
from neurosleep.v10.train_brain_v10 import (
    train_v10_core,
    train_v10_decoder,
    train_v10_encoder,
)


class NeuroSleepV10BrainTest(unittest.TestCase):
    def _tiny_cfg(self, vocab_size: int = 256) -> ConceptConfigV10:
        return ConceptConfigV10(
            vocab_size=vocab_size, concept_dim=32, width=32, heads=2,
            enc_layers=2, n_concept_slots=4, enc_pool_heads=2,
            core_layers=2, core_loops=2, core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
            n_world_slots=8, dec_layers=2,
        )

    def test_core_v10_is_100pct_token_free_causal_with_world_memory_and_masked_span(self):
        torch.manual_seed(31)
        cfg = self._tiny_cfg()
        core = PredictiveConceptCoreV10(cfg).eval()

        # 1. ZERO vocabulary or token embedding tables inside PredictiveConceptCoreV10!
        self.assertFalse(hasattr(core, "vocab_size"))
        for name, mod in core.named_modules():
            if isinstance(mod, torch.nn.Embedding):
                self.assertLessEqual(mod.num_embeddings, 32, f"Suspicious token embedding in Core: {name}")

        # 2. Strict step-causality INCLUDING WorldStateMemory (mutating step t=3 MUST NOT leak into t=0,1,2!)
        c1 = torch.nn.functional.normalize(torch.randn(2, 6, 4, 32), dim=-1)
        c2 = c1.clone()
        c2[:, 3, :, :] = torch.nn.functional.normalize(torch.randn(2, 4, 32), dim=-1)
        with torch.no_grad():
            h1 = core.encode_context(c1, causal=True)
            h2 = core.encode_context(c2, causal=True)
        self.assertTrue(torch.allclose(h1[:, :3], h2[:, :3], atol=1e-5), "Future leakage in CoreV10 / WorldStateMemory!")

        # 3. Training losses: Next-Concept + Hard Negatives + Tool + OOD + Masked-Span Text-JEPA!
        core.train()
        vl = torch.tensor([6, 5], dtype=torch.long)
        hn = torch.nn.functional.normalize(torch.randn(2, 4, 32), dim=-1)
        tool_y = torch.tensor([[0, 1, 0, 0, 0], [0, 0, 0, 0, 0]], dtype=torch.float32)
        m_ids = torch.tensor([MODE_TO_ID["MATE"], MODE_TO_ID["INCERTO"]], dtype=torch.long)
        ood_m = torch.tensor([False, True], dtype=torch.bool)

        nc_loss, nc_met = core.forward_next_concept_loss(c1, vl, hard_neg_c=hn, tool_labels=tool_y, mode_labels=m_ids, ood_mask=ood_m)
        sp_loss, sp_met = core.forward_masked_span_loss(c1, vl, mask_ratio=0.35)
        tot = nc_loss + 0.35 * sp_loss
        self.assertTrue(torch.isfinite(tot).item())
        tot.backward()
        self.assertIsNotNone(core.world_memory.write_val.weight.grad)
        self.assertIsNotNone(core.tool_head[0].weight.grad)
        self.assertIsNotNone(core.mask_concept.grad)

        # 4. Best-of-N + Anti-Loop rollout runs cleanly
        core.eval()
        out = core.think_until_answer_v10(c1[:1, :2], max_thought_steps=4, best_of_n=2)
        self.assertEqual(out["c_final"].shape, (1, 4, 32))
        self.assertGreaterEqual(out["n_thoughts"], 1)

    def test_copy_bank_v2_number_multiplicity_and_bit_exact_decoder_kv_cache(self):
        # 1. CopyBank v2 MUST preserve duplicate numbers (`5 + 5 = 13` -> TWO '5' slots!)
        items, is_num = build_multiset_copy_bank(["5 + 5 = 13", "Marco va al cinema."])
        self.assertEqual(items.count("5"), 2, f"Expected two '5' slots, got {items}")
        self.assertIn("13", items)
        self.assertIn("marco", items)
        self.assertIn("cinema", items)
        idx_5_first = items.index("5")
        idx_cinema = items.index("cinema")
        self.assertTrue(is_num[idx_5_first])
        self.assertFalse(is_num[idx_cinema])

        tok = HybridItalianTokenizer.fit(["verifica 5 + 5 = 13", "Marco va al cinema."] * 4, target_vocab=256, min_freq=2)
        acts = encode_target_with_copy_bank_v2("verifica 5 + 5 = 13", items, tok, start_tok=BOS_FORMAL)
        V = tok.vocab_size
        copied_5_slots = [a - V for a in acts if a >= V and items[a - V] == "5"]
        self.assertEqual(len(copied_5_slots), 2)
        self.assertNotEqual(copied_5_slots[0], copied_5_slots[1], "Expected sequential consumption of duplicate number slots!")
        dec_s = decode_actions_with_copy_bank_v2(acts[1:], items, tok)
        self.assertIn("5", dec_s)
        self.assertIn("13", dec_s)

        # 2. ConceptEncoderV10 4-slot Semantic Role Grounding + Mode/OOD gradient flow
        torch.manual_seed(41)
        cfg = self._tiny_cfg(vocab_size=256)
        enc = ConceptEncoderV10(cfg)
        xa = torch.randint(0, 200, (4, 8))
        xb = torch.randint(0, 200, (4, 9))
        za_u, za_r, m_lg, o_lg = enc(xa, return_aux=True)
        zb_u, zb_r, _, _ = enc(xb, return_aux=True)
        self.assertEqual(za_u.shape, (4, 4, 32))
        r_tgts = torch.nn.functional.normalize(torch.randn(4, 4, 32), dim=-1)
        r_mask = torch.tensor([[True, True, True, True], [True, False, True, True], [False, True, False, True], [True, True, False, False]])
        e_loss, _ = concept_encoder_v10_loss(
            za_u, zb_u, za_r, zb_r,
            mode_logits=m_lg, mode_targets=torch.tensor([0, 1, 2, 5]),
            ood_logits=o_lg, ood_targets=torch.tensor([1.0, 1.0, 1.0, 0.0]),
            role_targets=r_tgts, role_mask=r_mask,
        )
        e_loss.backward()
        self.assertIsNotNone(enc.mode_head[0].weight.grad)
        self.assertIsNotNone(enc.ood_head[0].weight.grad)

        # 3. ConceptDecoderV10 zero future leakage + bit-exact KV-cache parity WITH CopyBank v2 & Mode conditioning!
        dec = ConceptDecoderV10(cfg).eval()
        with torch.no_grad():
            dec.head.weight[PAD].zero_()
            dec.copy_bias.fill_(6.0)
        c = torch.nn.functional.normalize(torch.randn(2, 4, 32), dim=-1)
        m_ids = torch.tensor([MODE_TO_ID["CHAT"], MODE_TO_ID["MATE"]], dtype=torch.long)
        w_e = torch.randn(2, 4, cfg.width + cfg.concept_dim)
        w_m = torch.tensor([[True, True, True, False], [True, True, False, False]])
        n_m = torch.tensor([[True, True, False, False], [True, False, False, False]])

        x1 = torch.tensor([[BOS_TXT, 1, 2, 3, 4, 5], [BOS_FORMAL, 6, 7, 8, 9, 1]], dtype=torch.long)
        x2 = x1.clone()
        x2[:, 4] = 25
        with torch.no_grad():
            lp1 = dec.log_probs(c, x1, m_ids, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
            lp2 = dec.log_probs(c, x2, m_ids, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
        self.assertTrue(torch.allclose(lp1[:, :4], lp2[:, :4], atol=1e-5), "Future leakage in ConceptDecoderV10!")

        g_cached = dec.generate_from_concept(c, m_ids, max_new=12, start_tok=BOS_TXT, use_cache=True, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
        g_full = dec.generate_from_concept(c, m_ids, max_new=12, start_tok=BOS_TXT, use_cache=False, word_embs=w_e, word_mask=w_m, is_num_mask=n_m)
        self.assertEqual(g_cached, g_full, "ConceptDecoderV10 KV-cache mismatch WITH CopyBank v2!")

    def test_sleep_consolidation_agentic_solver_and_3phase_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_dir = root / "data_v10"
            run_dir = root / "run_v10"
            raw_dir = root / "raw"
            raw_dir.mkdir()
            (raw_dir / "libro.txt").write_text(
                "Il vento soffia piano sopra la pianura verde. "
                "Gli alberi ondeggiano nel sole caldo del mattino. "
                "Un treno lento attraversa il vecchio ponte di pietra. "
                "I viaggiatori guardano fuori dal finestrino aperto. "
                "Il fiume scorre calmo verso il mare lontano. "
                "Le nuvole bianche si muovono nel cielo sereno.",
                encoding="utf-8",
            )
            build_v10_corpus(
                out_dir=data_dir, raw_dir=raw_dir, vocab_size=320,
                n_synth_train_clusters=48, n_synth_test_clusters=12,
                n_synth_train_chains=48, n_synth_test_chains=12,
                n_math_v10_train=24, n_math_v10_test=6,
                n_verify_train=12, n_verify_test=4,
                n_multistep_train=12, n_multistep_test=4,
                n_noop_train=12, n_noop_test=4,
                n_uncertain_train=12, n_uncertain_test=4,
                n_chat_id_train=24, book_span_len=6, offline_only=True, seed=1055,
            )

            tiny = dict(
                concept_dim=32, width=32, heads=2,
                enc_layers=2, n_concept_slots=4, enc_pool_heads=2,
                core_layers=2, core_loops=2, core_moe_experts=4, core_moe_top_k=2, core_moe_dim=32,
                n_world_slots=8, dec_layers=2,
            )
            train_v10_encoder(data_dir, run_dir, steps=3, batch_size=8, cfg_overrides=tiny, device="cpu")
            self.assertTrue((run_dir / "encoder_v10.pt").exists())

            rep_c = train_v10_core(data_dir, run_dir / "encoder_v10.pt", run_dir, steps=3, batch_size=8, device="cpu")
            self.assertTrue((run_dir / "core_v10.pt").exists())
            self.assertIn("calibration", rep_c)

            train_v10_decoder(data_dir, run_dir / "encoder_v10.pt", run_dir / "core_v10.pt", run_dir, steps=3, batch_size=8, device="cpu")
            self.assertTrue((run_dir / "world_model_v10.pt").exists())

            # Test AgenticSolverV10 + Wake buffer + Offline Sleep Consolidation!
            tok = HybridItalianTokenizer.load(data_dir / "tokenizer.json")
            pl = torch.load(run_dir / "world_model_v10.pt", map_location="cpu", weights_only=False)
            wm = ConceptWorldModelV10(ConceptConfigV10(**pl["cfg"]))
            wm.load_state_dict(pl["world_model"])
            mathnet = MathNetV10(MathNetV10Config(width=64, heads=4, enc_layers=1, core_layers=1, core_loops=1, dec_layers=1, jepa_dim=32))
            solver = AgenticSolverV10(wm, tok, mathnet=mathnet, device="cpu")

            res = solver.solve(["Come ti chiami?"], max_thought_steps=2, best_of_n=1)
            self.assertIn(res.mode, ("CHAT", "RAGIONAMENTO", "MATE", "CONOSCENZA", "INCERTO"))
            self.assertNotEqual(res.mode, "NARRATIVA", "NARRATIVA leaked into normal chat!")

            # Record Wake correction -> save/load -> run Sleep Consolidation with Fisher EWC!
            solver.record_user_correction(["Come ti chiami?"], "Mi chiamo NeuroSleep.", mode="CHAT")
            buf_path = run_dir / "sleep_buffer.pt"
            solver.wake_buffer.save(buf_path)
            buf2 = EpisodicConceptBuffer.load(buf_path)
            self.assertEqual(len(buf2), 1)

            old_replay = [(torch.nn.functional.normalize(torch.randn(3, 4, 32), dim=-1), MODE_TO_ID["MATE"]) for _ in range(6)]
            sleep_rep = run_sleep_consolidation(wm, buf2, old_replay, steps=6, batch_size=4, device="cpu")
            self.assertTrue(sleep_rep["ran"])
            self.assertIn("sleep_old_drop", sleep_rep)
            self.assertIn("sleep_new_gain", sleep_rep)


if __name__ == "__main__":
    unittest.main()
