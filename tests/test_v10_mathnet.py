"""Unit & architectural purity tests for MathNet v10 (100% Dense + Math-JEPA + Verifier + GRPO)."""
from __future__ import annotations

import copy
import random
import tempfile
import unittest
from pathlib import Path

import torch

from neurosleep.models import SparseMoEFFN
from neurosleep.vocab import ID_TO_TOKEN as BASE_ID_TO_TOKEN
from neurosleep.v10.math_dataset_v10 import (
    ALL_V10_MATH_TASKS,
    corrupt_answer_hard_negative,
    sample_equivalent_pair_v10,
    sample_v10_math_example,
)
from neurosleep.v10.mathnet_v10 import MathNetV10, MathNetV10Config
from neurosleep.v10.train_math_v10 import train_mathnet_v10, train_mathnet_v10_grpo
from neurosleep.v10.verifier_v10 import verify_formal_answer
from neurosleep.v10.vocab_v10 import (
    ID_TO_TOKEN_V10,
    decode_tokens_v10,
    encode_example_v10,
    encode_prompt_v10,
)


class MathNetV10Test(unittest.TestCase):
    def test_vocab_backward_compat_and_oracle_coverage_all_27_tasks(self):
        # 1. Exact ID backward compatibility 0..116
        self.assertEqual(ID_TO_TOKEN_V10[:len(BASE_ID_TO_TOKEN)], BASE_ID_TO_TOKEN)

        # 2. Every single one of the 27 task families encodes, decodes, and passes deterministic oracle 100%!
        rng = random.Random(1010)
        for task in ALL_V10_MATH_TASKS:
            for _ in range(8):
                ex = sample_v10_math_example(rng, task=task, max_digits=5)
                ids, pfx = encode_example_v10(ex["prompt"], ex["scratchpad"], ex["answer"])
                self.assertGreater(pfx, 1)
                self.assertGreater(len(ids), pfx)
                decoded = decode_tokens_v10(ids[pfx:], show_work=False)
                if task == "logica":
                    self.assertEqual(decoded, ex["answer"])
                else:
                    vr = verify_formal_answer(ex["prompt"], decoded)
                    self.assertTrue(vr.ok, f"Oracle failed on task={task} prompt={ex['prompt']} decoded={decoded}: {vr}")

                # Hard negative MUST differ from exact answer!
                hn = corrupt_answer_hard_negative(ex["answer"], rng)
                self.assertNotEqual(hn.strip().lower(), ex["answer"].strip().lower())

        # Equivalent pairs encode cleanly
        for _ in range(15):
            pa, pb = sample_equivalent_pair_v10(rng)
            self.assertGreater(len(pa), 2)
            self.assertGreater(len(pb), 2)

    def test_dense_purity_zero_future_leakage_and_bit_exact_kv_cache(self):
        torch.manual_seed(23)
        cfg = MathNetV10Config(width=64, heads=4, enc_layers=2, core_layers=2, core_loops=2, dec_layers=2, jepa_dim=32)
        model = MathNetV10(cfg).eval()

        # 1. Strictly 100% DENSE — ZERO SparseMoEFFN modules!
        self.assertFalse(any(isinstance(m, SparseMoEFFN) for m in model.modules()))

        # 2. Strictly causal on answer positions (zero future leakage!)
        p_ids = encode_prompt_v10("calcola ( 3 + 5 ) * 2")
        ans_ids = [1, 6, 15, 1, 6, 13]
        x1 = torch.tensor([p_ids + ans_ids], dtype=torch.long)
        x2 = x1.clone()
        pfx = torch.tensor([len(p_ids)], dtype=torch.long)
        # Mutate token at index pfx + 3 -> positions <= pfx + 2 MUST be bit-identical!
        x2[0, len(p_ids) + 3] = 9
        with torch.no_grad():
            o1 = model(x1, prefix_lens=pfx)
            o2 = model(x2, prefix_lens=pfx)
        self.assertTrue(
            torch.allclose(o1[:, :len(p_ids) + 3], o2[:, :len(p_ids) + 3], atol=1e-5),
            "Future leakage detected in MathNetV10!",
        )

        # 3. Bit-exact KV-cache parity (`use_cache=True` == `use_cache=False`)!
        g_cached = model.generate_single(p_ids, max_new=14, temperature=0.0, use_cache=True, device="cpu")
        g_full = model.generate_single(p_ids, max_new=14, temperature=0.0, use_cache=False, device="cpu")
        self.assertEqual(g_cached, g_full, "MathNetV10 static KV-cache mismatch!")

        # 4. Best-of-N neural verified generation returns valid probability
        seq_v, conf_v = model.generate_verified(p_ids, max_new=10, best_of_n=2, rerank_threshold=1.1, device="cpu")
        self.assertGreater(len(seq_v), 0)
        self.assertGreaterEqual(conf_v, 0.0)
        self.assertLessEqual(conf_v, 1.0)

        # 5. Math-JEPA + Algebraic-Equivalence + Verifier gradients flow cleanly
        model.train()
        ema = copy.deepcopy(model).eval().requires_grad_(False)
        h_norm, _ = model.forward_hidden(x1, prefix_lens=pfx)
        hp, ha = model.pool_prompt_and_answer(h_norm, x1, pfx)
        with torch.no_grad():
            he, _ = ema.forward_hidden(x1, prefix_lens=pfx)
            _, ha_e = ema.pool_prompt_and_answer(he, x1, pfx)
            za_e = ema.jepa_proj(ha_e)
        j_loss, _ = model.jepa_latent_step_loss(hp, za_e)
        eq_loss, _ = model.algebraic_equivalence_loss(
            torch.tensor([encode_prompt_v10("somma 12 34"), encode_prompt_v10("moltiplica 13 27")]),
            torch.tensor([encode_prompt_v10("somma 34 12"), encode_prompt_v10("moltiplica 27 13")]),
            ema,
        )
        v_logit = model.score_verification(hp, ha)
        tot = j_loss + eq_loss + torch.nn.functional.binary_cross_entropy_with_logits(v_logit, torch.ones_like(v_logit))
        tot.backward()
        self.assertIsNotNone(model.jepa_predictor[0].weight.grad)
        self.assertIsNotNone(model.verifier_head[0].weight.grad)

    def test_2stage_sft_jepa_verifier_and_grpo_smoke_cpu(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "math_v10_smoke"
            tiny = dict(width=64, heads=4, enc_layers=2, core_layers=2, core_loops=2, dec_layers=2, jepa_dim=32)
            rep1 = train_mathnet_v10(
                out_dir=out_dir, steps=4, batch_size=8, max_digits=3,
                cfg_overrides=tiny, seed=11, device="cpu",
            )
            self.assertTrue((out_dir / "mathnet_v10.pt").exists())
            self.assertIn("verifier_calibration", rep1["eval"])

            rep2 = train_mathnet_v10_grpo(
                ckpt_path=out_dir / "mathnet_v10.pt", out_dir=out_dir,
                steps=2, group_size=2, max_digits=3, seed=11, device="cpu",
            )
            self.assertTrue((out_dir / "mathnet_v10_grpo.pt").exists())
            self.assertIn("mean_reward", rep2)


if __name__ == "__main__":
    unittest.main()
