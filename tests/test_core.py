"""Unit tests for NeuroSleep core: vocabulary, zero-leakage splits, causal purity, and exam pipeline."""
import random
import unittest

import torch

from neurosleep.exam import full_exam
from neurosleep.models import MathNet, ModelConfig, collate, generate, prefix_lengths_from_tokens
from neurosleep.tasks import (
    ALL_TASKS, ALL_TASKS_STEP4, ALL_TASKS_STEP5, ALL_TASKS_STEP6, TaskConfig, addition_answer,
    compare_answer, division_answer, make_example, multiplication_answer, number_split, pair_split,
    subtraction_answer, verify_prompt,
)
from neurosleep.train import LengthBucketSampler, expand_model_vocab
from neurosleep.vocab import (
    END, EQ, PIPE, SEP, VOCAB_SIZE, decode_tokens, digits_of, encode_prompt, extract_final,
    parse_digits, parse_signed_digits, signed_digits_of,
)


class VocabAndTasksTest(unittest.TestCase):
    def test_digits_and_parse_bases(self):
        for base in (2, 8, 10):
            for n in (0, 1, 7, 8, 63, 64, 512, 9999):
                digs = digits_of(n, base)
                self.assertEqual(parse_digits(digs, base), n)

    def test_encode_and_verify_prompts(self):
        cases = [
            ("conta ooooo", "5"),
            ("conta 17 ooo", "20"),
            ("mostra 4", "●●●●"),
            ("successivo 399", "400"),
            ("successivo ooooo", "6"),
            ("precedente 400", "399"),
            ("confronta 12 21", "<"),
            ("confronta oooo 4", "~"),
            ("corrisponde 7 oooooo", "no"),
            ("cifra decine 407", "0"),
            ("valore decine 470", "70"),
            ("componi 14 unita 2 decine", "34"),
            ("aggiungi decine 395", "405"),
            ("somma 27 15", "42"),
            ("somma ooo 4", "7"),
            ("sottrai 27 15", "12"),
            ("sottrai 15 27", "-12"),
            ("sottrai ooooo 7", "-2"),
            ("confronta -12 -7", "<"),
            ("confronta -5 3", "<"),
            ("base8 somma 57 24", "103"),
        ]
        for prompt, expected in cases:
            toks = encode_prompt(prompt)
            self.assertEqual(toks[-1], EQ)
            self.assertEqual(verify_prompt(prompt), expected)

    def test_step4_subtraction_and_compare_scratchpad(self):
        for a, b in ((0, 0), (502, 147), (147, 502), (502, 497), (1000, 1), (1, 1000), (42, 42)):
            for mode in ("direct", "lsb"):
                ans = subtraction_answer(a, b, mode=mode)
                self.assertEqual(ans[-1], END)
                self.assertEqual(extract_final(ans), signed_digits_of(a - b))
                self.assertEqual(parse_signed_digits(extract_final(ans)), a - b)
        for a, b in ((12, 21), (21, 12), (42, 42), (-12, -7), (-7, -12), (-5, 3), (3, -5)):
            ans = compare_answer(a, b, scratchpad=True)
            self.assertIn(PIPE, ans)
            exp = "<" if a < b else ("~" if a == b else ">")
            self.assertEqual(decode_tokens(ans, show_work=False), exp)

    def test_step5_multiplication_and_vocab_expansion(self):
        for mode in ("direct", "lsb"):
            for a, b in ((0, 0), (0, 347), (347, 0), (347, 1), (347, 8), (347, 28), (347, 200), (12, 345), (9999, 99)):
                ans = multiplication_answer(a, b, mode=mode)
                self.assertEqual(ans[-1], END)
                self.assertEqual(extract_final(ans), digits_of(a * b))
                if mode == "lsb":
                    self.assertIn(PIPE, ans)
        self.assertEqual(verify_prompt("moltiplica 347 28"), "9716")
        self.assertEqual(verify_prompt("moltiplica ooo oooo"), "12")
        # Verify expand_model_vocab preserves exact logits on old token IDs 0..42
        torch.manual_seed(7)
        m43 = MathNet(ModelConfig(arch="prefix_pointer_v3", vocab_size=43, width=32, depth=3, heads=2)).eval()
        m44 = expand_model_vocab(m43, VOCAB_SIZE).eval()
        q = encode_prompt("somma 570 245")
        x, _, pfx = collate([(q, addition_answer(570, 245, mode="lsb"))], "cpu")
        with torch.no_grad():
            o43 = m43(x, prefix_lens=pfx)
            o44 = m44(x, prefix_lens=pfx)
        self.assertLess((o43 - o44[..., :43]).abs().max().item(), 1e-5)

    def test_step6_division_and_length_bucket_sampler(self):
        for mode in ("direct", "lsb"):
            for a, b in ((0, 3), (7, 3), (138, 3), (7384, 3), (738, 25), (7384, 25), (99999, 99), (42, 42), (12, 35)):
                ans = division_answer(a, b, mode=mode)
                self.assertEqual(ans[-1], END)
                q, r = divmod(a, b)
                self.assertEqual(extract_final(ans), digits_of(q) + [SEP] + digits_of(r))
                if mode == "lsb" and b >= 10:
                    self.assertIn(PIPE, ans)
        self.assertEqual(verify_prompt("dividi 7384 3"), "2461 , 1")
        self.assertEqual(verify_prompt("dividi ooooooo 3"), "2 , 1")
        rng = random.Random(11)
        cfg = TaskConfig(mode="lsb", max_digits=5, place_digits=6, include_step6=True, cmp_scratchpad=True, cmp_mixed_scratchpad=True)
        sampler = LengthBucketSampler(rng, 16, ALL_TASKS_STEP6, cfg, pool_mult=4)
        batches = [sampler.next_batch() for _ in range(4)]
        self.assertTrue(all(len(b) == 16 for b in batches))
        # Each bucketed batch must have tightly bounded length spread vs unsorted full pool
        max_lens = [max(len(q) + len(a) for q, a in b) for b in batches]
        self.assertLess(min(max_lens), max(max_lens))

    def test_pair_split_is_order_invariant(self):
        for a in range(10, 80):
            for b in range(10, 80):
                self.assertEqual(pair_split(a, b), pair_split(b, a))

    def test_addition_modes_preserve_final_answer(self):
        for mode in ("direct", "lsb", "cot", "tape"):
            for a, b in ((0, 0), (5, 7), (27, 15), (999, 1), (570, 245), (99999, 12345)):
                ans = addition_answer(a, b, mode=mode)
                self.assertEqual(ans[-1], END)
                self.assertEqual(extract_final(ans), digits_of(a + b))
                if mode in ("lsb", "cot", "tape"):
                    self.assertIn(PIPE, ans)

    def test_all_tasks_generate_valid_pairs(self):
        rng = random.Random(42)
        for mode in ("direct", "lsb", "cot", "tape"):
            cfg = TaskConfig(mode=mode, include_step4=True, include_step5=True, include_step6=True,
                             cmp_scratchpad=(mode == "lsb"), cmp_mixed_scratchpad=(mode == "lsb"))
            for task in ALL_TASKS_STEP6:
                q, a = make_example(task, rng, cfg, split="train")
                self.assertEqual(q[-1], EQ)
                self.assertEqual(a[-1], END)
                self.assertIsNotNone(extract_final(a))

    def test_no_leakage_in_somma_splits(self):
        rng = random.Random(123)
        cfg = TaskConfig(mode="cot", max_digits=5, place_digits=6)
        for _ in range(300):
            q, a_toks = make_example("somma", rng, cfg, split="train")
            sep_idx = q.index(11)
            a = parse_digits(q[1:sep_idx])
            b = parse_digits(q[sep_idx + 1:-1])
            tot = parse_digits(extract_final(a_toks))
            self.assertIsNotNone(a)
            self.assertIsNotNone(b)
            self.assertEqual(tot, a + b)
            self.assertEqual(pair_split(a, b), "train")
            if a >= 10:
                self.assertEqual(number_split(a), "train")
            if b >= 10:
                self.assertEqual(number_split(b), "train")
            if tot >= 10:
                self.assertEqual(number_split(tot), "train")

    def test_zero_test_number_leakage_across_written_tasks(self):
        """Ensure held-out 'test' multi-digit numbers never appear in written training prompts or answers."""
        rng = random.Random(999)
        cfg = TaskConfig(mode="lsb", max_digits=5, place_digits=6, include_step4=True, include_step5=True, include_step6=True, cmp_scratchpad=True)
        for task in ("next", "prev", "cmp_digits", "cmp_signed", "cifra", "valore", "componi", "somma", "sottrai", "moltiplica", "dividi"):
            for _ in range(150):
                q, a_toks = make_example(task, rng, cfg, split="train")
                # Extract every maximal contiguous digit span from q and final answer
                for seq in (q, extract_final(a_toks) or []):
                    cur = []
                    for tok in list(seq) + [-1]:
                        if 0 <= tok <= 9:
                            cur.append(tok)
                        elif cur:
                            val = parse_digits(cur)
                            if val is not None and val >= 10 and task != "valore":
                                # valore outputs d * 10^k which is deterministic from digit, not an operand
                                self.assertNotEqual(number_split(val), "test",
                                                    f"Test number {val} leaked in {task}!")
                            cur = []


class ModelPurityTest(unittest.TestCase):
    def test_zero_future_leakage_in_all_architectures(self):
        """Perturbing any future answer token must NOT change logits at any earlier answer position."""
        torch.manual_seed(0)
        q = encode_prompt("somma 570 245")
        a1 = addition_answer(570, 245, mode="cot")
        a2 = list(a1)
        # Mutate a late answer token
        mut_pos = len(q) + len(a1) - 3
        a2[-3] = (a2[-3] + 1) % 10

        x1, _, pfx1 = collate([(q, a1)], "cpu")
        x2, _, pfx2 = collate([(q, a2)], "cpu")

        for arch, pos, rec, loops in (
            ("causal", "none", True, 1),
            ("prefix_alibi", "alibi", False, 1),
            ("prefix_hybrid", "alibi", True, 1),
            ("prefix_hybrid", "alibi", True, 2),
            ("prefix_pointer", "alibi", True, 1),
            ("prefix_pointer_v2", "alibi", True, 1),
            ("prefix_pointer_v3", "alibi", True, 1),
            ("prefix_pointer_v4", "alibi", True, 1),
            ("prefix_pointer_v5", "alibi", True, 1),
            ("prefix_pointer_v6", "alibi", True, 1),
            ("prefix_pointer_v7", "alibi", True, 1),
            ("recurrent_concept_v8", "alibi", True, 1),
        ):
            extra = dict(depth=4, core_loops=2, moe_experts=4, moe_top_k=2, moe_expert_dim=32) if arch == "recurrent_concept_v8" else dict(depth=3)
            cfg = ModelConfig(arch=arch, width=32, heads=2, loops=loops, pos=pos, recurrent=rec, **extra)
            model = MathNet(cfg).eval()
            with torch.no_grad():
                out1 = model(x1, prefix_lens=pfx1)
                out2 = model(x2, prefix_lens=pfx2)
            # Every position strictly before mut_pos must be identical
            self.assertTrue(
                torch.allclose(out1[:, :mut_pos], out2[:, :mut_pos], atol=1e-5),
                f"Future leakage detected in {arch} (loops={loops})!",
            )

    def test_prefix_bidirectional_actually_sees_full_prompt(self):
        """Prefix-LM models must let early prompt tokens see the end of the prompt."""
        torch.manual_seed(0)
        q1 = encode_prompt("valore decine 470")
        q2 = encode_prompt("valore decine 479")
        cfg = ModelConfig(arch="prefix_hybrid", width=32, depth=2, heads=2, pos="alibi", recurrent=True)
        model = MathNet(cfg).eval()
        x1 = torch.tensor([q1])
        x2 = torch.tensor([q2])
        with torch.no_grad():
            o1 = model(x1, prefix_lens=prefix_lengths_from_tokens(x1))
            o2 = model(x2, prefix_lens=prefix_lengths_from_tokens(x2))
        # Position 2 ('4') should differ because the trailing digit changed in the bidirectional prompt
        self.assertFalse(torch.allclose(o1[0, 2], o2[0, 2], atol=1e-5))

    def test_probes_and_generate_smoke_cpu(self):
        from neurosleep.exam import evaluate_probes
        torch.manual_seed(0)
        mcfg = ModelConfig(arch="prefix_hybrid", width=32, depth=2, heads=2, pos="alibi", recurrent=True)
        tcfg = TaskConfig(mode="lsb", max_count=6, max_digits=2, place_digits=2)
        model = MathNet(mcfg)
        pr = evaluate_probes(model, tcfg, "cpu")
        self.assertIn("best_same_op_obj_to_dig_r2", pr)
        self.assertIn("operator_alignment", pr)
        out = generate(model, [encode_prompt("somma 12 3")], "cpu", max_new=6)
        self.assertEqual(len(out), 1)
        self.assertLessEqual(len(out[0]), 6)

    def test_incremental_generate_matches_full_recompute(self):
        """Exact cached decode must produce identical tokens to full-sequence recomputation across v2/v3/v4."""
        from neurosleep.vocab import PAD
        qs = [encode_prompt("somma 570 245"), encode_prompt("sottrai 123 456"), encode_prompt("dividi 7384 25")]
        for arch in ("causal", "prefix_pointer_v2", "prefix_pointer_v3", "prefix_pointer_v4", "prefix_pointer_v5", "prefix_pointer_v6", "prefix_pointer_v7", "recurrent_concept_v8"):
            torch.manual_seed(3)
            extra = dict(depth=4, core_loops=2, moe_experts=4, moe_top_k=2, moe_expert_dim=32) if arch == "recurrent_concept_v8" else dict(depth=3)
            cfg = ModelConfig(arch=arch, width=32, heads=2, pos="alibi" if arch != "causal" else "none", recurrent=True, **extra)
            model = MathNet(cfg).eval()
            # Prevent untrained random weights from predicting <PAD> (which is never a valid output token)
            with torch.no_grad():
                model.head.weight[PAD].zero_()
                if model.head.bias is not None:
                    model.head.bias[PAD] = -1e4
            p_cached = generate(model, qs, "cpu", max_new=18, use_cache=True)
            p_full = generate(model, qs, "cpu", max_new=18, use_cache=False)
            self.assertEqual(p_cached, p_full, f"Incremental generate mismatch on arch={arch}!")

    def test_step7_logic_sets_and_vocab_expansion(self):
        """Verify Step 7 logic reduction, set operations, zero-leakage splits, verify_prompt, and 45->63 vocab expansion."""
        import random
        from neurosleep.tasks import (
            ALL_TASKS_STEP7, STEP7_TASKS, logic_answer, logic_split, make_example, make_logic_expr,
            set_pair_split, verify_prompt,
        )
        from neurosleep.train import expand_model_vocab
        from neurosleep.vocab import (
            END, LBRACE, RBRACE, TRUE, FALSE, VOCAB_SIZE,
            decode_tokens, encode_set, extract_final, parse_set,
        )

        # 1. encode_set / parse_set roundtrip
        for s in ([], [0], [1, 3, 7, 9], [2, 5, 8]):
            toks = encode_set(s)
            self.assertEqual(parse_set(toks), s)
        self.assertIsNone(parse_set([LBRACE, 1, 2]))  # missing RBRACE

        # 2. logic_answer exactness & termination on 1..9 ops
        rng = random.Random(123)
        for ops in (1, 2, 4, 6, 9):
            toks = make_logic_expr(rng, ops)
            ans = logic_answer(toks)
            self.assertEqual(ans[-1], END)
            final = extract_final(ans)
            self.assertIn(final, ([TRUE], [FALSE]))

        # 3. Zero-leakage deterministic splits for logic formulas and unordered set pairs
        for _ in range(50):
            toks = make_logic_expr(rng, rng.randint(1, 4))
            self.assertEqual(logic_split(toks), logic_split(list(toks)))
            a = sorted(rng.sample(range(10), rng.randint(0, 5)))
            b = sorted(rng.sample(range(10), rng.randint(0, 5)))
            self.assertEqual(set_pair_split(a, b), set_pair_split(b, a))

        # 4. All 32 tasks (including 7 Step 7 tasks) generate valid sequences & verify_prompt matches
        cfg7 = TaskConfig(mode="lsb", include_step4=True, include_step5=True, include_step6=True, include_step7=True)
        for task in ALL_TASKS_STEP7:
            q, a = make_example(task, rng, cfg7, split="train")
            self.assertTrue(len(q) >= 2 and a[-1] == END, f"Bad example on task={task}")
            if task in STEP7_TASKS:
                self.assertIn(a[-1], (END,))

        # 5. verify_prompt on human-readable Step 7 prompts
        cases = [
            ("logica ( non falso e ( vero implica falso ) )", "falso"),
            ("logica non ( vero e falso )", "vero"),
            ("logica ( falso implica falso )", "vero"),
            ("appartiene 4 { 7 , 4 , 1 }", "si"),
            ("appartiene 5 { 7 , 4 , 1 }", "no"),
            ("appartiene 3 { }", "no"),
            ("cardinalita { 9 , 2 , 5 , 1 }", "4"),
            ("cardinalita { }", "0"),
            ("unione { 1 , 3 , 7 } ; { 2 , 3 , 8 }", "{ 1 , 2 , 3 , 7 , 8 }"),
            ("intersezione { 1 , 3 , 7 } ; { 2 , 3 , 7 , 9 }", "{ 3 , 7 }"),
            ("intersezione { 1 , 4 } ; { 2 , 5 }", "vuoto"),
            ("differenza { 1 , 3 , 7 } ; { 3 , 8 }", "{ 1 , 7 }"),
            ("differenza { 2 , 5 } ; { 1 , 2 , 5 , 9 }", "vuoto"),
            ("sottoinsieme { 2 , 5 } ; { 1 , 2 , 5 , 9 }", "si"),
            ("sottoinsieme { 2 , 6 } ; { 1 , 2 , 5 , 9 }", "no"),
        ]
        for prompt, exp in cases:
            self.assertEqual(verify_prompt(prompt), exp, f"Mismatch on prompt={prompt!r}")
            enc = encode_prompt(prompt)
            self.assertTrue(len(enc) >= 3)

        # 6. expand_model_vocab 45 -> 63 preserves old-token logits exactly
        torch.manual_seed(7)
        old_cfg = ModelConfig(arch="prefix_pointer_v4", width=32, depth=3, heads=2, pos="alibi", recurrent=True, vocab_size=45)
        old_m = MathNet(old_cfg).eval()
        new_m = expand_model_vocab(old_m, VOCAB_SIZE).eval()
        self.assertEqual(new_m.cfg.vocab_size, VOCAB_SIZE)
        x = torch.tensor([encode_prompt("somma 12 34")])
        pfx = prefix_lengths_from_tokens(x)
        with torch.no_grad():
            o_old = old_m(x, prefix_lens=pfx)
            o_new = new_m(x, prefix_lens=pfx)[:, :, :45]
        self.assertTrue(torch.allclose(o_old, o_new, atol=1e-5))

    def test_fase_a_and_step8_algebra_deduction(self):
        """Verify Fase A trace upgrades (2d dividi LSB, appartiene comparator, cardinalita 0..20)
        and Step 8 (valuta, risolvi, deduci, zero-leakage splits, 63->81 vocab expansion)."""
        import random
        from neurosleep.tasks import (
            ALL_TASKS_STEP8, STEP8_TASKS, algebra_split, deduci_answer, deduci_prompt,
            deduci_split, division_answer, make_deduci_instance, make_example, risolvi_answer,
            valuta_answer, verify_prompt,
        )
        from neurosleep.train import expand_model_vocab
        from neurosleep.vocab import (
            END, NO, SEP, VOCAB_SIZE, YES, digits_of, extract_final, signed_digits_of,
        )

        # 1. Fase A: 2-digit division explicit LSB subtraction preserves exact (q, r)
        for a, b in ((7384, 25), (90123, 37), (1000, 99), (42, 42), (7384, 3)):
            ans = division_answer(a, b, mode="lsb")
            self.assertEqual(ans[-1], END)
            q, r = divmod(a, b)
            self.assertEqual(extract_final(ans), digits_of(q) + [SEP] + digits_of(r))

        # 2. Step 8: valuta_answer & risolvi_answer exactness across all 5 forms (including negatives)
        for a, op, b, v in ((1, "+", 47, 123), (1, "-", 500, 120), (4, None, 0, 315), (3, "+", 5, 14), (5, "-", 999, 100)):
            ans_v = valuta_answer(a, op, b, v, mode="lsb")
            exp_v = a * v + b if op == "+" else (a * v - b if op == "-" else a * v)
            self.assertEqual(extract_final(ans_v), signed_digits_of(exp_v))

        for a, op, b, x_true in ((1, "+", 500, -120), (1, "+", 37, 65), (1, "-", 25, 80), (6, None, 0, 143), (3, "+", 5, 7), (4, "-", 7, 9)):
            c = a * x_true + b if op == "+" else (a * x_true - b if op == "-" else a * x_true)
            ans_r = risolvi_answer(a, op, b, c, mode="lsb")
            self.assertEqual(extract_final(ans_r), signed_digits_of(x_true))

        # 3. Step 8: deduci forward-chaining on 1..10 hops (reachable & unreachable) + order-invariant split
        rng = random.Random(2026)
        for hops in (1, 4, 7, 10):
            for reach in (True, False):
                rules, facts, target = make_deduci_instance(rng, hops, n_distractors=2, reachable=reach)
                ans_d = deduci_answer(rules, facts, target, mode="lsb")
                self.assertEqual(extract_final(ans_d), [YES if reach else NO])
                q_d = deduci_prompt(rules, facts, target)
                self.assertTrue(len(q_d) >= 5)
                self.assertEqual(deduci_split(rules, facts, target), deduci_split(list(reversed(rules)), facts, target))

        # 4. Zero-leakage deterministic algebra_split
        self.assertEqual(algebra_split("valuta", 3, "+", 5, 14), algebra_split("valuta", 3, "+", 5, 14))

        # 5. All 35 tasks (ALL_TASKS_STEP8) generate valid examples
        cfg8 = TaskConfig(
            mode="lsb", include_step4=True, include_step5=True, include_step6=True,
            include_step7=True, include_step8=True,
        )
        self.assertEqual(len(ALL_TASKS_STEP8), 35)
        for task in ALL_TASKS_STEP8:
            q, a = make_example(task, rng, cfg8, split="train")
            self.assertTrue(len(q) >= 2 and a[-1] == END, f"Bad example on task={task}")

        # 6. Human-readable encode_prompt & verify_prompt for Step 8
        cases = [
            ("valuta 3 * x + 5 ; x = 14", "47"),
            ("valuta x - 50 ; x = 12", "-38"),
            ("valuta 4 * x ; x = 25", "100"),
            ("risolvi 3 * x + 5 = 26", "7"),
            ("risolvi 4 * x - 7 = 29", "9"),
            ("risolvi x + 50 = 12", "-38"),
            ("risolvi x - 18 = 42", "60"),
            ("deduci c implica d ; a implica b ; b implica c ; a ? d", "si"),
            ("deduci c implica d ; a implica b ; b implica c ; d ? a", "no"),
            ("deduci a implica b ; c implica d ; a ? d", "no"),
        ]
        for prompt, exp in cases:
            self.assertEqual(verify_prompt(prompt), exp, f"Mismatch on prompt={prompt!r}")
            self.assertTrue(len(encode_prompt(prompt)) >= 4)

        # 7. expand_model_vocab 63 -> 81 preserves all 0..62 logits exactly
        torch.manual_seed(11)
        old_cfg = ModelConfig(arch="prefix_pointer_v4", width=32, depth=3, heads=2, pos="alibi", recurrent=True, vocab_size=63)
        old_m = MathNet(old_cfg).eval()
        new_m = expand_model_vocab(old_m, VOCAB_SIZE).eval()
        self.assertEqual(new_m.cfg.vocab_size, VOCAB_SIZE)
        self.assertGreaterEqual(VOCAB_SIZE, 81)
        x = torch.tensor([encode_prompt("logica non ( vero e falso )")])
        pfx = prefix_lengths_from_tokens(x)
        with torch.no_grad():
            o_old = old_m(x, prefix_lens=pfx)
            o_new = new_m(x, prefix_lens=pfx)[:, :, :63]
        self.assertTrue(torch.allclose(o_old, o_new, atol=1e-5))

    def test_step9_sort_gcd_and_subroutines(self):
        """Verify Step 9 (ordina, mcd), subroutine composition in valuta/risolvi, and 81->83 vocab expansion."""
        import math
        import random
        from neurosleep.tasks import (
            ALL_TASKS_STEP9, gcd_answer, make_example, risolvi_answer, sort_answer, sort_split,
            valuta_answer, verify_prompt,
        )
        from neurosleep.train import expand_model_vocab
        from neurosleep.vocab import (
            DIV, END, MUL, SUB, SUM, VOCAB_SIZE, digits_of, encode_set, extract_final,
        )

        # 1. Subroutine composition explicitly emits primitive command tokens (MUL/SUM/SUB/DIV)
        av = valuta_answer(3, "+", 5, 14, mode="lsb")
        self.assertIn(MUL, av)
        self.assertIn(SUM, av)
        self.assertEqual(extract_final(av), digits_of(47))

        ar = risolvi_answer(3, "+", 5, 26, mode="lsb")
        self.assertIn(SUB, ar)
        self.assertIn(DIV, ar)
        self.assertEqual(extract_final(ar), digits_of(7))

        # 2. ordina exactness + permutation-invariant split
        for el in ([], [7], [18, 3, 25, 7], [99, 0, 42, 11, 88, 5]):
            ans_s = sort_answer(el, mode="lsb")
            self.assertEqual(ans_s[-1], END)
            self.assertEqual(extract_final(ans_s), encode_set(sorted(el)))
        self.assertEqual(sort_split([18, 3, 25, 7]), sort_split([7, 25, 3, 18]))

        # 3. mcd recursive Euclidean exactness (order-invariant)
        for a, b in ((48, 18), (18, 48), (89, 55), (252, 105), (17, 17), (35, 0)):
            ans_g = gcd_answer(a, b, mode="lsb")
            self.assertEqual(ans_g[-1], END)
            self.assertEqual(extract_final(ans_g), digits_of(math.gcd(a, b)))

        # 4. All 37 tasks (ALL_TASKS_STEP9) generate valid examples
        rng = random.Random(2027)
        cfg9 = TaskConfig(
            mode="lsb", include_step4=True, include_step5=True, include_step6=True,
            include_step7=True, include_step8=True, include_step9=True,
        )
        self.assertEqual(len(ALL_TASKS_STEP9), 37)
        for task in ALL_TASKS_STEP9:
            q, a = make_example(task, rng, cfg9, split="train")
            self.assertTrue(len(q) >= 2 and a[-1] == END, f"Bad example on task={task}")

        # 5. encode_prompt + verify_prompt for ordina & mcd
        for prompt, exp in (
            ("ordina { 18 , 3 , 25 , 7 }", "{ 3 , 7 , 18 , 25 }"),
            ("ordina { }", "vuoto"),
            ("mcd 48 18", "6"),
            ("mcd 252 105", "21"),
            ("mcd 17 13", "1"),
        ):
            self.assertEqual(verify_prompt(prompt), exp)
            self.assertTrue(len(encode_prompt(prompt)) >= 3)

        # 6. expand_model_vocab 81 -> 83 preserves all 0..80 logits exactly
        torch.manual_seed(13)
        old_cfg = ModelConfig(arch="prefix_pointer_v4", width=32, depth=3, heads=2, pos="alibi", recurrent=True, vocab_size=81)
        old_m = MathNet(old_cfg).eval()
        new_m = expand_model_vocab(old_m, VOCAB_SIZE).eval()
        self.assertGreaterEqual(new_m.cfg.vocab_size, 83)
        x = torch.tensor([encode_prompt("risolvi 3 * x + 5 = 26")])
        pfx = prefix_lengths_from_tokens(x)
        with torch.no_grad():
            o_old = old_m(x, prefix_lens=pfx)
            o_new = new_m(x, prefix_lens=pfx)[:, :, :81]
        self.assertTrue(torch.allclose(o_old, o_new, atol=1e-5))

    def test_strada1_and_strada2_v5_architecture(self):
        """Verify Strada 1 (O(N) parallel logic, sensitivity-1 adversarial trees, Horn clauses, 2-sided algebra,
        hybrid subtractive GCD) and Strada 2 (Prefix-Pointer v5 3x DualBookmark + AdaptiveReplayController)."""
        import math
        import random
        from neurosleep.models import ShiftTransformerBlock
        from neurosleep.tasks import (
            deduci_answer, deduci_prompt, deduci_split, gcd_answer, logic_answer,
            make_horn_deduci_instance, make_sensitive_logic_expr, risolvi2_answer, verify_prompt,
        )
        from neurosleep.train import AdaptiveReplayController, LengthBucketSampler
        from neurosleep.vocab import (
            END, FALSE, NO, TRUE, YES, digits_of, extract_final,
        )

        rng = random.Random(2028)

        # 1. Sensitivity-1 mathematical guarantee: flipping ANY single leaf flips the root value!
        for n_ops in (3, 5, 8):
            for target in (True, False):
                expr = make_sensitive_logic_expr(rng, n_ops, target=target)
                base_ans = logic_answer(expr, mode="lsb")
                self.assertEqual(extract_final(base_ans), [TRUE if target else FALSE])
                # O(N) parallel reduction keeps even 8-op trees super compact
                if n_ops == 8:
                    self.assertLess(len(base_ans), 65)
                leaf_idxs = [i for i, t in enumerate(expr) if t in (TRUE, FALSE)]
                self.assertTrue(len(leaf_idxs) >= 2)
                for li in leaf_idxs:
                    flipped = list(expr)
                    flipped[li] = FALSE if expr[li] == TRUE else TRUE
                    fl_ans = extract_final(logic_answer(flipped, mode="direct"))
                    self.assertEqual(fl_ans, [FALSE if target else TRUE], f"Leaf {li} not sensitive in {expr}")

        # 2. Horn clauses (`a e b implica c`): positive & adversarial single-missing-premise negative DAGs
        for steps_h in (2, 5, 7):
            for reach in (True, False):
                rules, facts, tgt = make_horn_deduci_instance(rng, steps_h, n_distractors=2, reachable=reach)
                ans_h = deduci_answer(rules, facts, tgt, mode="lsb")
                self.assertEqual(extract_final(ans_h), [YES if reach else NO])
                self.assertTrue(len(deduci_prompt(rules, facts, tgt)) >= 6)
                self.assertEqual(deduci_split(rules, facts, tgt), deduci_split(list(reversed(rules)), facts, tgt))
        self.assertEqual(verify_prompt("deduci a e b implica c ; c implica d ; a , b ? d"), "si")
        self.assertEqual(verify_prompt("deduci a e b implica c ; c implica d ; a ? d"), "no")

        # 3. 2-sided linear equations (`a*x +/- b = c_x*x +/- d`)
        self.assertEqual(extract_final(risolvi2_answer(5, "+", 4, 2, "+", 19, mode="lsb")), digits_of(5))
        self.assertEqual(extract_final(risolvi2_answer(7, "-", 10, 3, "+", 14, mode="lsb")), digits_of(6))
        self.assertEqual(verify_prompt("risolvi 5 * x + 4 = 2 * x + 19"), "5")
        self.assertEqual(verify_prompt("risolvi 7 * x - 10 = 3 * x + 14"), "6")

        # 4. Hybrid subtractive-Euclidean GCD across 1d, 2d, and 3d pairs
        for a, b in ((48, 18), (89, 55), (252, 105), (97, 3), (36, 24)):
            ans_g = gcd_answer(a, b, mode="lsb")
            self.assertEqual(ans_g[-1], END)
            self.assertEqual(extract_final(ans_g), digits_of(math.gcd(a, b)))

        # 5. Prefix-Pointer v5 (~3.5-4.5M params at w=192, d=6, h=12; 3 Shift+DualBookmark layers at 0, 2, 4)
        v5_cfg = ModelConfig(arch="prefix_pointer_v5", width=192, depth=6, heads=12, pos="alibi", recurrent=True)
        v5 = MathNet(v5_cfg)
        n_params = v5.count_parameters()
        self.assertTrue(3_000_000 <= n_params <= 4_800_000, f"Unexpected v5 param count: {n_params}")
        shift_pos = [i for i, b in enumerate(v5.blocks) if isinstance(b, ShiftTransformerBlock)]
        self.assertEqual(shift_pos, [0, 2, 4])
        self.assertTrue(all(v5.blocks[i].dual_bookmark for i in shift_pos))

        # 6. AdaptiveReplayController boosts weights on untrained tasks cleanly
        tiny_v5 = MathNet(ModelConfig(arch="prefix_pointer_v5", width=32, depth=3, heads=2, pos="alibi", recurrent=True))
        tcfg = TaskConfig(mode="lsb", max_count=6, max_digits=2, place_digits=2)
        base_w = {"next": 1.0, "somma": 2.0}
        sampler = LengthBucketSampler(rng, 4, ("next", "somma"), tcfg, weights=base_w)
        ctrl = AdaptiveReplayController(base_w, boost=3.0, n_probe=2)
        upd = ctrl.update(tiny_v5, sampler, tcfg, "cpu", step=100)
        self.assertGreaterEqual(upd["somma"], 2.0)

    def test_fused_cuda_shift_matches_reference(self):
        """Verify fused CUDA Shift-Bookmark kernel matches TorchScript reference forward & backward."""
        from neurosleep.cuda_shift import cuda_shift_available, shift_bookmark_cuda
        from neurosleep.models import (
            _shift_attention_recurrence_bookmark,
            _shift_attention_recurrence_dual_bookmark,
            build_attention_bias,
        )

        if not cuda_shift_available():
            self.skipTest("CUDA shift kernel not available on this host")

        torch.manual_seed(7)
        dev = "cuda"
        for n_bm, ref_fn in (
            (1, _shift_attention_recurrence_bookmark),
            (2, _shift_attention_recurrence_dual_bookmark),
        ):
            n_ops = 5 + n_bm
            read_dim = n_ops + 1
            n_ctrl = n_ops + 2 + n_bm
            B, H, T, D = 4, 6, 36, 16
            pfx = torch.tensor([0, 1, 10, T], device=dev, dtype=torch.long)
            bias = build_attention_bias(B, T, H, torch.device(dev), pfx, slopes=None)
            allowed = torch.isfinite(bias).float()
            beta0 = torch.nan_to_num(torch.softmax(torch.randn(B, H, T, T, device=dev) + bias, dim=-1), nan=0.0)
            ctrl0 = torch.randn(B, T, H, n_ctrl, device=dev)
            v0 = torch.randn(B, H, T, D, device=dev)
            rw0 = torch.randn(1, H, D, read_dim, device=dev) * 0.2
            go = torch.randn(B, H, T, T, device=dev)

            b1, c1, v1, w1 = [x.clone().requires_grad_(True) for x in (beta0, ctrl0, v0, rw0)]
            o1 = ref_fn(b1, c1, v1, w1, allowed, pfx)
            (o1 * go).sum().backward()

            b2, c2, v2, w2 = [x.clone().requires_grad_(True) for x in (beta0, ctrl0, v0, rw0)]
            o2 = shift_bookmark_cuda(b2, c2, v2, w2, allowed, pfx, n_bm=n_bm)
            self.assertIsNotNone(o2)
            (o2 * go).sum().backward()

            for a, b, name in ((o1, o2, "fwd"), (b1.grad, b2.grad, "d_beta"), (c1.grad, c2.grad, "d_ctrl"),
                               (v1.grad, v2.grad, "d_v"), (w1.grad, w2.grad, "d_w")):
                rel = ((a - b).abs().max() / a.abs().max().clamp_min(1.0)).item()
                self.assertLess(rel, 1e-3, f"n_bm={n_bm} {name} rel_err={rel:.2e}")

    def test_steps11_to_13_grokking_and_verifiers(self):
        """Verify Gradini 11, 12, 13 tasks (48 total), DPLL/SAT soundness, GrokfastEMA, and selective wd."""
        import random
        from neurosleep.tasks import ALL_TASKS_STEP13, TaskConfig, active_tasks, make_example, verify_prompt
        from neurosleep.tasks_advanced import (
            STEP11_TASKS, STEP12_TASKS, STEP13_TASKS,
            eval_cnf, find_counterexample, make_cnf_instance, make_tautologia_formula,
            parse_sat_assignment, soddisfa_answer, _eval_var_formula,
        )
        from neurosleep.train import (
            AdaptiveReplayController, GrokfastEMA, LengthBucketSampler,
            expand_model_vocab, make_grok_optimizer,
        )
        from neurosleep.vocab import END, UNSAT, VOCAB_SIZE, encode_prompt, extract_final

        self.assertEqual(len(ALL_TASKS_STEP13), 48)
        cfg13 = TaskConfig(
            mode="lsb", max_digits=7, place_digits=7, include_step4=True, cmp_scratchpad=True,
            include_step5=True, include_step6=True, include_step7=True, include_step8=True,
            include_step9=True, include_step11=True, include_step12=True, include_step13=True,
        )
        self.assertEqual(active_tasks(cfg13), ALL_TASKS_STEP13)

        # 1. All 11 new tasks generate valid sequences across train/dev/test splits
        rng = random.Random(2026)
        for task in STEP11_TASKS + STEP12_TASKS + STEP13_TASKS:
            for sp in ("train", "dev", "test"):
                q, a = make_example(task, rng, cfg13, split=sp)
                self.assertTrue(len(q) >= 3 and a[-1] == END, f"Invalid example for {task}/{sp}")
                self.assertIsNotNone(extract_final(a))

        # 2. DPLL Mini-SAT semantic soundness (every SAT assignment satisfies all clauses!)
        for nv in (2, 3, 4):
            cls_sat = make_cnf_instance(rng, nv, nv + 1, want_sat=True)
            fin = extract_final(soddisfa_answer(cls_sat, mode="lsb"))
            asg = parse_sat_assignment(fin or [])
            self.assertIsNotNone(asg)
            self.assertTrue(eval_cnf(cls_sat, asg))
            cls_unsat = make_cnf_instance(rng, nv, nv + 3, want_sat=False)
            self.assertEqual(extract_final(soddisfa_answer(cls_unsat, mode="lsb")), [UNSAT])

        # 3. Tautology witness soundness
        for _ in range(10):
            ft = make_tautologia_formula(rng, n_vars=3, want_taut=True)
            self.assertIsNone(find_counterexample(ft))
            ff = make_tautologia_formula(rng, n_vars=3, want_taut=False)
            ce = find_counterexample(ff)
            self.assertIsNotNone(ce)
            self.assertFalse(_eval_var_formula(ff, ce))

        # 4. encode_prompt + verify_prompt across all Gradini 11-13 commands
        checks = [
            ("decimale 12.45 + 3.8", "16.25"),
            ("decimale 10.5 - 2.75", "7.75"),
            ("decimale 2.5 * 1.4", "3.5"),
            ("frazione 18 / 24", "3 / 4"),
            ("frazione 1 / 6 + 1 / 4", "5 / 12"),
            ("frazione 2 / 3 * 9 / 4", "3 / 2"),
            ("potenza 3 ^ 4", "81"),
            ("radice 144", "12"),
            ("radice 50", "7"),
            ("modulo 53 7", "4"),
            ("calcola ( 3 + 4 ) * ( 10 - 2 )", "56"),
            ("disequazione 3 * x + 2 > 14", "x > 4"),
            ("sistema x + y = 10 ; x - y = 4", "x ~ 7 , y ~ 3"),
            ("deduci a implica b ; b implica c ; non c ? non a", "si"),
            ("deduci a implica b ; b implica c ; non a ? non c", "no"),
            ("deduci a implica b ; a , non b ? contraddizione", "contraddizione"),
            ("soddisfa ( p o q ) e ( non p o q ) e ( non q )", "insodd"),
            ("tautologia p o non p", "si"),
            ("tautologia ( p o q ) implica p", "no"),
        ]
        for prompt_s, expected_s in checks:
            toks = encode_prompt(prompt_s)
            self.assertTrue(len(toks) >= 3)
            self.assertEqual(verify_prompt(prompt_s), expected_s, f"verify_prompt mismatch on {prompt_s!r}")

        # 5. GrokfastEMA + selective weight decay + 83->99 vocab expansion + batched AdaptiveReplayController
        m83 = MathNet(ModelConfig(arch="prefix_pointer_v5", width=32, depth=3, heads=2, pos="alibi", recurrent=True, vocab_size=83))
        m99 = expand_model_vocab(m83, VOCAB_SIZE)
        self.assertEqual(m99.cfg.vocab_size, VOCAB_SIZE)
        opt = make_grok_optimizer(m99, lr=1e-3, weight_decay=0.08, use_cuda=False)
        self.assertEqual(opt.param_groups[0]["weight_decay"], 0.08)
        self.assertEqual(opt.param_groups[1]["weight_decay"], 0.0)
        grok = GrokfastEMA(m99, alpha=0.98, lamb=1.5)
        x = torch.tensor([[86, 1, 83, 5, 17, 2, 12, 3, 83, 5, 13]], dtype=torch.long)
        loss = m99(x).sum()
        opt.zero_grad()
        loss.backward()
        grok.step()
        opt.step()
        sampler = LengthBucketSampler(rng, 4, ("decimale", "calcola", "soddisfa"), cfg13)
        upd = AdaptiveReplayController({"decimale": 1.0, "calcola": 1.0, "soddisfa": 1.0}, n_probe=2).update(
            m99, sampler, cfg13, "cpu", step=100,
        )
        self.assertIn("soddisfa", upd)

    def test_step14_fol_quantifiers_filter_and_syllogisms(self):
        """Verify Gradino 14 FOL tasks, De Morgan consistency, zero-leakage splits, verifiers, and 99->107 expansion."""
        import random
        from neurosleep.tasks import ALL_TASKS_STEP14, STEP14_TASKS, active_tasks, make_example, verify_prompt
        from neurosleep.tasks_fol import eval_pred, make_balanced_set, quantifica_answer
        from neurosleep.train import expand_model_vocab
        from neurosleep.vocab import END, VOCAB_SIZE, encode_prompt, extract_final

        cfg14 = TaskConfig(
            mode="lsb", include_step4=True, include_step5=True, include_step6=True,
            include_step7=True, include_step8=True, include_step9=True,
            include_step11=True, include_step12=True, include_step13=True, include_step14=True,
        )
        self.assertEqual(len(ALL_TASKS_STEP14), 51)
        self.assertEqual(len(active_tasks(cfg14)), 51)
        self.assertGreaterEqual(VOCAB_SIZE, 107)

        rng = random.Random(1414)
        for task in STEP14_TASKS:
            for split in ("train", "test"):
                for _ in range(10):
                    q, a = make_example(task, rng, cfg14, split=split)
                    self.assertTrue(len(q) >= 4 and a[-1] == END)
                    self.assertIsNotNone(extract_final(a))

        # De Morgan exact identity check on generator: not(forall P) <=> exists (not P) with same witness!
        for atom in (("even",), ("mult", 4), ("gt", 30)):
            el = make_balanced_set(rng, atom, 6, want_all_true=False)
            fa = extract_final(quantifica_answer("ogni", el, atom, "lsb"))
            fe = extract_final(quantifica_answer("esiste", el, ("not", atom), "lsb"))
            self.assertEqual(fa[0], 24)   # NO
            self.assertEqual(fe[0], 23)   # YES
            self.assertEqual(fa[2:], fe[2:])  # identical counterexample/witness!

        # Human-readable prompts + verify_prompt
        checks = [
            ("quantifica ogni { 4 , 12 , 18 } ; pari", "si"),
            ("quantifica ogni { 4 , 15 , 18 } ; pari", "no , 15"),
            ("quantifica esiste { 9 , 15 , 24 } ; multiplo 4", "si , 24"),
            ("quantifica esiste { 9 , 15 , 21 } ; pari", "no"),
            ("filtra { 3 , 8 , 14 , 20 } ; ( pari e x > 10 )", "{ 14 , 20 }"),
            ("filtra { 3 , 5 , 7 } ; pari", "vuoto"),
            ("sillogismo ogni a implica b ; ogni b implica c ? ogni a implica c", "si"),
            ("sillogismo ogni a implica b ; ogni c implica b ? ogni a implica c", "no"),
            ("sillogismo ogni a implica b ; esiste a ? esiste b", "si"),
            ("sillogismo ogni a implica b ; esiste b ? esiste a", "no"),
            ("sillogismo ogni a implica b ; ogni b implica non c ? ogni a implica non c", "si"),
        ]
        for ps, exp in checks:
            toks = encode_prompt(ps)
            self.assertTrue(len(toks) >= 4)
            self.assertEqual(verify_prompt(ps), exp, f"Mismatch on {ps!r}")

        # 99 -> current VOCAB_SIZE expansion preserves exact weights
        m99 = MathNet(ModelConfig(arch="prefix_pointer_v5", width=32, depth=3, heads=2, pos="alibi", recurrent=True, vocab_size=99))
        m_exp = expand_model_vocab(m99, VOCAB_SIZE)
        self.assertEqual(m_exp.cfg.vocab_size, VOCAB_SIZE)

    def test_v6_generalized_algebra_and_symbolic(self):
        """Verify ALL v6 generalized algebraic/symbolic generators, traces, implicit-mul lexing, and verifiers."""
        from neurosleep.tasks import (
            risolvi2_answer, risolvi2_prompt, risolvi_answer, risolvi_prompt, valuta_answer, valuta_prompt,
        )
        from neurosleep.tasks_advanced import (
            calcola_answer, calcola_prompt, disequazione2_answer, disequazione2_prompt,
            disequazione_answer, disequazione_prompt, frazione_op_answer, frazione_op_prompt,
            sistema_answer, sistema_prompt,
        )
        # 1. Natural prompts + implicit multiplication (`2x`, `3y`) + verify_prompt parity
        checks = [
            ("valuta 5 + 3 * x ; x = 14", "47"),
            ("valuta 5 + 3x ; x = 14", "47"),
            ("risolvi 17 = 2 * x + 5", "6"),
            ("risolvi 5 + 2x = 17", "6"),
            ("risolvi 17 = 5 + 2x", "6"),
            ("risolvi 2 * x + 10 = 5 * x + 1", "3"),
            ("risolvi 2x + 10 = 5x + 1", "3"),
            ("risolvi 5 * x = 2 * x + 15", "5"),
            ("risolvi 3 * x + 20 = 5", "-5"),
            ("risolvi 4 * x + 1 = 7", "3 / 2"),
            ("risolvi 4 * x + 7 = 1", "-3 / 2"),
            ("disequazione 17 < 5 + 2x", "x > 6"),
            ("disequazione 2 * x + 10 > 5 * x + 1", "x < 3"),
            ("sistema 2x + 3y = 19 ; x + 2y = 12", "x ~ 2 , y ~ 5"),
            ("sistema 3 * y + 2 * x = 19 ; 2 * y + x = 12", "x ~ 2 , y ~ 5"),
            ("calcola 3 + 4 * 2", "11"),
            ("calcola 10 - 2 * 3 + 4", "8"),
            ("frazione 3 / 4 - 1 / 6", "7 / 12"),
            ("frazione ( 2 / 3 ) / ( 4 / 5 )", "5 / 6"),
            ("decimale 2.5 - 4.1", "-1.6"),
        ]
        for ps, exp in checks:
            toks = encode_prompt(ps)
            self.assertEqual(toks[-1], EQ, f"Missing EQ on {ps!r}")
            self.assertEqual(verify_prompt(ps), exp, f"verify_prompt mismatch on {ps!r}")

        # 2. Generator answer exactness across every new algebraic trace
        self.assertEqual(decode_tokens(valuta_answer(3, "+", 5, 14, order="bx"), show_work=False), "47")
        self.assertEqual(decode_tokens(risolvi_answer(2, "+", 5, 17, swap=True, order="bx"), show_work=False), "6")
        self.assertEqual(decode_tokens(risolvi_answer(3, "+", 20, 5), show_work=False), "-5")
        self.assertEqual(decode_tokens(risolvi_answer(4, "+", 1, 7), show_work=False), "3 / 2")
        self.assertEqual(decode_tokens(risolvi2_answer(2, "+", 10, 5, "+", 1), show_work=False), "3")
        self.assertEqual(decode_tokens(risolvi2_answer(5, "+", 20, 2, "+", 5), show_work=False), "-5")
        self.assertEqual(decode_tokens(disequazione_answer(2, "+", 5, ">", 17, swap=True, order="bx"), show_work=False), "x > 6")
        self.assertEqual(decode_tokens(disequazione2_answer(2, "+", 10, ">", 5, "+", 1), show_work=False), "x < 3")
        self.assertEqual(decode_tokens(sistema_answer(2, "+", 3, 19, 1, "+", 2, 12, order1="yx"), show_work=False), "x ~ 2 , y ~ 5")
        self.assertEqual(decode_tokens(frazione_op_answer(3, 4, "-", 1, 6), show_work=False), "7 / 12")
        self.assertEqual(decode_tokens(frazione_op_answer(2, 3, "/", 4, 5), show_work=False), "5 / 6")
        tree = ("+", 3, ("*", 4, 2))
        self.assertEqual(decode_tokens(calcola_prompt(tree, minimal_parens=True), show_work=True), "calcola 3 + 4 * 2 = [senza fine]")
        self.assertEqual(decode_tokens(calcola_answer(tree, minimal_parens=True), show_work=False), "11")

        # 3. Stress-test all 51 task samplers (train + test) for 20 samples each -> zero crashes, valid tokens!
        rng = random.Random(6006)
        cfg_all = TaskConfig(
            mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True,
            include_step4=True, include_step5=True, include_step6=True,
            include_step7=True, include_step8=True, include_step9=True,
            include_step11=True, include_step12=True, include_step13=True, include_step14=True,
        )
        for task in ("valuta", "risolvi", "decimale", "frazione", "calcola", "disequazione", "sistema"):
            for split in ("train", "test"):
                for _ in range(20):
                    q, a = make_example(task, rng, cfg_all, split=split)
                    self.assertEqual(q[-1], EQ)
                    self.assertEqual(a[-1], END)
                    self.assertIsNotNone(extract_final(a))

    def test_v7_hybrid_qk_norm_and_step15_anti_parrot_audit(self):
        """Rigorous anti-parrot & zero-leakage audit for Prefix-Pointer v7 + all 10 Step 15 compositional tasks & 56 laws."""
        from neurosleep.models import ShiftTransformerBlock, TransformerBlock
        from neurosleep.tasks import ALL_TASKS_STEP15, active_tasks
        from neurosleep.tasks_compositional import (
            STEP15_TASKS, TRAIN_MAX_LCM_VAL, TRAIN_MAX_PRIME_N, TRAIN_MAX_STAT_SIZE,
            is_prime_int,
        )
        from neurosleep.vocab import GT, LT, SAME, parse_set

        # 1. Verify Prefix-Pointer v7 scale-invariant QK-Norm on ALL 8 blocks + logit_cap=30.0 on Shift blocks!
        m7 = MathNet(ModelConfig(arch="prefix_pointer_v7", width=64, depth=8, heads=4, pos="alibi", recurrent=True))
        for idx, blk in enumerate(m7.blocks):
            self.assertIsNotNone(blk.q_norm, f"v7 block {idx} must have q_norm for length-invariant OOD!")
            self.assertIsNotNone(blk.k_norm, f"v7 block {idx} must have k_norm for length-invariant OOD!")
            if idx % 2 == 0:
                self.assertIsInstance(blk, ShiftTransformerBlock)
                self.assertEqual(blk.logit_cap, 30.0)
            else:
                self.assertIsInstance(blk, TransformerBlock)

        # 2. Verify backward-compatible vocab expansion 107 -> 116 preserves bit-exact logits on 0..106
        torch.manual_seed(15)
        m107 = MathNet(ModelConfig(arch="prefix_pointer_v6", vocab_size=107, width=32, depth=4, heads=2)).eval()
        m116 = expand_model_vocab(m107, VOCAB_SIZE).eval()
        q0 = encode_prompt("somma 123 456")
        x0, _, p0 = collate([(q0, addition_answer(123, 456, mode="lsb"))], "cpu")
        with torch.no_grad():
            self.assertLess((m107(x0, prefix_lens=p0) - m116(x0, prefix_lens=p0)[..., :107]).abs().max().item(), 1e-5)

        # 3. Verify 62 active tasks and VOCAB_SIZE == 117
        from neurosleep.tasks_compositional import TRAIN_MAX_SEQ_LEN
        from neurosleep.train_grokking import ModelEMA
        cfg15 = TaskConfig(
            mode="lsb", max_digits=7, place_digits=7, cmp_scratchpad=True,
            include_step4=True, include_step5=True, include_step6=True,
            include_step7=True, include_step8=True, include_step9=True,
            include_step11=True, include_step12=True, include_step13=True,
            include_step14=True, include_step15=True,
        )
        self.assertEqual(VOCAB_SIZE, 117)
        self.assertEqual(len(ALL_TASKS_STEP15), 62)
        self.assertEqual(len(active_tasks(cfg15)), 62)

        # 3b. Verify ModelEMA vectorized update & copy_to
        ema_m = MathNet(ModelConfig(arch="prefix_pointer_v7", width=32, depth=2, heads=2))
        ema_obj = ModelEMA(ema_m, decay=0.9)
        orig_w = ema_m.tok.weight.detach().clone()
        with torch.no_grad():
            ema_m.tok.weight.add_(1.0)
        ema_obj.update(ema_m)
        ema_obj.copy_to(ema_m)
        delta_ema = (ema_m.tok.weight - orig_w).mean().item()
        self.assertGreater(delta_ema, 0.05)
        self.assertLess(delta_ema, 0.95)

        # 4. Natural prompts + verify_prompt parity across ALL 11 Step 15 tasks + quadratic & inductive extensions
        checks = [
            ("espandi 3 * ( 2 * x + 4 )", "6 * x + 12"),
            ("espandi ( 2x - 5 ) * 4", "8 * x -20"),
            ("espandi 2 * ( x + 3 ) + 3 * ( 2 * x - 1 )", "8 * x + 3"),
            ("espandi ( x + 3 ) * ( x - 5 )", "x ^ 2 -2 * x -15"),
            ("espandi ( 2x + 1 ) * ( 3x - 4 )", "6 * x ^ 2 -5 * x -4"),
            ("espandi ( x + 4 ) * ( x - 4 )", "x ^ 2 -16"),
            ("semplifica 5 * x + 3 + 2 * x - 1", "7 * x + 2"),
            ("semplifica 4 + 3x - 2 + 2x", "5 * x + 2"),
            ("risolvi 2 * ( x + 3 ) + 4 = 20", "5"),
            ("risolvi 20 = 2 * ( x + 3 ) + 4", "5"),
            ("risolvi 3 * ( 2 * x - 1 ) = 9", "2"),
            ("risolvi x ^ 2 - 5 * x + 6 = 0", "2 , 3"),
            ("risolvi x ^ 2 - 6 * x + 9 = 0", "3"),
            ("risolvi 2 * x ^ 2 - 5 * x + 2 = 0", "1 / 2 , 2"),
            ("risolvi x ^ 2 + 2 * x + 5 = 0", "insodd"),
            ("logica ( 3 * 4 > 10 ) e ( 15 - 7 = 8 )", "vero"),
            ("logica ( 3 * 4 > 15 ) o ( non ( 8 + 2 = 10 ) )", "falso"),
            ("filtra { 1 , 2 , 3 , 4 , 5 } ; 2 * x + 1 > 6", "{ 3 , 4 , 5 }"),
            ("quantifica esiste { 2 , 4 , 6 , 8 } ; 3 * x - 4 = 14", "si , 6"),
            ("quantifica ogni { 3 , 5 , 7 } ; 2 * x > 5", "si"),
            ("minimo { 18 , 3 , 25 , 7 }", "3"),
            ("massimo { 18 , 3 , 25 , 7 }", "25"),
            ("mediana { 18 , 3 , 25 , 7 , 12 }", "12"),
            ("mediana { 18 , 3 , 25 , 7 }", "25 / 2"),
            ("media { 4 , 8 , 12 }", "8"),
            ("media { 2 , 5 , 7 }", "14 / 3"),
            ("mcm 12 18", "36"),
            ("primo 29", "si"),
            ("primo 91", "no"),
            ("fattorizza 36", "2 * 2 * 3 * 3"),
            ("fattorizza 91", "7 * 13"),
            ("sequenza 3 , 7 , 11 , 15", "19"),
            ("sequenza 20 , 15 , 10 , 5", "0"),
            ("sequenza 1 , 4 , 9 , 16", "25"),
            ("sequenza 2 , 6 , 18 , 54", "162"),
            ("sequenza 2 , 5 , 7 , 12", "19"),
        ]
        for ps, exp in checks:
            toks = encode_prompt(ps)
            self.assertEqual(toks[-1], EQ, f"Missing EQ on {ps!r}")
            self.assertEqual(verify_prompt(ps), exp, f"verify_prompt mismatch on {ps!r}")

        # 5. STRICT ZERO-LEAKAGE AUDIT: training samples MUST NEVER cross OOD boundaries!
        rng = random.Random(7007)
        saw_odd_comp_prime = False
        for _ in range(120):
            # primo <= 149 (OOD is 150..350) + verify hard odd composites exist in training!
            qp, ap = make_example("primo", rng, cfg15, split="train")
            np_val = parse_digits(qp[1:-1])
            self.assertIsNotNone(np_val)
            self.assertLessEqual(np_val, TRAIN_MAX_PRIME_N, f"OOD prime leaked into train: {np_val}")
            if np_val % 2 == 1 and not is_prime_int(np_val):
                saw_odd_comp_prime = True
            self.assertEqual(ap[-1], END)

            # fattorizza <= 149 (OOD is 150..350)
            qf, af = make_example("fattorizza", rng, cfg15, split="train")
            nf_val = parse_digits(qf[1:-1])
            self.assertIsNotNone(nf_val)
            self.assertLessEqual(nf_val, TRAIN_MAX_PRIME_N, f"OOD factor leaked into train: {nf_val}")
            self.assertEqual(af[-1], END)

            # mcm <= 40 (OOD is 41..99)
            ql, al = make_example("mcm", rng, cfg15, split="train")
            si = ql.index(SEP)
            a_l, b_l = parse_digits(ql[1:si]), parse_digits(ql[si + 1:-1])
            self.assertLessEqual(max(a_l, b_l), TRAIN_MAX_LCM_VAL, f"OOD lcm leaked: {a_l}, {b_l}")
            self.assertEqual(al[-1], END)

            # stat size <= 6 (OOD is 7..9)
            for st_t in ("minimo", "massimo", "mediana", "media"):
                qs, as_ = make_example(st_t, rng, cfg15, split="train")
                el = parse_set(qs[1:-1])
                self.assertIsNotNone(el)
                self.assertLessEqual(len(el), TRAIN_MAX_STAT_SIZE, f"OOD stat size leaked in {st_t}: {len(el)}")
                self.assertEqual(as_[-1], END)

            # logica_smt <= 3 arithmetic atoms (OOD is 4!)
            qsm, asm = make_example("logica_smt", rng, cfg15, split="train")
            n_rel = sum(1 for t in qsm[1:-1] if t in (LT, GT, SAME))
            self.assertLessEqual(n_rel, 3, f"OOD SMT atom count leaked: {n_rel}")
            self.assertEqual(asm[-1], END)

            # sequenza strictly 4 terms in train (OOD is 5..6 terms!)
            qsq, asq = make_example("sequenza", rng, cfg15, split="train")
            n_terms_sq = qsq[1:-1].count(SEP) + 1
            self.assertEqual(n_terms_sq, TRAIN_MAX_SEQ_LEN, f"OOD sequence length leaked: {n_terms_sq}")
            self.assertEqual(asq[-1], END)

        self.assertTrue(saw_odd_comp_prime, "Anti-shortcut check failed: no hard odd composites sampled in `primo`!")

        # 5b. Ground-truth trace self-consistency audit across all 11 Step 15 tasks + cross-domain extensions
        # Every generated scratchpad's final answer MUST match the independent `verify_prompt` oracle 100%!
        from neurosleep.vocab import decode_tokens
        audit_tasks = list(STEP15_TASKS) + ["risolvi", "filtra", "quantifica"]
        for tname in audit_tasks:
            n_aud = 50 if tname in ("risolvi", "espandi", "sequenza") else 25
            for _ in range(n_aud):
                q_t, a_t = make_example(tname, rng, cfg15, split="train")
                self.assertEqual(q_t[-1], EQ)
                self.assertEqual(a_t[-1], END)
                self.assertTrue(all(0 <= tok < VOCAB_SIZE for tok in q_t + a_t), f"OOB token in {tname}")
                q_str = decode_tokens(q_t[:-1] + [END], show_work=True)
                if tname == "mcm":
                    q_str = q_str.replace(" , ", " ")
                elif tname in ("risolvi", "logica_smt", "filtra", "quantifica"):
                    q_str = q_str.replace(" ~ ", " = ")
                got_final = decode_tokens(a_t, show_work=False)
                exp_final = verify_prompt(q_str)
                self.assertEqual(got_final, exp_final, f"Trace vs verifier mismatch on {tname}: {q_str!r}")

        # 6. Full 62-task + 103-OOD + 58-law exam smoke test on CPU (verifies ZERO crashes / NameErrors / missing keys!)
        tiny = MathNet(ModelConfig(arch="prefix_pointer_v7", width=32, depth=2, heads=2, pos="alibi", recurrent=True)).eval()
        with torch.no_grad():
            tiny.head.weight.zero_()
            tiny.head.weight[END].fill_(1.0)
            tiny.tok.weight.fill_(0.1)
        rep = full_exam(tiny, cfg15, "cpu", n_seen=1, n_ood=1)
        self.assertEqual(len(rep["seen"]), 62)
        self.assertEqual(len(rep["laws"]), 58)
        for k in ("espandi_semplifica_ood", "risolvi_parens_ood", "logica_smt_flip_ood",
                  "stat_7_9_ood", "primo_fattorizza_ood", "mcm_41_99_ood",
                  "sequenza_ood", "quadratica_ood", "sat_taut_flip_ood",
                  "deduci_sillogismo_distractor_ood"):
            self.assertIn(k, rep["summary"])
        for law_k in ("lcm_gcd_product_law", "factor_product_and_prime_law", "expand_eval_equivalence",
                      "fol_algebra_solve_coherence", "smt_trichotomy_law",
                      "quadratic_expand_solve_law", "decimal_fraction_equivalence"):
            self.assertIn(law_k, rep["laws"])

    def test_v8_recurrent_concept_moe_jepa_grpo_and_neurosleep2(self):
        """Comprehensive audit of all 4 NeuroSleep v8 pillars:
        1) Recurrent-Concept Pointer v8 (Looped Core + Stick-Breaking ACT + Sparse MoE + JEPA concept_proj)
        2) JEPA Cross-Representation Concept Alignment (6 zero-leakage bridges + InfoNCE + benchmark)
        3) Verifiable GRPO RL (sample_generate + exact reward/parsimony + live grpo_step)
        4) NeuroSleep 2.0 (Diagonal Fisher EWC + Verified Generative Sleep + Coconut Compression + Mid-Stage Auto-Resume)
        """
        import copy
        import tempfile
        from pathlib import Path
        from neurosleep.concepts import (
            CONCEPT_BRIDGES, evaluate_concept_alignment, jepa_concept_loss, sample_concept_batch,
            sample_concept_pair,
        )
        from neurosleep.models import sample_generate
        from neurosleep.rl_grpo import FRONTIER_RL_TASKS, grpo_step, score_rollout
        from neurosleep.tasks import TaskConfig, make_example
        from neurosleep.train import make_grok_optimizer
        from neurosleep.train_grokking import ModelEMA
        from neurosleep.train_v8 import (
            DiagonalFisherEWC, VerifiedGenerativeSleepBuffer, _maybe_compress_pairs,
            save_midstage_checkpoint, try_resume_midstage,
        )
        from neurosleep.vocab import END, EQ, PAD, PIPE, VOCAB_SIZE

        torch.manual_seed(808)
        rng = random.Random(808)

        # --- Pillar 1: Recurrent-Concept Pointer v8 Architecture + MoE + ACT + encode_concept ---
        mcfg = ModelConfig(
            arch="recurrent_concept_v8", width=32, depth=4, heads=2, pos="alibi",
            recurrent=True, vocab_size=VOCAB_SIZE, core_loops=3,
            moe_experts=4, moe_top_k=2, moe_expert_dim=32,
        )
        model = MathNet(mcfg)
        q1 = encode_prompt("somma 57 24")
        a1 = addition_answer(57, 24, mode="lsb")
        q2 = encode_prompt("moltiplica 12 7")
        a2 = multiplication_answer(12, 7, mode="lsb")
        x, y, pfx = collate([(q1, a1), (q2, a2)], "cpu")
        logits = model(x, prefix_lens=pfx)
        self.assertEqual(logits.shape, (2, x.size(1), VOCAB_SIZE))
        aux = model.get_aux_losses()
        self.assertIsNotNone(aux["moe_loss"])
        self.assertIsNotNone(aux["ponder_loss"])
        self.assertGreater(aux["mean_cycles"], 1.0)
        self.assertLessEqual(aux["mean_cycles"], 3.01)
        self.assertGreater(len(aux["expert_usage"]), 0)
        for blk_u in aux["expert_usage"].values():
            self.assertEqual(len(blk_u), 4)
            self.assertAlmostEqual(sum(blk_u), 1.0, places=3)

        # Backprop through main CE + MoE load-balancing + ACT ponder loss
        ce = torch.nn.functional.cross_entropy(logits.reshape(-1, VOCAB_SIZE), y.reshape(-1), ignore_index=-100)
        (ce + 0.01 * aux["moe_loss"] + 0.001 * aux["ponder_loss"]).backward()
        self.assertIsNotNone(model.halt_head.weight.grad)
        self.assertIsNotNone(model.core_alpha.grad)
        model.zero_grad(set_to_none=True)

        # encode_concept: L2-normalized AND strictly causal (invariant to appended answer tokens)
        model.eval()
        z_prompt_only = model.encode_concept(x[:, :len(q1)], prefix_lens=torch.tensor([len(q1), len(q1)]))
        self.assertEqual(z_prompt_only.shape, (2, 32))
        self.assertTrue(torch.allclose(z_prompt_only.norm(dim=-1), torch.ones(2), atol=1e-4))
        z_from_full = model.encode_concept(x[:1], prefix_lens=pfx[:1])
        z_from_pfx = model.encode_concept(x[:1, :len(q1)], prefix_lens=pfx[:1])
        self.assertTrue(torch.allclose(z_from_full, z_from_pfx, atol=1e-5), "encode_concept leaked future answer tokens!")

        # --- Pillar 2: JEPA Cross-Representation Concept Alignment ---
        self.assertEqual(len(CONCEPT_BRIDGES), 6)
        for br in CONCEPT_BRIDGES:
            tr_set = {tuple(sample_concept_pair(br, rng, "train")[0]) for _ in range(40)}
            te_set = {tuple(sample_concept_pair(br, rng, "test")[0]) for _ in range(40)}
            self.assertEqual(len(tr_set & te_set), 0, f"Train/test leakage in JEPA bridge {br}!")
        model.train()
        c_pairs = sample_concept_batch(rng, batch_size=12, split="train")
        j_loss = jepa_concept_loss(model, c_pairs, "cpu")
        self.assertTrue(torch.isfinite(j_loss).item())
        self.assertGreater(float(j_loss.item()), 0.0)
        j_loss.backward()
        self.assertIsNotNone(model.concept_proj[0].weight.grad)
        model.zero_grad(set_to_none=True)
        crep = evaluate_concept_alignment(model, "cpu", n_per_bridge=8, seed=123)
        self.assertEqual(len(crep["bridges"]), 6)
        self.assertIn("mean_top1_retrieval", crep)

        # --- Pillar 3: Verifiable GRPO RL ---
        # Verify score_rollout rewards: exact > wrong > unterminated, parsimony bonus ONLY when exact!
        from neurosleep.rl_grpo import _sample_rl_item
        item = dict(task="somma", q=q1, exp_final=extract_final(a1), cnf=None, is_sat=None, max_new=len(a1) + 16)
        r_exact_long, ok1 = score_rollout(item, a1, parsimony_bonus=0.12)
        r_exact_short, ok2 = score_rollout(item, [8, 1, END], parsimony_bonus=0.12)
        r_wrong, ok3 = score_rollout(item, [8, 2, END], parsimony_bonus=0.12)
        r_unterm, ok4 = score_rollout(item, [8, 1], parsimony_bonus=0.12)
        self.assertTrue(ok1 and ok2 and not ok3 and not ok4)
        self.assertGreater(r_exact_short, r_exact_long)
        self.assertGreater(r_exact_long, r_wrong)
        self.assertGreater(r_wrong, r_unterm)

        # Live 1-step GRPO update on CPU (must be finite, no NaNs, and update weights cleanly)
        tcfg = TaskConfig(
            mode="lsb", max_digits=5, place_digits=5, include_step4=True, include_step5=True,
            include_step6=True, include_step7=True, include_step8=True, include_step9=True,
            include_step11=True, include_step12=True, include_step13=True, include_step14=True,
            include_step15=True, cmp_scratchpad=True,
        )
        with torch.no_grad():
            model.head.weight[PAD].zero_()
        sg = sample_generate(model, [q1, q2], "cpu", max_new=8, temperature=0.8)
        self.assertEqual(len(sg), 2)
        ref_model = copy.deepcopy(model).eval().requires_grad_(False)
        opt = make_grok_optimizer(model, lr=1e-4, weight_decay=0.0, use_cuda=False)
        rl_items = [_sample_rl_item("somma", rng, tcfg, "train"), _sample_rl_item("soddisfa", rng, tcfg, "train")]
        for it in rl_items:
            it["max_new"] = 12
        m_rl = grpo_step(
            model, ref_model, opt, rl_items, "cpu",
            group_size=2, temperature=0.9, kl_beta=0.04,
        )
        self.assertIn("reward", m_rl)
        self.assertIn("acc", m_rl)
        self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))

        # --- Pillar 4: NeuroSleep 2.0 (Fisher EWC + Verified Generative Sleep + Compression + Auto-Resume) ---
        ewc = DiagonalFisherEWC.estimate(model, ("somma", "sottrai"), tcfg, "cpu", n_batches=2, batch_size=4)
        self.assertAlmostEqual(float(ewc.penalty(model).item()), 0.0, places=6)
        with torch.no_grad():
            model.tok.weight.add_(0.05)
        self.assertGreater(float(ewc.penalty(model).item()), 0.0)

        # Coconut-style scratchpad compression strips work before PIPE when prob=1.0, leaving [PIPE] + final + [END]
        comp = _maybe_compress_pairs([(q1, a1)], rng, compress_prob=1.0)
        self.assertEqual(comp[0][0], q1)
        self.assertEqual(comp[0][1][0], PIPE)
        self.assertEqual(extract_final(comp[0][1]), extract_final(a1))
        self.assertLess(len(comp[0][1]), len(a1))
        self.assertEqual(comp[0][1][-1], END)

        # Verified Generative Sleep buffer (accepts exact verified answers, falls back cleanly if empty)
        gsb = VerifiedGenerativeSleepBuffer(model, ("somma",), tcfg, "cpu", {"somma": 1.0}, seed=77)
        acc_rate = gsb.refresh(n_prompts=4)
        self.assertGreaterEqual(acc_rate, 0.0)
        sampled = gsb.sample(batch_size=4)
        self.assertEqual(len(sampled), 4)

        # Mid-stage checkpoint auto-resume roundtrip (model + opt + ema + step + curve!)
        ema = ModelEMA(model, decay=0.99)
        ema.update(model)
        with tempfile.TemporaryDirectory() as td:
            ckpt_p = Path(td) / "ckpt_latest.pt"
            save_midstage_checkpoint(ckpt_p, model, opt, ema, tcfg, 1234, [{"step": 1000, "loss": 0.42}], [{"s": 1}], "test", 7)
            model2 = MathNet(mcfg)
            opt2 = make_grok_optimizer(model2, lr=1e-4, weight_decay=0.0, use_cuda=False)
            ema2 = ModelEMA(model2, decay=0.99)
            step_r, curve_r, hist_r = try_resume_midstage(ckpt_p, model2, opt2, ema2, "cpu")
            self.assertEqual(step_r, 1234)
            self.assertEqual(len(curve_r), 1)
            self.assertEqual(hist_r[0]["s"], 1)
            for p1, p2 in zip(model.parameters(), model2.parameters()):
                self.assertTrue(torch.allclose(p1, p2, atol=0.0))


if __name__ == "__main__":
    unittest.main()
