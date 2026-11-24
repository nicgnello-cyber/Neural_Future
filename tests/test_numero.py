import argparse
import random
import unittest

import torch

from experiments import numero as nu


class NumeroTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(nu.example("count", 3), ([nu.COUNT, nu.OBJ, nu.OBJ, nu.OBJ, nu.EQ], [3, nu.END]))
        self.assertEqual(nu.example("count", 11, aloud=True)[1][-7:], [nu.OBJ, 1, 0, nu.OBJ, 1, 1, nu.END])
        self.assertEqual(nu.example("show", 11, aloud=True)[1], nu.example("count", 11, aloud=True)[1])
        self.assertEqual(nu.said(nu.example("count", 11, aloud=True)[1]), 11)
        self.assertEqual(nu.objects(nu.example("show", 11, aloud=True)[1]), [nu.OBJ] * 11)
        self.assertEqual(nu.objects(nu.example("show", 4)[1]), [nu.OBJ] * 4)
        self.assertEqual(nu.example("count", 0, aloud=True)[1], [0, nu.END])
        self.assertEqual(nu.objects(nu.example("count", 0, aloud=True)[1]), [])
        self.assertEqual(nu.example("match", 7, 6)[1], [nu.NO, nu.END])
        self.assertEqual(nu.example("cmp_both", 7, 3)[0][:3], [nu.CMP, 7, nu.OBJ])
        self.assertEqual(nu.example("cmp_mixed", 2, 3)[0], [nu.CMP, 2, nu.SEP, nu.OBJ, nu.OBJ, nu.OBJ, nu.EQ])
        self.assertEqual(nu.example("next_objects", 5)[1], [6, nu.END])
        # count on from 98: two objects, said 99 and 100
        self.assertEqual(nu.example("count_on", 98, 2, aloud=True),
                         ([nu.COUNT, 9, 8, nu.SEP, nu.OBJ, nu.OBJ, nu.EQ], [nu.OBJ, 9, 9, nu.OBJ, 1, 0, 0, nu.END]))
        self.assertEqual(nu.example("count_on", 98, 2)[1], [1, 0, 0, nu.END])
        self.assertEqual(nu.example("count_on", 7, 0, aloud=True)[1], [7, nu.END])
        # show from 98 up to 100, and the questions that first count a row aloud
        self.assertEqual(nu.example("show_on", 98, 100, aloud=True)[1], [nu.OBJ, 9, 9, nu.OBJ, 1, 0, 0, nu.END])
        self.assertEqual(nu.example("show_on", 98, 100)[1], [nu.OBJ, nu.OBJ, nu.END])
        self.assertEqual(nu.example("match", 2, 2, aloud=True)[1], [nu.OBJ, 1, nu.OBJ, 2, nu.SEP, nu.YES, nu.END])
        self.assertEqual(nu.example("next_objects", 1, aloud=True)[1], [nu.OBJ, 1, nu.SEP, 2, nu.END])
        self.assertEqual(nu.verdict_of(nu.example("cmp_mixed", 2, 3, aloud=True)[1]), nu.LT)
        self.assertEqual(nu.example("next", 399)[1], [4, 0, 0, nu.END])
        self.assertEqual(nu.example("prev", 1000)[1], [9, 9, 9, nu.END])
        self.assertEqual(nu.example("cmp_digits", 1003, 998)[1], [nu.GT, nu.END])
        self.assertEqual(nu.example("cmp_objects", 2, 2)[0], [nu.CMP, nu.OBJ, nu.OBJ, nu.SEP, nu.OBJ, nu.OBJ, nu.EQ])

    def test_draw_respects_the_sizes(self):
        rng = random.Random(0)
        for _ in range(2000):
            task = rng.choice(nu.TASKS)
            a, b = nu.draw(task, rng, (21, 40), (4, 6))
            if task == "count_on":
                self.assertTrue(1000 <= a < 10 ** 6 and 21 <= b <= 40)
            elif task == "show_on":
                self.assertTrue(1000 <= a < 10 ** 6 and 21 <= b - a <= 40)
            elif task == "match":
                self.assertTrue(21 <= a <= 40 and abs(a - b) <= 2)  # a near miss may step just outside
            elif task in nu.OBJECT_TASKS:
                self.assertTrue(21 <= a <= 40 and 21 <= b <= 40)
            elif task == "prev":
                self.assertTrue(1000 <= a <= 10 ** 6, a)  # a carry case may reach the next power of ten
            else:
                self.assertTrue(1000 <= a < 10 ** 6, a)

    def test_only_the_answer_is_learned(self):
        x, y = nu.batch([nu.example("next", 9), nu.example("count", 2)], "cpu")
        self.assertEqual(y[0].tolist()[:3], [-100, -100, 1])  # the "=" (third) predicts the first digit of 10
        self.assertEqual([t for t in y[0].tolist() if t != -100], [1, 0, nu.END])
        self.assertEqual([t for t in y[1].tolist() if t != -100], [2, nu.END])

    def test_exam_runs_on_an_untrained_net(self):
        torch.manual_seed(0)
        args = argparse.Namespace(count=4, digits=2, exam_size=8, aloud=False)
        for pos, recurrent, window in (("none", False, 0), ("rope", False, 0), ("none", True, 0), ("none", True, 4)):
            model = nu.Net(width=32, depth=2, heads=2, pos=pos, recurrent=recurrent, window=window)
            rep = nu.report(model, args, random.Random(1), "cpu")
            self.assertEqual(len(rep["exam"]), 2 * len(nu.TASKS))
            self.assertTrue(all(0 <= v <= 1 for v in rep["exam"].values()))
            self.assertEqual(len(rep["probes"]), 2)

    def test_local_heads_do_not_see_far(self):
        torch.manual_seed(0)
        block = nu.WindowBlock(8, 2, window=3).eval()
        x = torch.randn(1, 10, 8)
        y = x.clone()
        y[0, 0] += torch.randn(8)  # change the first symbol (not by a constant: the LayerNorm would remove it)
        block.attn.out_proj.weight.data[:, 4:] = 0  # keep only the local head (the first half of the channels)
        out_x, out_y = block(x), block(y)
        self.assertTrue(torch.allclose(out_x[0, 3:], out_y[0, 3:], atol=1e-5))
        self.assertFalse(torch.allclose(out_x[0, 1], out_y[0, 1], atol=1e-5))

    def test_rope_depends_only_on_distance(self):
        torch.manual_seed(0)
        q, k = torch.randn(1, 1, 1, 8), torch.randn(1, 1, 1, 8)
        dots = []
        for shift in (0, 5):  # the same two vectors 3 apart, at two places in the sequence
            t = torch.zeros(1, 1, 3 + shift + 1, 8)
            qs, ks = t.clone(), t.clone()
            qs[:, :, 3 + shift] = q
            ks[:, :, shift] = k
            dots.append(float((nu.rope(qs)[:, :, 3 + shift] * nu.rope(ks)[:, :, shift]).sum()))
        self.assertAlmostEqual(dots[0], dots[1], places=4)

    def test_probe_reads_a_linear_code(self):
        h = torch.randn(40, 16)
        y = h @ torch.randn(16) + 3
        w = nu.ridge(h[:20], y[:20], lam=1e-6)
        self.assertGreater(nu.r2(w, h[20:], y[20:]), 0.99)


if __name__ == "__main__":
    unittest.main()
