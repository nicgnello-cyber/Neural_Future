import argparse
import random
import unittest

import torch

from experiments import numero as nu


class NumeroTest(unittest.TestCase):
    def test_examples(self):
        self.assertEqual(nu.example("count", 3), ([nu.COUNT, nu.OBJ, nu.OBJ, nu.OBJ, nu.EQ], [3, nu.END]))
        self.assertEqual(nu.example("count", 11, aloud=True)[1][-6:], [1, 0, nu.SEP, 1, 1, nu.END])
        self.assertEqual(nu.said(nu.example("count", 11, aloud=True)[1]), 11)
        self.assertEqual(nu.example("count", 0, aloud=True)[1], [0, nu.END])
        self.assertEqual(nu.example("next", 399)[1], [4, 0, 0, nu.END])
        self.assertEqual(nu.example("prev", 1000)[1], [9, 9, 9, nu.END])
        self.assertEqual(nu.example("cmp_digits", 1003, 998)[1], [nu.GT, nu.END])
        self.assertEqual(nu.example("cmp_objects", 2, 2)[0], [nu.CMP, nu.OBJ, nu.OBJ, nu.SEP, nu.OBJ, nu.OBJ, nu.EQ])

    def test_draw_respects_the_sizes(self):
        rng = random.Random(0)
        for _ in range(2000):
            task = rng.choice(nu.TASKS)
            a, b = nu.draw(task, rng, (21, 40), (4, 6))
            if task in nu.OBJECT_TASKS:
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
        model = nu.Net(width=32, depth=2, heads=2)
        rep = nu.report(model, args, random.Random(1), "cpu")
        self.assertEqual(len(rep["exam"]), 2 * len(nu.TASKS))
        self.assertTrue(all(0 <= v <= 1 for v in rep["exam"].values()))
        self.assertEqual(len(rep["probes"]), 2)

    def test_probe_reads_a_linear_code(self):
        h = torch.randn(40, 16)
        y = h @ torch.randn(16) + 3
        w = nu.ridge(h[:20], y[:20], lam=1e-6)
        self.assertGreater(nu.r2(w, h[20:], y[20:]), 0.99)


if __name__ == "__main__":
    unittest.main()
