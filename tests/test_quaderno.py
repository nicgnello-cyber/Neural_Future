import math
import random
import unittest

import torch

from experiments import quaderno as q


class QuadernoTest(unittest.TestCase):
    def test_teacher_is_right_in_every_base(self):
        rng = random.Random(0)
        for base in (2, 7, 10, 16):
            for _ in range(60):
                a, b = rng.randrange(base ** rng.randint(1, 8)), rng.randrange(base ** rng.randint(1, 6))
                d = b or 1
                width = max(len(q.to_digits(a, base)), len(q.to_digits(b, base)))
                minus = ((a - b) % base ** width, int(a < b))  # below zero: the complement, and the borrow says so
                for op, x, y, want in (("+", a, b, (a + b,)), ("-", a, b, minus),
                                       ("*", a, b % base, (a * (b % base),)), ("*", a, b, (a * b,)),
                                       (":", a, d, divmod(a, d)), ("g", a, b, (math.gcd(a, b),))):
                    res = q.solve(q.to_digits(x, base), op, q.to_digits(y, base), base, q.teacher, [])
                    self.assertEqual(tuple(q.value(ds, base) for ds in res), want, (base, x, op, y))

    def test_division_counts_instead_of_guessing(self):
        sheets = q.lesson_sheets(9137, ":", 23, 10)
        top = sheets[0].boxes
        self.assertEqual([bx.tok for bx in top if bx.role == q.ANS], [3, 9, 7])  # 397
        self.assertEqual([bx.tok for bx in top if bx.role == q.REM], [6])
        # one counting sheet per subtraction tried: 9 -> 0, 91 -> 3, 913 -> 9, 9137 -> 7, each plus the last try
        op_of = lambda s: next(bx.tok for bx in s.boxes if not bx.learn and bx.tok in q.TOKEN_OP)  # the header's
        fit = [s for s in sheets if op_of(s) == q.FIT]
        self.assertEqual(len(fit), (0 + 1) + (3 + 1) + (9 + 1) + (7 + 1))
        big = q.lesson_sheets(98765432109876543210, "g", 12345678901234567, 10)
        self.assertLess(max(len(s.boxes) for s in big), 200)  # long numbers: deeper calls, never long sheets
        self.assertIsNone(q.solve([5], ":", [0], 10, q.teacher, []))  # no division by zero

    def test_long_multiplication_is_made_of_calls(self):
        sheets = q.lesson_sheets(437, "*", 25, 10)
        # the long sheet, then: 437x2 (b without its units), 437x5, 2185+8740
        self.assertEqual(len(sheets), 4)
        top = sheets[0].boxes
        self.assertEqual(sum(bx.tok == q.CALL for bx in top), 3)
        pasted = [bx for bx in top if bx.role == q.RES]
        self.assertTrue(pasted and not any(bx.learn for bx in pasted))  # results come back from the callee
        child_headers = [[bx.tok for bx in s.boxes if not bx.learn and bx.role in (q.A, q.B)] for s in sheets[1:]]
        self.assertEqual(child_headers, [[4, 3, 7, 2], [4, 3, 7, 5], [2, 1, 8, 5, 8, 7, 4, 0]])
        self.assertEqual([bx.tok for bx in top if bx.role == q.ANS], [1, 0, 9, 2, 5])
        # a longer multiplier means deeper calls, not longer sheets
        sizes = lambda n: max(len(s.boxes) for s in q.lesson_sheets(int("7" * n), "*", int("8" * n), 10))
        self.assertLess(sizes(12), 2 * sizes(6))

    def test_the_finger_points_at_the_address(self):
        sheets = q.lesson_sheets(9999, "*", 7, 10)
        x, y = q.tensors([sheets[0].boxes], [3], "cpu")
        boxes = sheets[0].boxes
        multiplier = next(i for i, bx in enumerate(boxes) if bx.role == q.B)
        for j, bx in enumerate(boxes[1:]):
            if bx.role == q.Y:  # every column sees the multiplier in the header, however far
                self.assertTrue(x["finger"][0, j, multiplier])
        top = q.lesson_sheets(437, "*", 25, 10)[0].boxes
        x, y = q.tensors([top], [0], "cpu")
        for j, bx in enumerate(top[1:]):
            if bx.role == q.ARG and bx.arow > 0:  # a copied digit sees its original
                src = next(i for i, s in enumerate(top) if (s.row, s.col) == (bx.arow, bx.acol) and s.role == q.RES)
                self.assertTrue(x["finger"][0, j, src])
        self.assertTrue((y[0][[not bx.learn for bx in top[1:]]] == -100).all())

    def test_a_mistake_in_a_called_sheet_reaches_the_answer(self):
        def clumsy(sheet, expected, nxt):  # writes every digit right, except the units of the first product
            if nxt.role == q.S and nxt.col == 1 and not clumsy.done:
                clumsy.done = True
                return (expected + 1) % sheet.base
            return expected
        clumsy.done = False
        ans = q.solve(q.to_digits(437, 10), "*", q.to_digits(25, 10), 10, clumsy, [])
        # 437x2 written as 875: shifted to 8750, the answer is 10 too much: the notebook reads what was written
        self.assertEqual(q.value(ans[0], 10), 437 * 25 + 10)

    def test_untrained_student_fills_a_sheet(self):
        torch.manual_seed(0)
        model = q.Student(width=32, depth=1, heads=2).eval()
        for op in ("*", ":", "g"):
            ans = q.answer(model, 37, op, 24)
            self.assertTrue(ans is None or all(isinstance(v, int) for v in ans))
        x, y = q.tensors([s.boxes for s in q.lesson_sheets(37, "*", 24, 10)], [0, 1, 2, 3], "cpu")
        self.assertEqual(model(**x).shape, (*y.shape, q.VOCAB))


if __name__ == "__main__":
    unittest.main()
