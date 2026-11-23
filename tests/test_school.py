import argparse
import random
import unittest

from experiments import school as sc


class SchoolTest(unittest.TestCase):
    def test_worksheet_is_the_column_method(self):
        rng = random.Random(0)
        for trace in (True, False):
            for _ in range(200):
                a, b = rng.randrange(10 ** rng.randint(1, 12)), rng.randrange(10 ** rng.randint(1, 12))
                tok, role, col, start = sc.worksheet(a, b, trace)
                self.assertEqual(sc.read_answer(tok, trace), a + b)
                self.assertEqual(len(tok), len(role))
                self.assertEqual(len(tok), len(col))
                self.assertEqual(tok[start - 1], sc.EQ)
        tok, role, col, _ = sc.worksheet(437, 85, True)
        # "437+85=" then column 1: 7 5 carry 0 -> write 2 carry 1; column 2: 3 8 1 -> 2 1; column 3: 4 0 1 -> 5 0
        self.assertEqual(tok[8:], [7, 5, 0, 2, 1, sc.SEP, 3, 8, 1, 2, 1, sc.SEP, 4, 0, 1, 5, 0, sc.SEP, sc.END])
        self.assertEqual(col[1:4], [3, 2, 1])  # 4 is in the hundreds column

    def test_subtraction_and_multiplication_worksheets(self):
        rng = random.Random(1)
        for trace in (True, False):
            for _ in range(300):
                a, b = rng.randrange(10 ** rng.randint(1, 12)), rng.randrange(10 ** rng.randint(1, 12))
                a, b = max(a, b), min(a, b)
                self.assertEqual(sc.read_answer(sc.worksheet(a, b, trace, "-")[0], trace), a - b)
                d = rng.randrange(10)
                self.assertEqual(sc.read_answer(sc.worksheet(a, d, trace, "*")[0], trace), a * d)
        tok = sc.worksheet(1000, 1, True, "-")[0]
        # column 1: 0-1 borrows; columns 2-3: 0-0-1 borrows again; column 4: 1-0-1 = 0, no borrow
        self.assertEqual(tok[tok.index(sc.EQ) + 1:], [0, 1, 0, 9, 1, sc.SEP, 0, 0, 1, 9, 1, sc.SEP,
                                                      0, 0, 1, 9, 1, sc.SEP, 1, 0, 1, 0, 0, sc.SEP, sc.END])
        tok = sc.worksheet(99, 9, True, "*")[0]
        self.assertEqual(tok[tok.index(sc.EQ) + 1:], [9, 9, 0, 1, 8, sc.SEP, 9, 9, 8, 9, 8, sc.SEP, sc.END])

    def test_only_the_answer_is_learned(self):
        args = argparse.Namespace(trace=True)
        x, y = sc.batch([(437, 85), (9, 9)], args, [0, 5], "cpu")
        first = (y[0] != -100).nonzero()[0].item()
        self.assertEqual(x["tok"][0, first].item(), sc.EQ)  # the first checked box comes right after "="
        self.assertEqual(x["col"][1, 1].item(), 1 + 5)  # the offset shifts every column, not the separators
        self.assertEqual(x["col"][1, 2].item(), 0)


if __name__ == "__main__":
    unittest.main()
