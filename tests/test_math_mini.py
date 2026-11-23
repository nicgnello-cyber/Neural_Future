import json
import tempfile
import unittest
from pathlib import Path

from experiments import math_mini as mm


def body(task, row):
    ids = task.ids[row].tolist()
    return ids[1:ids.index(mm.EOS)]  # drop BOS and padding, keep the task symbol


class MathMiniTest(unittest.TestCase):
    def test_encode_parse_roundtrip(self):
        task = mm.Task("mul", 1, "cpu")
        row = int(task.train[0])
        a, b = divmod(row, len(task.rb))
        self.assertEqual(mm.parse(task, body(task, row)), row)
        _, y, ans = mm.tensors([(task, task.train[:1])], "cpu")
        self.assertEqual(int(ans.sum()), len(str(a * b)) + 1)  # reversed answer + EOS
        self.assertEqual(int((y != -100).sum()), len(body(task, row)))  # all but the given symbol, + EOS
        held = next(iter(task.held))
        self.assertIsNone(mm.parse(task, body(task, held)))  # held-out problems never become dreams
        wrong = body(task, row)[:-1] + [(body(task, row)[-1] + 1) % 10]
        self.assertIsNone(mm.parse(task, wrong))
        self.assertEqual(mm.check(task, wrong), (row, False))  # dream_fix keeps it; training uses the true answer
        self.assertIsNone(mm.check(task, body(task, held)))  # held-out stays out even when corrected
        counts = mm.allocate(10, ["a", "b", "c"], {"a": 0.9, "b": 0.1, "c": 0.1})
        self.assertEqual((sum(counts.values()), counts["a"] > counts["b"]), (10, True))
        self.assertEqual(mm.allocate(10, ["a", "b", "c"]), {"a": 4, "b": 3, "c": 3})

    def test_grow_wake_freezes_old_units(self):
        args = mm.parse_args(["--scale", "toy", "--device", "cpu", "--batch", "8", "--grow-units", "8"])
        task = mm.Task("mul", 1, "cpu")
        model = mm.new_model(args, 1)
        old = model.blocks[0].fc1.out_features
        mm.resize_mlp(model, old + args.grow_units)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        trainer = mm.Trainer(model, args, 10, decay=0.0)
        for _ in range(3):
            trainer.step(model, [(task, task.train[:8])], frozen=old)
        for name, value in model.state_dict().items():
            changed = value != before[name]
            if name.endswith(("fc1.weight", "fc1.bias")):
                self.assertFalse(changed[:old].any(), name)
                self.assertTrue(changed[old:].any(), name)
            elif name.endswith("fc2.weight"):
                self.assertFalse(changed[:, :old].any(), name)
                self.assertTrue(changed[:, old:].any(), name)
            elif "attn" in name and name.endswith("weight"):
                self.assertTrue(changed.any(), name)  # attention keeps learning in the wake
        grown = mm.new_model(args, 1)
        for k in range(1, len(mm.ORDER)):
            mm.resize_mlp(grown, old + k * args.grow_units)
        big = mm.new_model(args, 1, mm.final_hidden(args))
        self.assertEqual(mm.parameters(grown), mm.parameters(big))  # dream_big = dream_grow's final size

    def test_all_arms_same_budget(self):
        with tempfile.TemporaryDirectory() as root:
            args = mm.parse_args(["--output", root, "--scale", "toy", "--device", "cpu", "--seeds", "1",
                                  "--base-steps", "3", "--wake", "2", "--sleep", "8", "--batch", "8",
                                  "--memory", "8", "--rounds", "2", "--dream-candidates", "16",
                                  "--dream-top", "4", "--dream-random", "2", "--grow-units", "8"])
            mm.run(args)
            logs = [json.loads(p.read_text()) for p in Path(root).glob("seed-1/*.json")]
            self.assertEqual(len(logs), len([a for a in mm.ARMS if a not in mm.HARD]))
            steps = {log["arm"]: log["steps"] for log in logs}
            self.assertEqual(steps.pop("dream_extra"), 3 + 4 * (2 + 2 * 8))  # sleeps twice as long
            self.assertEqual(set(steps.values()), {3 + 4 * (2 + 8)})
            self.assertTrue((Path(root) / "REPORT.md").exists())

    def test_suites(self):
        try:
            mm.configure("twenty")
            self.assertEqual(len(mm.ORDER), 20)
            self.assertEqual(len(set(sym for sym, *_ in mm.TASKS.values())), 20)  # one symbol per task
            for sym, ra, rb, fn in mm.TASKS.values():
                self.assertLessEqual(len(f"{sym}{ra[-1]},{rb[-1]}={fn(ra[-1], rb[-1])}") + 2, mm.CTX + 1)
        finally:
            mm.configure("five")
        self.assertEqual(mm.CHARS, mm.BASE_CHARS)  # five-task runs keep their original vocabulary


if __name__ == "__main__":
    unittest.main()
