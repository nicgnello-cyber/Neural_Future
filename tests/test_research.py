import contextlib
import io
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from neurosleep.data import BOS, EOS, TextWindows, load_text, load_toy
from neurosleep.engine import parameter_count, run
from neurosleep.learning import BOUNDS, offspring
from neurosleep.model import TinyTransformer, encode, recycle_dormant, resize_mlp
from run import parse_args

ROOT = Path(__file__).resolve().parents[1]


class ResearchTests(unittest.TestCase):
    def test_expansion_round_trip_and_sleep(self):
        model = TinyTransformer(width=16, depth=1, heads=2).eval()
        x = encode(["m3,7="])
        original = model(x).detach()
        resize_mlp(model, 96)
        self.assertTrue(torch.allclose(original, model(x), atol=1e-6))
        resize_mlp(model, 64)
        self.assertTrue(torch.allclose(original, model(x), atol=1e-6))
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            args = parse_args(["--output",root,"--device","cpu","--growth","1.5","--strategy","fixed",
                               "--width","16","--depth","1","--population","1","--generations","1",
                               "--initial-steps","1","--awake-steps","1","--sleep-steps","2","--batch","4"])
            result = run(args)
            row = json.loads((Path(root)/"history.jsonl").read_text().splitlines()[1])
            self.assertGreater(row["wake_parameters"],result["parameters"])
            self.assertEqual(row["final_parameters"],result["parameters"])
            self.assertEqual(row["sleep"]["distilled_targets"],8)
            ckpt = torch.load(Path(root)/"champion.pt",weights_only=True)
            TinyTransformer(**ckpt["config"]).load_state_dict(ckpt["model"])

    def test_extended_split_keeps_reversed_pairs_together(self):
        data, _, _ = load_toy(42, True)
        seen = set()
        for ds in data["old"].values():
            group = {tuple(sorted((row[1].item(),row[3].item()))) for row in ds.tensors[0]}
            self.assertTrue(seen.isdisjoint(group))
            seen.update(group)
        self.assertEqual(len(seen),55)

    def test_lm_causal_and_tied(self):
        model = TinyTransformer(width=16, depth=2, heads=2, vocab_size=259).eval()
        a = torch.tensor([[12, 50, 90, 200]])
        b = torch.tensor([[12, 50, 60, 170]])
        with torch.no_grad():
            out = model(a, all_positions=True)
            self.assertTrue(torch.allclose(out[:, :2], model(b, all_positions=True)[:, :2], atol=1e-6))
            self.assertTrue(torch.allclose(out[:, -1], model(a), atol=1e-6))
        self.assertIs(model.token.weight, model.head.weight)
        self.assertEqual(sum(p.numel() for p in model.parameters()),
                         parameter_count(dict(width=16, depth=2, max_seq=32, vocab_size=259)))

    def test_utf8_windows_are_shifted_and_cover_boundary(self):
        documents = ["caffè".encode(), b"12345678"]
        ds = TextWindows(documents, 4)
        seen, positions = [], []
        for x, y in ds:
            mask = y != -100
            seen += y[mask].tolist()
            positions += x[mask].tolist()
        self.assertEqual(seen, [*documents[0],EOS,*documents[1],EOS])
        self.assertEqual(positions, [BOS,*documents[0],BOS,*documents[1]])

    def test_splits_before_windows_and_duplicates(self):
        data, h, manifest = load_text(ROOT/"examples"/"corpus", 8, 42)
        self.assertEqual(h, load_text(ROOT/"examples"/"corpus", 32, 42)[1])
        docs = [doc for task in data.values() for ds in task.values() for doc in ds.documents]
        self.assertEqual(len(docs), len(set(docs)))
        self.assertEqual(len(manifest), 3)
        with tempfile.TemporaryDirectory() as root:
            p = Path(root)/"domain"
            p.mkdir()
            (p/"a.txt").write_text("Salut\n salut \n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError,"Duplicate"):
                load_text(root,32,42)

    def test_reset_changes_only_selected_units(self):
        model = TinyTransformer(width=16, depth=1, heads=2)
        fc1, fc2 = model.blocks[0].fc1, model.blocks[0].fc2
        w, b, out = (t.detach().clone() for t in (fc1.weight,fc1.bias,fc2.weight))
        report = recycle_dormant(model,encode(["m3,7="]),100.,0.125)
        selected = (fc2.weight==0).all(0)
        self.assertEqual(report["recycled"],8)
        self.assertEqual(selected.sum().item(),8)
        self.assertTrue((fc1.weight[selected]!=w[selected]).any(1).all())
        self.assertTrue((fc1.bias[selected]!=b[selected]).all())
        self.assertTrue(torch.equal(fc1.weight[~selected], w[~selected]))
        self.assertTrue(torch.equal(fc2.weight[:,~selected], out[:,~selected]))

    def test_genes_inherited_only_in_evolution(self):
        start = {k:(a+b)/2 for k,(a,b) in BOUNDS.items()}
        c = offspring(start,"evolve",random.Random(7))
        self.assertNotEqual(start,c)
        self.assertNotEqual(c,offspring(c,"evolve",random.Random(7)))
        self.assertEqual(offspring(start,"random",random.Random(7)),offspring(c,"random",random.Random(7)))
        self.assertEqual(start,offspring(start,"fixed",random.Random(8)))
        self.assertTrue(all(BOUNDS[k][0]<=v<=BOUNDS[k][1] for k,v in c.items()))

    def test_resume_cpu_matches_uninterrupted_and_test_is_final(self):
        from neurosleep import engine
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            opts = ["--device","cpu","--width","16","--depth","1","--batch","4","--generations","3",
                    "--population","2","--lineages","2","--initial-steps","3","--awake-steps","2",
                    "--sleep-steps","2","--extended","--min-gain","0"]
            full, paused = Path(root)/"full", Path(root)/"paused"
            def args(out, *extra):
                return parse_args(opts+["--output",str(out),*extra])
            expected = run(args(full))
            with patch.object(engine,"evaluate",wraps=engine.evaluate) as ev:
                run(args(paused,"--stop-after","1"))
                self.assertNotIn("test",[c.args[3] for c in ev.call_args_list])
            self.assertFalse((paused/"result.json").exists())
            with self.assertRaises(ValueError):
                run(args(paused,"--resume","--seed","100"))
            actual = run(args(paused,"--resume"))
            self.assertEqual(expected,actual)
            states = [torch.load(p/"champion.pt",map_location="cpu",weights_only=True) for p in (full,paused)]
            for k, v in states[0]["model"].items():
                self.assertTrue(torch.equal(v,states[1]["model"][k]))
            self.assertEqual(actual["training_steps"],27)
            for p in (full,paused):
                records=[json.loads(l) for l in (p/"history.jsonl").read_text().splitlines()]
                self.assertEqual(len(records),10)
            with patch.object(engine,"evaluate",side_effect=AssertionError("Repeated test")):
                self.assertEqual(run(args(paused,"--resume")),actual)
            with self.assertRaises(FileExistsError):
                run(args(paused))

    def test_rollback_and_matched_ablations(self):
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            common = ["--device","cpu","--width","16","--depth","1","--batch","1","--accum","2",
                      "--generations","1","--population","2","--initial-steps","1","--awake-steps","1",
                      "--sleep-steps","3","--min-gain","2"]
            budgets = set()
            for method in ("combined","recycle","replay","finetune"):
                p = Path(root)/method
                args=parse_args(common+["--output",str(p),"--method",method])
                res=run(args)
                rows=[json.loads(s) for s in (p/"history.jsonl").read_text().splitlines()]
                self.assertEqual(res["champion"],"g0")
                self.assertEqual(rows[-1]["decision"],"rollback")
                self.assertEqual(rows[1]["teacher_windows"]>0,method in ("combined","replay"))
                if method in ("replay","finetune"):
                    self.assertEqual(rows[1]["recycled"]["recycled"],0)
                budgets.add((res["training_steps"],res["training_input_tokens"]))
            self.assertEqual(budgets,{(9,90)})

    def test_crash_between_commit_and_export(self):
        from neurosleep import engine
        with tempfile.TemporaryDirectory() as root, contextlib.redirect_stdout(io.StringIO()):
            opts = ["--output", root, "--device", "cpu", "--width", "16", "--depth", "1",
                    "--batch", "4", "--generations", "1", "--population", "1", "--initial-steps", "1",
                    "--awake-steps", "1", "--sleep-steps", "1"]
            publish = engine.publish
            def fail_after_commit(folder, state):
                if state["generation"] == 1:
                    raise OSError("simulated interruption")
                publish(folder, state)
            with patch.object(engine, "publish", side_effect=fail_after_commit):
                with self.assertRaisesRegex(OSError, "simulated interruption"):
                    run(parse_args(opts))
            with patch.object(engine, "candidate", side_effect=AssertionError("Repeated candidate")):
                result = run(parse_args(opts + ["--resume"]))
            history = (Path(root)/"history.jsonl").read_text().splitlines()
            self.assertEqual(len(history), 3)
            self.assertEqual(json.loads(history[-1])["lineages"], [result["champion"]])

