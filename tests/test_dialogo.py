"""Unit tests for the NeuroSleep desktop console (encoding, verification, and checkpoint loading)."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.dialogo import Reply, ask_model, verify_reply
from neurosleep.models import MathNet, ModelConfig
from neurosleep.tasks import TaskConfig, addition_answer
from neurosleep.train import load_checkpoint, save_checkpoint
from neurosleep.vocab import END, OBJ, decode_tokens


class DialogoTest(unittest.TestCase):
    def test_verify_reply_catches_right_and_wrong_answers(self):
        good_tokens = addition_answer(27, 15, mode="cot")
        good = Reply("somma 27 15", good_tokens, decode_tokens(good_tokens, False), decode_tokens(good_tokens, True))
        self.assertTrue(verify_reply(good)[0])

        bad_tokens = addition_answer(27, 16, mode="cot")
        bad = Reply("somma 27 15", bad_tokens, decode_tokens(bad_tokens, False), decode_tokens(bad_tokens, True))
        self.assertFalse(verify_reply(bad)[0])

        show_ok = Reply("mostra 3", [OBJ, 1, OBJ, 2, OBJ, 3, END], "● 1 ● 2 ● 3", "● 1 ● 2 ● 3")
        self.assertTrue(verify_reply(show_ok)[0])

        show_bad = Reply("mostra 3", [OBJ, 1, OBJ, 2, END], "● 1 ● 2", "● 1 ● 2")
        self.assertFalse(verify_reply(show_bad)[0])

    def test_checkpoint_roundtrip_and_ask_model(self):
        mcfg = ModelConfig(arch="prefix_hybrid", width=32, depth=2, heads=2, pos="alibi", recurrent=True)
        tcfg = TaskConfig(mode="cot", max_count=6, max_digits=2, place_digits=2)
        net = MathNet(mcfg)
        with TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "model.pt"
            save_checkpoint(ckpt, net, tcfg, extra=dict(regime="test"))
            loaded, loaded_tcfg, meta = load_checkpoint(ckpt, device="cpu")
            self.assertEqual(meta["regime"], "test")
            self.assertEqual(loaded_tcfg.mode, "cot")
            reply = ask_model(loaded, loaded_tcfg, "cpu", "somma 12 3")
            self.assertIsInstance(reply.final_display, str)


if __name__ == "__main__":
    unittest.main()
