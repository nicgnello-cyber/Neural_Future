"""Unit tests for NeuroSleep v10 tagged corpus builder, extended math prose, no-op traps, and zero-leakage."""
from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from neurosleep.v10.build_corpus_v10 import (
    build_v10_corpus,
    convert_camoscio_italian,
    convert_italian_conversations,
)
from neurosleep.v10.math_prose_v10 import (
    build_chat_identity_chains,
    sample_math_v10_item,
    sample_math_verify_item,
    sample_multistep_agentic_item,
    sample_noop_trap_item,
    sample_uncertain_item,
)
from neurosleep.v10.modes import MODE_TO_ID, V10_MODES


class NeuroSleepV10CorpusTest(unittest.TestCase):
    def test_v10_generators_and_modes(self):
        rng = random.Random(42)
        seen_prefixes: set[str] = set()
        for _ in range(120):
            cl, ch, (pr, fm) = sample_math_v10_item(rng, "train")
            self.assertEqual(cl["mode"], "MATE")
            self.assertEqual(ch["mode"], "MATE")
            seen_prefixes.add(fm.split()[0])
            self.assertTrue(any(s.startswith("TOOL: ") for s in ch["steps"]))
        # Verify broad coverage across new v10 math commands
        for expected in ("calcola", "risolvi2", "potenza", "radice", "modulo", "ass", "deriva", "fattoriale"):
            self.assertIn(expected, seen_prefixes)

        # Verify math truth-checking (`5 + 5 = 13 -> falso`)
        cl_v, ch_v, (_, fm_v) = sample_math_verify_item(rng, "train")
        self.assertTrue(fm_v.startswith("verifica "))
        self.assertEqual(ch_v["mode"], "MATE")

        # Verify 2-call Agentic Concept Loop chains have >= 2 TOOL: steps
        ms = sample_multistep_agentic_item(rng, "train")
        self.assertEqual(ms["mode"], "MATE")
        self.assertGreaterEqual(sum(1 for s in ms["steps"] if s.startswith("TOOL: ")), 2)

        # Verify no-op traps NEVER ask for a tool (`formal == 'non'`)
        nt, (pr_n, fm_n) = sample_noop_trap_item(rng, "train")
        self.assertEqual(nt["mode"], "RAGIONAMENTO")
        self.assertEqual(fm_n, "non")

        # Verify chat identity & uncertain OOD
        tr_c, te_c = build_chat_identity_chains(rng, n_train=40, n_test=10)
        self.assertEqual(len(tr_c), 40)
        self.assertTrue(all(c["mode"] == "CHAT" for c in tr_c))
        u_ch, (_, u_fm) = sample_uncertain_item(rng, "train")
        self.assertEqual(u_ch["mode"], "INCERTO")
        self.assertEqual(u_fm, "non")

    def test_chat_converters(self):
        c1 = convert_italian_conversations([{
            "conversation": [
                {"role": "user", "content": "Ciao! Come posso cucinare le verdure in modo gustoso?"},
                {"role": "assistant", "content": "Puoi saltarle in padella con olio extravergine, aglio e spezie."},
            ]
        }], "train")
        self.assertEqual(len(c1), 1)
        self.assertEqual(c1[0]["mode"], "CHAT")
        self.assertEqual(c1[0]["mode_id"], MODE_TO_ID["CHAT"])

        c2 = convert_camoscio_italian([{
            "instruction": "Cos'è una metafora?",
            "input": "",
            "output": "Una figura retorica che trasferisce il significato di una parola a un'altra.",
        }], "train")
        self.assertEqual(len(c2), 1)
        self.assertEqual(c2[0]["mode"], "CHAT")

    def test_offline_v10_corpus_build_zero_leakage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "data_v10"
            raw_dir = root / "raw_it"
            raw_dir.mkdir()
            (raw_dir / "racconto.txt").write_text(
                "Il treno attraversava lentamente la pianura nebbiosa del mattino. "
                "I campi erano coperti di brina argentea sotto il sole pallido. "
                "Nessuno parlava nello scompartimento quasi vuoto. "
                "Alla fermata successiva salì un musicista con un violino.",
                encoding="utf-8",
            )
            rep = build_v10_corpus(
                out_dir=out_dir,
                raw_dir=raw_dir,
                vocab_size=512,
                n_synth_train_clusters=60,
                n_synth_test_clusters=24,
                n_synth_train_chains=60,
                n_synth_test_chains=24,
                n_math_v10_train=40,
                n_math_v10_test=10,
                n_verify_train=20,
                n_verify_test=10,
                n_multistep_train=20,
                n_multistep_test=10,
                n_noop_train=20,
                n_noop_test=10,
                n_uncertain_train=20,
                n_uncertain_test=10,
                n_chat_id_train=30,
                max_local_books_chains=20,
                offline_only=True,
                seed=1001,
            )
            self.assertTrue(rep["synthetic_audit"]["passed"])
            self.assertEqual(rep["full_leaked_test_entities"], [])
            # Verify all core offline modes exist in train chains!
            for m in ("CHAT", "RAGIONAMENTO", "MATE", "NARRATIVA", "INCERTO"):
                self.assertGreater(rep["train_chains_by_mode"].get(m, 0), 0, f"Missing mode {m}!")
            self.assertTrue((out_dir / "formal_pairs_train.jsonl").exists())
            self.assertTrue((out_dir / "tokenizer.json").exists())


if __name__ == "__main__":
    unittest.main()
