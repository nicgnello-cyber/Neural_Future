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
from neurosleep.v10.roles import extract_italian_semantic_roles, make_hard_negative_answer
from neurosleep.v10.verifier_v10 import (
    check_tool_call_grounding,
    compute_calibration_metrics,
    evaluate_v10_quality_gates,
    verify_formal_answer,
)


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
                book_span_len=6,
                offline_only=True,
                seed=1001,
            )
            self.assertTrue(rep["synthetic_audit"]["passed"])
            self.assertEqual(rep["full_leaked_test_entities"], [])
            self.assertTrue(rep["semantic_roles_annotated"])
            self.assertGreater(rep["oracle_verified_math_samples"], 50)
            # Verify all core offline modes exist in train chains!
            for m in ("CHAT", "RAGIONAMENTO", "MATE", "NARRATIVA", "INCERTO"):
                self.assertGreater(rep["train_chains_by_mode"].get(m, 0), 0, f"Missing mode {m}!")
            self.assertTrue((out_dir / "formal_pairs_train.jsonl").exists())
            self.assertTrue((out_dir / "tokenizer.json").exists())

    def test_semantic_roles_hard_negatives_and_v10_verifier_gates(self):
        # 1. Natural Italian semantic roles ("Marco va al cinema." -> agent=marco, action=va, target=cinema)
        r1 = extract_italian_semantic_roles("Marco va al cinema.", mode="CHAT")
        self.assertEqual(r1["agent"], "marco")
        self.assertEqual(r1["action"], "va")
        self.assertEqual(r1["target"], "cinema")
        self.assertEqual(r1["polarity"], "pos")

        r2 = extract_italian_semantic_roles("TOOL: sottrai 294389 57", mode="MATE")
        self.assertEqual(r2["action"], "sottrai")
        self.assertEqual(r2["numbers"], ["294389", "57"])

        r3 = extract_italian_semantic_roles("weijejwijdoqkdpqkldneknfe", mode="INCERTO")
        self.assertEqual(r3["polarity"], "uncertain")

        # Hard negative flips boolean / perturbs trap numbers
        rng = random.Random(7)
        hn_bool = make_hard_negative_answer({"mode": "RAGIONAMENTO", "domain": "nli_it", "steps": ["Premessa", "Risposta: si"]}, rng)
        self.assertNotIn("risposta: si", hn_bool.lower())
        hn_trap = make_hard_negative_answer({"mode": "RAGIONAMENTO", "domain": "noop_trap", "steps": ["Avevo 8783 euro", "Risposta: 8783"]}, rng)
        self.assertNotIn("8783", hn_trap)

        # 2. Deterministic Math Oracle covers ALL extended v10 tasks
        self.assertTrue(verify_formal_answer("calcola ( 3 + 5 ) * 2 - 4", "12").ok)
        self.assertTrue(verify_formal_answer("risolvi2 x ^ 2 = 9", "-3 , 3").ok)
        self.assertTrue(verify_formal_answer("risolvi2 x ^ 2 - 5 * x + 6 = 0", "2 , 3").ok)
        self.assertTrue(verify_formal_answer("verifica 5 + 5 = 13", "falso , 10").ok)
        self.assertTrue(verify_formal_answer("verifica 5 + 5 = 13", "falso, fa 10").ok)
        self.assertTrue(verify_formal_answer("verifica 3 * 4 = 12", "vero").ok)
        self.assertTrue(verify_formal_answer("deriva 3 * x ^ 2 + 2 * x + 7", "6 * x + 2").ok)
        self.assertTrue(verify_formal_answer("ass -43", "43").ok)
        self.assertTrue(verify_formal_answer("fattoriale 5", "120").ok)
        self.assertTrue(verify_formal_answer("combina 6 2", "15").ok)
        self.assertTrue(verify_formal_answer("ipotenusa 3 4", "5").ok)
        self.assertTrue(verify_formal_answer("risolvi 2 * x = 1", "1 / 2").ok)
        self.assertFalse(verify_formal_answer("risolvi 2 * x = 1", "9 / 2").ok)

        # 3. Pre-Execution Tool Grounding catches single-number duplication (`8783 -> somma 8783 8783`)!
        ok_dup, reason_dup = check_tool_call_grounding(
            ["avevo 8783 euro nel portafoglio, poi sono cascato. Quanti ne ho ora?"],
            "somma 8783 8783",
        )
        self.assertFalse(ok_dup)
        self.assertIn("duplicate", reason_dup)
        # While genuine `5 + 5` (two occurrences of 5!) passes grounding cleanly!
        ok_real, _ = check_tool_call_grounding(["quanto fa 5 + 5?"], "somma 5 5")
        self.assertTrue(ok_real)
        # And genuine inverted-order 6-digit subtraction passes cleanly!
        ok_inv, _ = check_tool_call_grounding(["ho perso 57 euro dal mio patrimonio di 294389."], "sottrai 294389 57")
        self.assertTrue(ok_inv)

        # 4. Calibration Metrics (AUROC / ECE) & 5 Quality Gates!
        cal = compute_calibration_metrics([0.92, 0.88, 0.95, 0.12, 0.18, 0.08], [1, 1, 1, 0, 0, 0])
        self.assertEqual(cal["auroc"], 1.0)
        self.assertLess(cal["ece"], 0.15)

        gates_pass = evaluate_v10_quality_gates(dict(
            exact_text_overlaps=0, full_leaked_test_entities=[], z_shuffled_acc=0.08,
            verifier_auroc=0.93, verifier_ece=0.07, conf_ood_mean=0.14, conf_correct_mean=0.89,
            noop_trap_acc=0.92, math_verify_acc=0.94, narrativa_leak_in_chat=0.0,
            math_v10_acc=0.91, multistep_tool_acc=0.84,
            sleep_old_drop=0.004, sleep_new_gain=0.35,
        ))
        self.assertTrue(gates_pass["all_passed"])
        self.assertEqual(gates_pass["n_passed"], 5)

        # Uncalibrated OOD confidence (like v9.5 `conf_ood = 0.99`) MUST FAIL Gate 2!
        gates_fail = evaluate_v10_quality_gates(dict(
            exact_text_overlaps=0, full_leaked_test_entities=[], z_shuffled_acc=0.09,
            verifier_auroc=0.60, verifier_ece=0.45, conf_ood_mean=0.98, conf_correct_mean=0.95,
            noop_trap_acc=0.50, math_verify_acc=0.40, narrativa_leak_in_chat=0.30,
            math_v10_acc=0.60, multistep_tool_acc=0.30,
        ))
        self.assertFalse(gates_fail["all_passed"])
        self.assertFalse(gates_fail["gates"]["gate2_calibration_ood"]["passed"])


if __name__ == "__main__":
    unittest.main()
