"""Rigorous understanding, OOD length generalization, algebraic law, and internal probe exam.

Every exam runs free greedy generation from the raw question prompt alone (zero Python assistance).
"""
from __future__ import annotations

import math
import random
from typing import Any

import torch
import torch.nn.functional as F

from neurosleep.models import MathNet, generate, group_by_length
from neurosleep.tasks import (
    ALL_TASKS, TaskConfig, active_tasks, deduci_answer, deduci_prompt, logic_answer,
    make_deduci_instance, make_example, make_horn_deduci_instance, make_logic_expr,
    make_sensitive_logic_expr, number_split, pair_split, risolvi2_prompt, risolvi_answer,
    risolvi_prompt, sample_number, valuta_answer, valuta_prompt,
)
from neurosleep.vocab import (
    ADD_PLACE, AND, BASE8, CARD, CMP, COUNT, DEDUCE_CMD, DEDUCE_SYM_IDS, DIV, EMPTY, END, EQ,
    EVAL_CMD, FALSE, GCD_CMD, GT, IMPLIES, INTERSECT, LOGIC, LPAREN, LT, MEMBER, MINUS, MUL, NEXT,
    NO, NOT, OBJ, OR, PREV, ROLE_IDS, RPAREN, SAME, SEMI, SEP, SETDIFF, SHOW, SOLVE_CMD, SORT_CMD,
    SUB, SUBSET, SUM, TRUE, UNION, VAR_X, YES, decode_tokens, digits_of, encode_set, extract_final,
    parse_digits, parse_set, parse_signed_digits, signed_digits_of,
)


def _final_matches(pred_tokens: list[int], target_tokens: list[int]) -> bool:
    """True iff pred terminates with END and its final answer (after '|') matches target's final answer."""
    pf = extract_final(pred_tokens)
    tf = extract_final(target_tokens)
    return pf is not None and tf is not None and pf == tf


def _count_objects_in_show(pred_tokens: list[int]) -> int | None:
    """Count physical objects emitted in a `show` response (accepts touch-and-say or plain ●s)."""
    if not pred_tokens or pred_tokens[-1] != END:
        return None
    body = pred_tokens[:-1]
    if body == [0]:
        return 0
    if not all(t == OBJ or 0 <= t < 10 for t in body):
        return None
    return body.count(OBJ)


def _dynamic_budget(questions: list[list[int]], mode: str, extra: int = 16) -> int:
    max_q = max((len(q) for q in questions), default=8)
    if mode == "tape":
        return max(64, max_q * 15 + extra)
    if mode == "cot":
        return max(48, max_q * 6 + extra)
    if mode == "lsb":
        return max(32, max_q * 3 + extra)
    return max(24, max_q * 2 + extra)


def evaluate_task_suite(model: MathNet, cfg: TaskConfig, device: str | torch.device,
                        tasks: tuple[str, ...] | None = None, n_per_task: int = 64,
                        seed: int = 1001) -> dict[str, Any]:
    """Evaluate held-out test accuracy on all tasks within training size bounds.

    Batches all tasks into ONE length-grouped `generate()` call (~5x faster on GPU, 100% bit-exact!).
    """
    rng = random.Random(seed)
    task_list = tasks if tasks is not None else active_tasks(cfg)
    all_pairs: dict[str, list[tuple[list[int], list[int]]]] = {}
    flat_qs: list[list[int]] = []
    slices: list[tuple[str, int, int]] = []
    max_budget = 64
    for task in task_list:
        pairs = [make_example(task, rng, cfg, split="test") for _ in range(n_per_task)]
        all_pairs[task] = pairs
        qs = [q for q, _ in pairs]
        b = (
            140 if task in ("count", "count_on", "show", "show_on")
            else (
                160 if (cfg.cmp_mixed_scratchpad and task in ("cmp_objects", "cmp_mixed"))
                else (max(220, _dynamic_budget(qs, cfg.mode)) if task in (
                    "moltiplica", "dividi", "logica", "appartiene", "cardinalita", "unione", "intersezione",
                    "differenza", "sottoinsieme", "valuta", "risolvi", "deduci", "ordina", "mcd",
                    "decimale", "frazione", "potenza", "radice", "modulo",
                    "calcola", "disequazione", "sistema", "deduci_neg", "soddisfa", "tautologia",
                    "quantifica", "filtra", "sillogismo",
                    "espandi", "semplifica", "logica_smt", "minimo", "massimo", "mediana", "media",
                    "mcm", "primo", "fattorizza", "sequenza",
                ) else _dynamic_budget(qs, cfg.mode))
            )
        )
        b = max(b, max(len(a) for _, a in pairs) + 24)
        if b > max_budget:
            max_budget = b
        start = len(flat_qs)
        flat_qs.extend(qs)
        slices.append((task, start, len(flat_qs)))

    all_preds = generate(model, flat_qs, device, max_new=max_budget, chunk=128)
    results: dict[str, Any] = {}
    for task, start, end in slices:
        pairs = all_pairs[task]
        preds = all_preds[start:end]
        correct = 0
        errors = []
        for (q, a), p in zip(pairs, preds):
            if task in ("show", "show_on"):
                ok = (p == a)
            else:
                ok = _final_matches(p, a)
            if ok:
                correct += 1
            elif len(errors) < 3:
                errors.append(dict(
                    q=decode_tokens(q),
                    pred=decode_tokens(p),
                    expected=decode_tokens(a),
                ))
        results[task] = dict(acc=correct / len(pairs), correct=correct, total=len(pairs), errors=errors)
    return results


def evaluate_length_generalization(model: MathNet, cfg: TaskConfig, device: str | torch.device,
                                   n_cases: int = 32, seed: int = 2002) -> dict[str, Any]:
    """Evaluate strict OOD length generalization all the way to 20 digits & 60 objects."""
    rng = random.Random(seed)
    out: dict[str, Any] = {}

    # 1. Counting OOD (21..40 and 41..60) & Showing OOD (21..40)
    for label, vals in (
        (f"count_{cfg.max_count+1}_{2*cfg.max_count}", list(range(cfg.max_count + 1, 2 * cfg.max_count + 1))),
        (f"count_{2*cfg.max_count+1}_{3*cfg.max_count}", list(range(2 * cfg.max_count + 1, 3 * cfg.max_count + 1))),
    ):
        qs = [[COUNT] + [OBJ] * n + [EQ] for n in vals]
        preds = generate(model, qs, device, max_new=4 * max(vals) + 16)
        correct, errors = 0, []
        for n, p in zip(vals, preds):
            if extract_final(p) == digits_of(n):
                correct += 1
            elif len(errors) < 3:
                errors.append(dict(n=n, pred=decode_tokens(p, show_work=False)))
        out[label] = dict(acc=correct / len(vals), correct=correct, total=len(vals), errors=errors)

    show_vals = list(range(cfg.max_count + 1, 2 * cfg.max_count + 1))
    show_qs = [[SHOW] + digits_of(n) + [EQ] for n in show_vals]
    show_preds = generate(model, show_qs, device, max_new=4 * max(show_vals) + 12)
    s_ok, s_err = 0, []
    for n, p in zip(show_vals, show_preds):
        if _count_objects_in_show(p) == n:
            s_ok += 1
        elif len(s_err) < 3:
            s_err.append(dict(n=n, pred=decode_tokens(p, show_work=False)))
    out[f"show_{cfg.max_count+1}_{2*cfg.max_count}"] = dict(
        acc=s_ok / len(show_vals), correct=s_ok, total=len(show_vals), errors=s_err
    )

    # 2. Successor & Predecessor OOD up to 20 digits (half multi-9 carries / multi-0 borrows!)
    d = cfg.max_digits
    ext_widths = (d + 1, max(d + 3, 10), 16, 20)
    for width in ext_widths:
        # Successor
        nums = []
        for i in range(n_cases):
            n = sample_number(rng, width, width, split=None)
            if i % 2 == 0:
                span = rng.randint(1, width)
                s = str(n)
                n = int(s[:-span] + "9" * span)
            nums.append(n)
        qs = [[NEXT] + digits_of(n) + [EQ] for n in nums]
        preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
        ok, errs = 0, []
        for n, p in zip(nums, preds):
            if extract_final(p) == digits_of(n + 1):
                ok += 1
            elif len(errs) < 2:
                errs.append(dict(n=str(n), pred=decode_tokens(p, show_work=False), expected=str(n + 1)))
        out[f"next_{width}d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases, errors=errs)

        # Predecessor
        p_nums = []
        for i in range(n_cases):
            n = sample_number(rng, width, width, split=None)
            if i % 2 == 0:
                span = rng.randint(1, width - 1)
                s = str(n)
                n = int(s[:-span] + "0" * span)
            p_nums.append(max(1, n))
        p_qs = [[PREV] + digits_of(n) + [EQ] for n in p_nums]
        p_preds = generate(model, p_qs, device, max_new=_dynamic_budget(p_qs, cfg.mode, extra=24))
        pok, perrs = 0, []
        for n, p in zip(p_nums, p_preds):
            if extract_final(p) == digits_of(n - 1):
                pok += 1
            elif len(perrs) < 2:
                perrs.append(dict(n=str(n), pred=decode_tokens(p, show_work=False), expected=str(n - 1)))
        out[f"prev_{width}d"] = dict(acc=pok / n_cases, correct=pok, total=n_cases, errors=perrs)

    # 3. Place value OOD up to 20 digits (cifra, valore, aggiungi on 8d, 12d, 20d)
    pv_widths = (max(cfg.place_digits + 2, 8), 12, 20)
    for task_name, cmd_id in (("cifra", 31), ("valore", 32), ("aggiungi", ADD_PLACE)):
        for width in pv_widths:
            cases = []
            for i in range(n_cases):
                n = sample_number(rng, width, width, split=None)
                pos = i % len(ROLE_IDS)
                q = [cmd_id, ROLE_IDS[pos]] + digits_of(n) + [EQ]
                mult = 10 ** pos
                if task_name == "cifra":
                    exp = digits_of((n // mult) % 10)
                elif task_name == "valore":
                    exp = digits_of(((n // mult) % 10) * mult)
                else:
                    exp = digits_of(n + mult)
                cases.append((q, exp))
            qs = [q for q, _ in cases]
            budget = _dynamic_budget(qs, cfg.mode if task_name == "aggiungi" else "direct", extra=24)
            preds = generate(model, qs, device, max_new=budget)
            ok, errs = 0, []
            for (q, exp), p in zip(cases, preds):
                if extract_final(p) == exp:
                    ok += 1
                elif len(errs) < 2:
                    errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False), expected="".join(map(str, exp))))
            out[f"{task_name}_{width}d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases, errors=errs)

    # 4. Comparison OOD up to 20 digits (near-misses at random positions)
    for width in (8, 12, 20):
        c_cases = []
        for i in range(n_cases):
            a = sample_number(rng, width, width, split=None)
            if i % 3 == 0:
                b = a
            elif i % 3 == 1:
                digs = digits_of(a)
                pos = rng.randrange(width)
                digs[pos] = max(0, min(9, digs[pos] + rng.choice((-1, 1))))
                b = int("".join(map(str, digs)))
            else:
                b = sample_number(rng, width, width, split=None)
            exp = [LT if a < b else (SAME if a == b else GT)]
            c_cases.append(([CMP] + digits_of(a) + [SEP] + digits_of(b) + [EQ], exp))
        cmp_budget = (width + 12) if cfg.cmp_scratchpad else 6
        preds = generate(model, [q for q, _ in c_cases], device, max_new=cmp_budget)
        ok = sum(extract_final(p) == exp for (_, exp), p in zip(c_cases, preds))
        out[f"cmp_digits_{width}d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)

    # 4b. Step 4 Signed Comparison OOD (negative vs negative near-misses & mixed signs) up to 20 digits
    if cfg.include_step4 or cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        for width in (8, 12, 20):
            cs_cases = []
            for i in range(n_cases):
                a_mag = max(1, sample_number(rng, width, width, split=None))
                if i % 4 == 0:
                    a, b = -a_mag, max(1, sample_number(rng, width, width, split=None))
                    if rng.random() < 0.5:
                        a, b = b, a
                else:
                    if i % 4 == 1:
                        b_mag = a_mag
                    elif i % 4 == 2:
                        digs = digits_of(a_mag)
                        pos = rng.randrange(width)
                        digs[pos] = max(0, min(9, digs[pos] + rng.choice((-1, 1))))
                        b_mag = max(1, int("".join(map(str, digs))))
                    else:
                        b_mag = max(1, sample_number(rng, width, width, split=None))
                    a, b = -a_mag, -b_mag
                exp = [LT if a < b else (SAME if a == b else GT)]
                cs_cases.append(([CMP] + signed_digits_of(a) + [SEP] + signed_digits_of(b) + [EQ], exp))
            cs_budget = (width + 12) if cfg.cmp_scratchpad else 6
            preds = generate(model, [q for q, _ in cs_cases], device, max_new=cs_budget)
            ok = sum(extract_final(p) == exp for (_, exp), p in zip(cs_cases, preds))
            out[f"cmp_signed_{width}d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)

    # 5. Addition: held-out seen widths AND extreme OOD up to 20+20 digits (scored in BOTH orders!)
    seen_layouts = [(w, w) for w in range(2, d + 1)]
    ood_layouts = [(d + 1, d + 1), (8, 8), (12, 12), (16, 16), (20, 20), (20, 7)]
    # Remove duplicates while preserving order
    all_layouts = list(dict.fromkeys(seen_layouts + ood_layouts))
    for wa, wb in all_layouts:
        pairs = []
        split = "test" if max(wa, wb) <= d else None
        for _ in range(n_cases):
            for _try in range(128):
                a = sample_number(rng, wa, wa, split=split)
                b = sample_number(rng, wb, wb, split=split)
                if split is None or pair_split(a, b) == "test":
                    pairs.append((a, b))
                    break
        qs = [q for a, b in pairs for q in (
            [SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
            [SUM] + digits_of(b) + [SEP] + digits_of(a) + [EQ],
        )]
        budget = _dynamic_budget(qs, cfg.mode, extra=32)
        preds = generate(model, qs, device, max_new=budget)
        both_ok, single_ok, errors = 0, 0, []
        for (a, b), p_ab, p_ba in zip(pairs, preds[0::2], preds[1::2]):
            exp = digits_of(a + b)
            ok_ab = (extract_final(p_ab) == exp)
            ok_ba = (extract_final(p_ba) == exp)
            single_ok += int(ok_ab) + int(ok_ba)
            if ok_ab and ok_ba:
                both_ok += 1
            elif len(errors) < 2:
                errors.append(dict(
                    a=str(a), b=str(b),
                    ab=decode_tokens(p_ab),
                    ba=decode_tokens(p_ba),
                    expected=str(a + b),
                ))
        out[f"somma_{wa}+{wb}"] = dict(
            both_acc=both_ok / max(len(pairs), 1),
            single_acc=single_ok / max(2 * len(pairs), 1),
            both_correct=both_ok,
            total_pairs=len(pairs),
            errors=errors,
        )

    # 6. Step 4 Subtraction OOD up to 20-20 digits (BOTH orders -> tests non-negative AND negative results!)
    if cfg.include_step4 or cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        sub_layouts = list(dict.fromkeys([(d, d), (d + 1, d + 1), (8, 8), (12, 12), (16, 16), (20, 20), (20, 7)]))
        for wa, wb in sub_layouts:
            pairs = []
            split = "test" if max(wa, wb) <= d else None
            for _ in range(n_cases):
                for _try in range(128):
                    a = sample_number(rng, wa, wa, split=split)
                    b = sample_number(rng, wb, wb, split=split)
                    if split is None or pair_split(a, b) == "test":
                        pairs.append((a, b))
                        break
            qs = [q for a, b in pairs for q in (
                [SUB] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
                [SUB] + digits_of(b) + [SEP] + digits_of(a) + [EQ],
            )]
            budget = _dynamic_budget(qs, cfg.mode, extra=48)
            preds = generate(model, qs, device, max_new=budget)
            both_ok, single_ok, pos_ok, neg_ok, pos_n, neg_n, errors = 0, 0, 0, 0, 0, 0, []
            for (a, b), p_ab, p_ba in zip(pairs, preds[0::2], preds[1::2]):
                exp_ab = signed_digits_of(a - b)
                exp_ba = signed_digits_of(b - a)
                ok_ab = (extract_final(p_ab) == exp_ab)
                ok_ba = (extract_final(p_ba) == exp_ba)
                single_ok += int(ok_ab) + int(ok_ba)
                for diff_val, ok_flag in ((a - b, ok_ab), (b - a, ok_ba)):
                    if diff_val < 0:
                        neg_n += 1
                        neg_ok += int(ok_flag)
                    else:
                        pos_n += 1
                        pos_ok += int(ok_flag)
                if ok_ab and ok_ba:
                    both_ok += 1
                elif len(errors) < 2:
                    errors.append(dict(
                        a=str(a), b=str(b),
                        ab=decode_tokens(p_ab),
                        ba=decode_tokens(p_ba),
                        exp_ab=str(a - b),
                        exp_ba=str(b - a),
                    ))
            out[f"sottrai_{wa}-{wb}"] = dict(
                both_acc=both_ok / max(len(pairs), 1),
                single_acc=single_ok / max(2 * len(pairs), 1),
                pos_acc=pos_ok / max(pos_n, 1),
                neg_acc=neg_ok / max(neg_n, 1),
                both_correct=both_ok,
                total_pairs=len(pairs),
                errors=errors,
            )

    # 7. Step 5 Multiplication OOD: N-digit x 1-digit up to 20x1 AND multi-digit up to 8x2 & 4x4!
    if cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        mul_layouts = [
            (7, 1), (8, 1), (12, 1), (16, 1), (20, 1),
            (3, 2), (4, 2), (6, 2), (8, 2), (3, 3), (4, 3), (4, 4),
        ]
        for wa, wb in mul_layouts:
            pairs = []
            is_seen_box = (wb == 1 and wa <= d) or (wb <= 3 and wa <= 4)
            split = "test" if is_seen_box else None
            for _ in range(n_cases):
                for _try in range(256):
                    a = sample_number(rng, wa, wa, split=split)
                    b = sample_number(rng, wb, wb, split=split)
                    if split is None or pair_split(a, b) == "test":
                        pairs.append((a, b))
                        break
            qs = [[MUL] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in pairs]
            budget = (2 * wb + 1) * (wa + wb + 3) + 24
            preds = generate(model, qs, device, max_new=budget)
            ok, errors = 0, []
            for (a, b), p in zip(pairs, preds):
                exp = digits_of(a * b)
                if extract_final(p) == exp:
                    ok += 1
                elif len(errors) < 2:
                    errors.append(dict(a=str(a), b=str(b), pred=decode_tokens(p), expected=str(a * b)))
            out[f"moltiplica_{wa}x{wb}"] = dict(
                acc=ok / max(len(pairs), 1),
                correct=ok,
                total=len(pairs),
                errors=errors,
            )

    # 8. Step 6 Euclidean Division OOD: N-digit / 1-digit up to 20/1 AND multi-digit up to 8/2!
    if cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        div_layouts = [(7, 1), (8, 1), (12, 1), (16, 1), (20, 1), (4, 2), (6, 2), (8, 2)]
        for wa, wb in div_layouts:
            pairs = []
            is_seen_box = (wb == 1 and wa <= d) or (wb == 2 and wa <= 5)
            split = "test" if is_seen_box else None
            for _ in range(n_cases):
                for _try in range(256):
                    a = sample_number(rng, wa, wa, split=split)
                    b = sample_number(rng, wb, wb, split=split)
                    if b == 0:
                        b = rng.randint(1, 9)
                    if split is None or pair_split(a, b) == "test":
                        pairs.append((a, b))
                        break
            qs = [[DIV] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in pairs]
            budget = (14 * wa + 32) if wb >= 2 else (wa + 14)
            preds = generate(model, qs, device, max_new=budget)
            ok, errors = 0, []
            for (a, b), p in zip(pairs, preds):
                qv, rv = divmod(a, b)
                exp = digits_of(qv) + [SEP] + digits_of(rv)
                if extract_final(p) == exp:
                    ok += 1
                elif len(errors) < 2:
                    errors.append(dict(a=str(a), b=str(b), pred=decode_tokens(p), expected=f"{qv} , {rv}"))
            out[f"dividi_{wa}/{wb}"] = dict(
                acc=ok / max(len(pairs), 1),
                correct=ok,
                total=len(pairs),
                errors=errors,
            )

    # 9. Step 7 Boolean Logic OOD (unseen 5-9 ops + sensitivity-1 anti-shortcut + FULL EXACT TRACE!)
    if cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        for label, (lo_o, hi_o), sens in (
            ("logica_5_6", (5, 6), False),
            ("logica_7_9", (7, 9), False),
            ("logica_adv_sens1_6_10", (6, 10), True),
        ):
            exprs = [
                (make_sensitive_logic_expr(rng, rng.randint(lo_o, hi_o), target=(i % 2 == 0))
                 if sens else make_logic_expr(rng, rng.randint(lo_o, hi_o)))
                for i in range(n_cases)
            ]
            qs = [[LOGIC] + e + [EQ] for e in exprs]
            golds = [logic_answer(e, cfg.mode) for e in exprs]
            exps = [extract_final(g) for g in golds]
            preds = generate(model, qs, device, max_new=hi_o * 16 + 48)
            ok, full_ok, errs = 0, 0, []
            for e, g, exp, p in zip(exprs, golds, exps, preds):
                if extract_final(p) == exp:
                    ok += 1
                elif len(errs) < 2:
                    errs.append(dict(q=decode_tokens([LOGIC] + e + [EQ]), pred=decode_tokens(p, show_work=False),
                                     expected=decode_tokens((exp or []) + [END], show_work=False)))
                if p == g:
                    full_ok += 1
            out[label] = dict(
                acc=ok / n_cases, full_trace_acc=full_ok / n_cases,
                correct=ok, full_trace_correct=full_ok, total=n_cases, errors=errs,
            )

        # Unsorted 12..20 element sets for appartiene (strictly OOD: trained on 0..11 over 0..99!)
        m_cases = []
        for i in range(n_cases):
            elems = rng.sample(range(100), rng.randint(12, 20))
            if i % 2 == 0:
                x = rng.choice(elems)
            else:
                outside = [v for v in range(100) if v not in elems]
                x = rng.choice(outside)
            m_cases.append(([MEMBER] + digits_of(x) + [SEMI] + encode_set(elems) + [EQ], [YES if x in elems else NO]))
        m_preds = generate(model, [q for q, _ in m_cases], device, max_new=220)
        m_ok = sum(extract_final(p) == e for (_, e), p in zip(m_cases, m_preds))
        out["appartiene_12_20"] = dict(acc=m_ok / n_cases, correct=m_ok, total=n_cases)

        # Unsorted 21..32 element sets for cardinalita (strictly OOD: trained on 0..20 over 0..99!)
        c_cases = []
        for _ in range(n_cases):
            elems = rng.sample(range(100), rng.randint(21, 32))
            c_cases.append(([CARD] + encode_set(elems) + [EQ], digits_of(len(elems))))
        c_preds = generate(model, [q for q, _ in c_cases], device, max_new=280)
        c_ok = sum(extract_final(p) == e for (_, e), p in zip(c_cases, c_preds))
        out["cardinalita_21_32"] = dict(acc=c_ok / n_cases, correct=c_ok, total=n_cases)

        # Sorted 8..12 element OOD sets for unione, intersezione, differenza, sottoinsieme (trained only on 0..6!)
        for task_name, cmd_id in (("unione", UNION), ("intersezione", INTERSECT), ("differenza", SETDIFF), ("sottoinsieme", SUBSET)):
            s_cases = []
            for i in range(n_cases):
                if task_name == "sottoinsieme":
                    b_el = sorted(rng.sample(range(30), rng.randint(10, 14)))
                    if i % 2 == 0:
                        a_el = sorted(rng.sample(b_el, rng.randint(8, min(10, len(b_el)))))
                    else:
                        outside = [v for v in range(30) if v not in b_el]
                        a_el = sorted(rng.sample(b_el, rng.randint(7, min(9, len(b_el)))) + [rng.choice(outside)])
                    exp = [YES if set(a_el).issubset(b_el) else NO]
                else:
                    pool = rng.sample(range(30), 16)
                    a_el = sorted(rng.sample(pool, rng.randint(8, 12)))
                    b_el = sorted(rng.sample(pool, rng.randint(8, 12)))
                    sa, sb = set(a_el), set(b_el)
                    res_el = sorted(sa | sb) if task_name == "unione" else (sorted(sa & sb) if task_name == "intersezione" else sorted(sa - sb))
                    exp = encode_set(res_el)
                s_cases.append(([cmd_id] + encode_set(a_el) + [SEMI] + encode_set(b_el) + [EQ], exp))
            s_budget = 96 if task_name == "unione" else 240
            s_preds = generate(model, [q for q, _ in s_cases], device, max_new=s_budget)
            s_ok, s_errs = 0, []
            for (q, exp), p in zip(s_cases, s_preds):
                if extract_final(p) == exp:
                    s_ok += 1
                elif len(s_errs) < 2:
                    s_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                       expected=decode_tokens(exp + [END], show_work=False)))
            out[f"{task_name}_8_12"] = dict(acc=s_ok / n_cases, correct=s_ok, total=n_cases, errors=s_errs)

    # 10. Step 8 Symbolic Algebra OOD (6-8d operands, trained <=4d) & Multi-Hop Deduction OOD (5-10 hops, trained <=4!)
    if cfg.include_step8 or cfg.include_step9:
        v_cases = []
        for _ in range(n_cases):
            form = rng.choice(("x+b", "x-b", "ax", "ax+b", "ax-b"))
            a = 1 if form in ("x+b", "x-b") else rng.randint(2, 9)
            op = "+" if "+" in form else ("-" if "-" in form else None)
            v = sample_number(rng, 6, 8, split=None)
            b = 0 if op is None else sample_number(rng, 6, 8, split=None)
            res = a * v + b if op == "+" else (a * v - b if op == "-" else a * v)
            v_cases.append((valuta_prompt(a, op, b, v), signed_digits_of(res)))
        v_preds = generate(model, [q for q, _ in v_cases], device, max_new=140)
        v_ok, v_errs = 0, []
        for (q, exp), p in zip(v_cases, v_preds):
            if extract_final(p) == exp:
                v_ok += 1
            elif len(v_errs) < 2:
                v_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                   expected=decode_tokens(exp + [END], show_work=False)))
        out["valuta_6_8d"] = dict(acc=v_ok / n_cases, correct=v_ok, total=n_cases, errors=v_errs)

        r_cases = []
        for _ in range(n_cases):
            form = rng.choice(("x+b", "x-b", "ax", "ax+b", "ax-b"))
            a = 1 if form in ("x+b", "x-b") else rng.randint(2, 9)
            op = "+" if "+" in form else ("-" if "-" in form else None)
            x_val = sample_number(rng, 6, 8, split=None)
            b = 0 if op is None else sample_number(rng, 6, 8, split=None)
            if op == "-" and a * x_val < b:
                b = rng.randint(0, a * x_val)
            c = a * x_val + b if op == "+" else (a * x_val - b if op == "-" else a * x_val)
            r_cases.append((risolvi_prompt(a, op, b, c), signed_digits_of(x_val)))
        r_preds = generate(model, [q for q, _ in r_cases], device, max_new=140)
        r_ok, r_errs = 0, []
        for (q, exp), p in zip(r_cases, r_preds):
            if extract_final(p) == exp:
                r_ok += 1
            elif len(r_errs) < 2:
                r_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                   expected=decode_tokens(exp + [END], show_work=False)))
        out["risolvi_6_8d"] = dict(acc=r_ok / n_cases, correct=r_ok, total=n_cases, errors=r_errs)

        # 2-sided linear equations OOD: `a*x +/- b ~ c_x*x +/- d` (unseen 4-6d solutions!)
        r2_cases = []
        for _ in range(n_cases):
            c_x = rng.randint(1, 5)
            da = rng.randint(1, 9 - c_x)
            a = c_x + da
            x_val = sample_number(rng, 4, 6, split=None)
            rhs = da * x_val
            b = sample_number(rng, 2, 4, split=None)
            r2_cases.append((risolvi2_prompt(a, "+", b, c_x, "+", b + rhs), digits_of(x_val)))
        r2_preds = generate(model, [q for q, _ in r2_cases], device, max_new=150)
        r2_ok = sum(extract_final(p) == exp for (_, exp), p in zip(r2_cases, r2_preds))
        out["risolvi_2sided_ood"] = dict(acc=r2_ok / n_cases, correct=r2_ok, total=n_cases)

        for label, (lo_h, hi_h), is_horn in (
            ("deduci_6_8", (6, 8), False),
            ("deduci_9_10", (9, 10), False),
            ("deduci_horn_ood", (5, 7), True),
        ):
            d_cases = []
            for i in range(n_cases):
                nh = rng.randint(lo_h, hi_h)
                if is_horn:
                    rules, facts, target = make_horn_deduci_instance(rng, nh, n_distractors=2, reachable=(i % 2 == 0))
                else:
                    rules, facts, target = make_deduci_instance(rng, nh, n_distractors=2, reachable=(i % 2 == 0))
                gold = deduci_answer(rules, facts, target, mode=cfg.mode)
                d_cases.append((deduci_prompt(rules, facts, target), gold, extract_final(gold)))
            d_preds = generate(model, [q for q, _, _ in d_cases], device, max_new=hi_h * 8 + 40)
            d_ok, d_full, d_errs = 0, 0, []
            for (q, gold, exp), p in zip(d_cases, d_preds):
                if extract_final(p) == exp:
                    d_ok += 1
                elif len(d_errs) < 2:
                    d_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                       expected=decode_tokens((exp or []) + [END], show_work=False)))
                if p == gold:
                    d_full += 1
            out[label] = dict(
                acc=d_ok / n_cases, full_trace_acc=d_full / n_cases,
                correct=d_ok, full_trace_correct=d_full, total=n_cases, errors=d_errs,
            )

    # 11. Step 9 Sorting OOD (7-10 element unsorted lists, trained <=6) & Recursive GCD OOD (3-digit pairs, trained <=99!)
    if cfg.include_step9:
        so_cases = []
        for _ in range(n_cases):
            elems = rng.sample(range(100), rng.randint(7, 10))
            so_cases.append(([SORT_CMD] + encode_set(elems) + [EQ], encode_set(sorted(elems))))
        so_preds = generate(model, [q for q, _ in so_cases], device, max_new=240)
        so_ok, so_errs = 0, []
        for (q, exp), p in zip(so_cases, so_preds):
            if extract_final(p) == exp:
                so_ok += 1
            elif len(so_errs) < 2:
                so_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                    expected=decode_tokens(exp + [END], show_work=False)))
        out["ordina_7_10"] = dict(acc=so_ok / n_cases, correct=so_ok, total=n_cases, errors=so_errs)

        g_cases = []
        for _ in range(n_cases):
            if rng.random() < 0.50:
                g = rng.randint(3, 25)
                a = g * rng.randint(max(4, 100 // g + 1), 999 // g)
                b = g * rng.randint(max(4, 100 // g + 1), 999 // g)
            else:
                a = rng.randint(100, 999)
                b = rng.randint(100, 999)
            g_cases.append(([GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ], digits_of(math.gcd(a, b))))
        g_preds = generate(model, [q for q, _ in g_cases], device, max_new=200)
        g_ok, g_errs = 0, []
        for (q, exp), p in zip(g_cases, g_preds):
            if extract_final(p) == exp:
                g_ok += 1
            elif len(g_errs) < 2:
                g_errs.append(dict(q=decode_tokens(q), pred=decode_tokens(p, show_work=False),
                                   expected=decode_tokens(exp + [END], show_work=False)))
        out["mcd_3d_ood"] = dict(acc=g_ok / n_cases, correct=g_ok, total=n_cases, errors=g_errs)

    if cfg.include_step11 or cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import (
            decimale_prompt, decimal_tokens, frazione_op_prompt, frazione_simplify_prompt,
            fraction_tokens, modulo_prompt, radice_prompt,
        )
        # Step 11 OOD: 5-6 integer digit decimals + 2-3 decimal places
        d_cases = []
        for _ in range(n_cases):
            op = rng.choice(("+", "-"))
            sa, sb = rng.randint(2, 3), rng.randint(2, 3)
            s = max(sa, sb)
            a_int = rng.randint(10 ** (4 + sa), 10 ** (5 + sa) - 1)
            b_int = rng.randint(10 ** (4 + sb), 10 ** (5 + sb) - 1)
            aa, bb = a_int * (10 ** (s - sa)), b_int * (10 ** (s - sb))
            if op == "-" and aa < bb:
                a_int, sa, b_int, sb, aa, bb = b_int, sb, a_int, sa, bb, aa
            exp = decimal_tokens(aa + bb if op == "+" else aa - bb, s)
            d_cases.append((decimale_prompt(a_int, sa, op, b_int, sb), exp))
        d_preds = generate(model, [q for q, _ in d_cases], device, max_new=140)
        d_ok = sum(extract_final(p) == exp for (_, exp), p in zip(d_cases, d_preds))
        out["decimale_5_6d_ood"] = dict(acc=d_ok / n_cases, correct=d_ok, total=n_cases)

        # Step 11 OOD: larger fractions (g in 4..20, u,v in 10..25)
        f_cases = []
        for _ in range(n_cases):
            g = rng.randint(4, 20)
            u, v = rng.randint(10, 25), rng.randint(11, 25)
            f_cases.append((frazione_simplify_prompt(g * u, g * v), fraction_tokens(g * u, g * v)))
        f_preds = generate(model, [q for q, _ in f_cases], device, max_new=200)
        f_ok = sum(extract_final(p) == exp for (_, exp), p in zip(f_cases, f_preds))
        out["frazione_ood"] = dict(acc=f_ok / n_cases, correct=f_ok, total=n_cases)

        # Step 11 OOD: integer square root on 2500..9999 (trained <= 2025)
        sq_cases = [(radice_prompt(n), digits_of(math.isqrt(n))) for n in (rng.randint(2500, 9999) for _ in range(n_cases))]
        sq_preds = generate(model, [q for q, _ in sq_cases], device, max_new=180)
        sq_ok = sum(extract_final(p) == exp for (_, exp), p in zip(sq_cases, sq_preds))
        out["radice_2500_9999_ood"] = dict(acc=sq_ok / n_cases, correct=sq_ok, total=n_cases)

        # Step 11 OOD: modulo on 6-8 digit dividends
        mo_cases = []
        for _ in range(n_cases):
            a = sample_number(rng, 6, 8, split=None)
            b = rng.randint(2, 9)
            mo_cases.append((modulo_prompt(a, b), digits_of(a % b)))
        mo_preds = generate(model, [q for q, _ in mo_cases], device, max_new=96)
        mo_ok = sum(extract_final(p) == exp for (_, exp), p in zip(mo_cases, mo_preds))
        out["modulo_6_8d_ood"] = dict(acc=mo_ok / n_cases, correct=mo_ok, total=n_cases)

    if cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import (
            calcola_answer, calcola_prompt, disequazione_answer, disequazione_prompt,
            make_calc_tree, sistema_answer, sistema_prompt,
        )
        # Step 12 OOD: nested arithmetic trees with 5-7 ops (trained on 2-4 ops) + FULL TRACE accuracy
        ca_trees = [make_calc_tree(rng, rng.randint(5, 7), max_leaf=12) for _ in range(n_cases)]
        ca_qs = [calcola_prompt(tr) for tr in ca_trees]
        ca_golds = [calcola_answer(tr, mode=cfg.mode) for tr in ca_trees]
        ca_preds = generate(model, ca_qs, device, max_new=260)
        ca_ok = sum(extract_final(p) == extract_final(g) for g, p in zip(ca_golds, ca_preds))
        ca_tr = sum(p == g for g, p in zip(ca_golds, ca_preds))
        out["calcola_5_7_ops_ood"] = dict(
            acc=ca_ok / n_cases, full_trace_acc=ca_tr / n_cases, correct=ca_ok, total=n_cases,
        )

        # Step 12 OOD: 4-5 digit linear inequalities
        iq_cases = []
        for _ in range(n_cases):
            a = rng.randint(2, 9)
            op = rng.choice(("+", "-"))
            rel = rng.choice((">", "<"))
            k = rng.randint(1000, 9999)
            b = rng.randint(100, 3000)
            c = a * k + b if op == "+" else a * k - b
            iq_cases.append((disequazione_prompt(a, op, b, rel, c), extract_final(disequazione_answer(a, op, b, rel, c, cfg.mode))))
        iq_preds = generate(model, [q for q, _ in iq_cases], device, max_new=96)
        iq_ok = sum(extract_final(p) == exp for (_, exp), p in zip(iq_cases, iq_preds))
        out["disequazione_4_5d_ood"] = dict(acc=iq_ok / n_cases, correct=iq_ok, total=n_cases)

        # Step 12 OOD: 2x2 systems with larger solutions (61..250, trained <= 60)
        sy_cases = []
        for _ in range(n_cases):
            xv, yv = rng.randint(61, 250), rng.randint(61, 250)
            b = rng.randint(1, 4)
            a2 = rng.randint(1, 3)
            a1 = a2 + rng.randint(1, 4)
            c1, c2 = a1 * xv + b * yv, a2 * xv + b * yv
            sy_cases.append((sistema_prompt(a1, "+", b, c1, a2, "+", b, c2),
                             extract_final(sistema_answer(a1, "+", b, c1, a2, "+", b, c2, cfg.mode))))
        sy_preds = generate(model, [q for q, _ in sy_cases], device, max_new=140)
        sy_ok = sum(extract_final(p) == exp for (_, exp), p in zip(sy_cases, sy_preds))
        out["sistema_ood"] = dict(acc=sy_ok / n_cases, correct=sy_ok, total=n_cases)

    if cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import (
            deduci_neg_answer, deduci_neg_prompt, eval_cnf, find_counterexample,
            make_cnf_instance, make_deduci_neg_instance, make_tautologia_formula,
            parse_sat_assignment, soddisfa_answer, soddisfa_prompt, tautologia_prompt,
        )
        from neurosleep.vocab import UNSAT
        # Step 13 OOD: 6-8 hop Modus Tollens & Contradiction + FULL EXACT TRACE
        mt_cases = []
        for i in range(n_cases):
            kind = ("mt_pos", "mt_neg", "contra", "consistent")[i % 4]
            rules, facts, tgt = make_deduci_neg_instance(rng, rng.randint(6, 8), kind=kind)
            mt_cases.append((deduci_neg_prompt(rules, facts, tgt), deduci_neg_answer(rules, facts, tgt, cfg.mode)))
        mt_preds = generate(model, [q for q, _ in mt_cases], device, max_new=140)
        mt_ok = sum(extract_final(p) == extract_final(g) for (_, g), p in zip(mt_cases, mt_preds))
        mt_tr = sum(p == g for (_, g), p in zip(mt_cases, mt_preds))
        out["deduci_mt_6_8_ood"] = dict(
            acc=mt_ok / n_cases, full_trace_acc=mt_tr / n_cases, correct=mt_ok, total=n_cases,
        )

        # Step 13 OOD: 4-variable 5-7 clause Mini-SAT (semantic model verification: ANY valid assignment passes!)
        sat_cases = []
        for i in range(n_cases):
            want_sat = (i % 2 == 0)
            cls = make_cnf_instance(rng, 4, rng.randint(5, 7), want_sat=want_sat)
            sat_cases.append((cls, want_sat, soddisfa_prompt(cls)))
        sat_preds = generate(model, [q for _, _, q in sat_cases], device, max_new=180)
        sat_ok = 0
        for (cls, is_sat, _), p in zip(sat_cases, sat_preds):
            fin = extract_final(p)
            if not is_sat:
                if fin == [UNSAT]:
                    sat_ok += 1
            else:
                asg = parse_sat_assignment(fin or [])
                needed = {v for cl in cls for v, _ in cl}
                if asg is not None and needed.issubset(asg.keys()) and eval_cnf(cls, asg):
                    sat_ok += 1
        out["soddisfa_4v_ood"] = dict(acc=sat_ok / n_cases, correct=sat_ok, total=n_cases)

        # Step 13 OOD: 3-variable Tautology
        ta_cases = []
        for i in range(n_cases):
            f = make_tautologia_formula(rng, n_vars=3, want_taut=(i % 2 == 0))
            ta_cases.append((f, find_counterexample(f) is None, tautologia_prompt(f)))
        ta_preds = generate(model, [q for _, _, q in ta_cases], device, max_new=170)
        ta_ok = sum(extract_final(p) == ([YES] if is_t else [NO]) for (_, is_t, _), p in zip(ta_cases, ta_preds))
        out["tautologia_3v_ood"] = dict(acc=ta_ok / n_cases, correct=ta_ok, total=n_cases)

    if cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_fol import (
            filtra_answer, filtra_prompt, make_balanced_set, make_random_pred,
            make_sillogismo_instance, quantifica_answer, quantifica_prompt,
            sillogismo_answer, sillogismo_prompt,
        )
        # Step 14 OOD: Quantifiers over unseen 8..14 element sets (trained 2..6!)
        q14_cases = []
        for i in range(n_cases):
            quant = "ogni" if i % 2 == 0 else "esiste"
            pred = make_random_pred(rng, allow_compound=True)
            sz = rng.randint(8, 14)
            wt = (i % 4 < 2)
            el = make_balanced_set(rng, pred, sz, want_all_true=wt) if quant == "ogni" else make_balanced_set(rng, pred, sz, want_any_true=wt)
            q14_cases.append((quantifica_prompt(quant, el, pred), extract_final(quantifica_answer(quant, el, pred, cfg.mode))))
        q14_preds = generate(model, [q for q, _ in q14_cases], device, max_new=180)
        q14_ok = sum(extract_final(p) == exp for (_, exp), p in zip(q14_cases, q14_preds))
        out["quantifica_8_14_ood"] = dict(acc=q14_ok / n_cases, correct=q14_ok, total=n_cases)

        # Step 14 OOD: Set Comprehension over unseen 8..14 element sets (trained 2..6!)
        f14_cases = []
        for _ in range(n_cases):
            pred = make_random_pred(rng, allow_compound=True)
            el = sorted(rng.sample(range(1, 100), rng.randint(8, 14)))
            f14_cases.append((filtra_prompt(el, pred), extract_final(filtra_answer(el, pred, cfg.mode))))
        f14_preds = generate(model, [q for q, _ in f14_cases], device, max_new=200)
        f14_ok = sum(extract_final(p) == exp for (_, exp), p in zip(f14_cases, f14_preds))
        out["filtra_8_14_ood"] = dict(acc=f14_ok / n_cases, correct=f14_ok, total=n_cases)

        # Step 14 OOD: Categorical Syllogisms 6..8 hops (trained 2..5!) + FULL EXACT TRACE
        s14_cases = []
        kinds = ("barbara", "celarent", "darii", "ferio", "ex_mt", "trap_converse", "trap_undist_mid", "trap_ex_converse")
        for i in range(n_cases):
            pr, qr = make_sillogismo_instance(rng, rng.randint(6, 8), kind=kinds[i % len(kinds)])
            s14_cases.append((sillogismo_prompt(pr, qr), sillogismo_answer(pr, qr, cfg.mode)))
        s14_preds = generate(model, [q for q, _ in s14_cases], device, max_new=160)
        s14_ok = sum(extract_final(p) == extract_final(g) for (_, g), p in zip(s14_cases, s14_preds))
        s14_tr = sum(p == g for (_, g), p in zip(s14_cases, s14_preds))
        out["sillogismo_6_8_ood"] = dict(
            acc=s14_ok / n_cases, full_trace_acc=s14_tr / n_cases, correct=s14_ok, total=n_cases,
        )

    if cfg.include_step15:
        from neurosleep.tasks import risolvi_parens_answer, risolvi_parens_prompt
        from neurosleep.tasks_compositional import (
            espandi_answer, espandi_prompt, eval_smt_tree, fattorizza_answer, fattorizza_prompt,
            is_prime_int, logica_smt_prompt, make_smt_tree, massimo_answer, massimo_prompt,
            mcm_answer, mcm_prompt, media_answer, media_prompt, mediana_answer, mediana_prompt,
            minimo_answer, minimo_prompt, primo_answer, primo_prompt, semplifica_answer,
            semplifica_prompt,
        )
        # 15a OOD: Symbolic espandi (k in 10..15 / b in 31..99) & semplifica (5..6 terms, trained <=4!)
        es_cases = []
        for i in range(n_cases):
            if i % 2 == 0:
                k = rng.randint(10, 15) if i % 4 == 0 else rng.randint(2, 9)
                a = rng.randint(2, 9)
                op = rng.choice(("+", "-"))
                b = rng.randint(31, 99) if k <= 9 else rng.randint(10, 45)
                grps = [(k, a, op, b, i % 4 == 2, "ax")]
                es_cases.append((espandi_prompt(grps), extract_final(espandi_answer(grps, cfg.mode))))
            else:
                n_t = rng.choice((5, 6))
                xs = [rng.randint(1, 9) for _ in range(3)]
                cs = [rng.randint(1, 25) * (1 if rng.random() < 0.6 else -1) for _ in range(n_t - 3)]
                terms = [(v, True) for v in xs] + [(v, False) for v in cs]
                rng.shuffle(terms)
                pi = next(j for j, (v, _) in enumerate(terms) if v > 0)
                terms[0], terms[pi] = terms[pi], terms[0]
                es_cases.append((semplifica_prompt(terms), extract_final(semplifica_answer(terms, cfg.mode))))
        es_preds = generate(model, [q for q, _ in es_cases], device, max_new=180)
        es_ok = sum(extract_final(p) == exp for (_, exp), p in zip(es_cases, es_preds))
        out["espandi_semplifica_ood"] = dict(acc=es_ok / n_cases, correct=es_ok, total=n_cases)

        # 15b OOD: Parenthesized linear equations (larger k in 4..9, swapped sides, larger constants!)
        rp_cases = []
        for i in range(n_cases):
            k = rng.randint(4, 9)
            a_in = rng.randint(1, 4)
            op_in = rng.choice(("+", "-"))
            b_in = rng.randint(16, 40)
            op_out = rng.choice(("+", "-"))
            d_out = rng.randint(10, 40)
            xv = rng.randint(10, 60)
            b_tot = (k * b_in if op_in == "+" else -k * b_in) + (d_out if op_out == "+" else -d_out)
            c_v = k * a_in * xv + b_tot
            if c_v < 0:
                xv += 25
                c_v = k * a_in * xv + b_tot
            sw = (i % 2 == 1)
            rp_cases.append((
                risolvi_parens_prompt(k, a_in, op_in, b_in, op_out, d_out, c_v, swap=sw),
                extract_final(risolvi_parens_answer(k, a_in, op_in, b_in, op_out, d_out, c_v, cfg.mode, swap=sw)),
            ))
        rp_preds = generate(model, [q for q, _ in rp_cases], device, max_new=180)
        rp_ok = sum(extract_final(p) == exp for (_, exp), p in zip(rp_cases, rp_preds))
        out["risolvi_parens_ood"] = dict(acc=rp_ok / n_cases, correct=rp_ok, total=n_cases)

        # 15c OOD ANTI-PARROT: 4-atom Sensitivity-1 SMT Logic + Single-Atom Flip Test!
        # Both the original tree AND the 1-atom-flipped twin MUST match their opposite verdicts!
        def _flip_first_atom(node):
            if len(node) == 5:
                a, op, b, rel, rhs = node
                val = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
                if rel == "~":
                    new_rhs = (val + 1) if val == rhs else val
                elif rel == ">":
                    new_rhs = (val + 2) if val > rhs else max(0, val - 2)
                else:
                    new_rhs = max(0, val - 2) if val < rhs else (val + 2)
                return (a, op, b, rel, new_rhs), True
            if node[0] == "not":
                ch, done = _flip_first_atom(node[1])
                return ("not", ch), done
            nl, done = _flip_first_atom(node[1])
            if done:
                return (node[0], nl, node[2]), True
            nr, done = _flip_first_atom(node[2])
            return (node[0], node[1], nr), done

        smt_qs, smt_exps = [], []
        for _ in range(n_cases):
            tr = make_smt_tree(rng, 4, sensitive=True, max_val=25)
            tr_flip, _ = _flip_first_atom(tr)
            v1, v2 = eval_smt_tree(tr), eval_smt_tree(tr_flip)
            smt_qs.extend((logica_smt_prompt(tr), logica_smt_prompt(tr_flip)))
            smt_exps.append(([TRUE if v1 else FALSE], [TRUE if v2 else FALSE]))
        smt_preds = generate(model, smt_qs, device, max_new=260)
        smt_ok = sum(
            extract_final(p1) == e1 and extract_final(p2) == e2
            for (e1, e2), p1, p2 in zip(smt_exps, smt_preds[0::2], smt_preds[1::2])
        )
        out["logica_smt_flip_ood"] = dict(acc=smt_ok / n_cases, correct=smt_ok, total=n_cases)

        # 15d OOD: Set aggregations (`minimo`, `massimo`, `mediana`, `media`) on unseen 7..9 elements (trained <=6!)
        st_cases = []
        for i in range(n_cases):
            sz = rng.randint(7, 9)
            el = rng.sample(range(0, 100), sz)
            rng.shuffle(el)
            kind = i % 4
            if kind == 0:
                st_cases.append((minimo_prompt(el), extract_final(minimo_answer(el, cfg.mode))))
            elif kind == 1:
                st_cases.append((massimo_prompt(el), extract_final(massimo_answer(el, cfg.mode))))
            elif kind == 2:
                st_cases.append((mediana_prompt(el), extract_final(mediana_answer(el, cfg.mode))))
            else:
                st_cases.append((media_prompt(el), extract_final(media_answer(el, cfg.mode))))
        st_preds = generate(model, [q for q, _ in st_cases], device, max_new=260)
        st_ok = sum(extract_final(p) == exp for (_, exp), p in zip(st_cases, st_preds))
        out["stat_7_9_ood"] = dict(acc=st_ok / n_cases, correct=st_ok, total=n_cases)

        # 15e OOD ANTI-PARROT: `primo` & `fattorizza` strictly in 150..350 (trained <=149!),
        # including HARD ODD SEMIPRIMES (169, 187, 209, 221, 247, 253, 289, 299, 319, 323, 341)!
        ood_primes = [n for n in range(151, 350) if is_prime_int(n)]
        ood_hard_odd = [169, 187, 209, 221, 247, 253, 289, 299, 319, 323, 341, 161, 203, 217, 259, 287]
        pf_cases = []
        for i in range(n_cases):
            if i % 2 == 0:
                n = rng.choice(ood_primes) if i % 4 == 0 else rng.choice(ood_hard_odd)
                pf_cases.append((primo_prompt(n), extract_final(primo_answer(n, cfg.mode))))
            else:
                n = rng.choice(ood_hard_odd) if i % 4 == 1 else rng.randint(150, 350)
                pf_cases.append((fattorizza_prompt(n), extract_final(fattorizza_answer(n, cfg.mode))))
        pf_preds = generate(model, [q for q, _ in pf_cases], device, max_new=180)
        pf_ok = sum(extract_final(p) == exp for (_, exp), p in zip(pf_cases, pf_preds))
        out["primo_fattorizza_ood"] = dict(acc=pf_ok / n_cases, correct=pf_ok, total=n_cases)

        # 15f OOD: `mcm` strictly in 41..99 (trained <=40!)
        lc_cases = []
        for _ in range(n_cases):
            a, b = rng.randint(41, 99), rng.randint(41, 99)
            lc_cases.append((mcm_prompt(a, b), extract_final(mcm_answer(a, b, cfg.mode))))
        lc_preds = generate(model, [q for q, _ in lc_cases], device, max_new=200)
        lc_ok = sum(extract_final(p) == exp for (_, exp), p in zip(lc_cases, lc_preds))
        out["mcm_41_99_ood"] = dict(acc=lc_ok / n_cases, correct=lc_ok, total=n_cases)

        # 15g OOD INDUCTIVE: `sequenza` strictly 5..6 terms (trained strictly 4!) + larger starts/negative steps/r=4
        from neurosleep.tasks import risolvi_quad_answer, risolvi_quad_prompt
        from neurosleep.tasks_compositional import (
            espandi_binom_answer, espandi_binom_prompt, make_sequence_instance,
            sequenza_answer, sequenza_prompt,
        )
        sq_cases = []
        fams = ("arith", "quad", "geom", "fib")
        for i in range(n_cases):
            fam = fams[i % 4]
            seq_len = 5 if (fam == "geom" or i % 2 == 0) else 6
            seq = make_sequence_instance(rng, fam, length=seq_len, ood=True)
            sq_cases.append((sequenza_prompt(seq), extract_final(sequenza_answer(seq, cfg.mode))))
        sq_preds = generate(model, [q for q, _ in sq_cases], device, max_new=260)
        sq_ok = sum(extract_final(p) == exp for (_, exp), p in zip(sq_cases, sq_preds))
        out["sequenza_ood"] = dict(acc=sq_ok / n_cases, correct=sq_ok, total=n_cases)

        # 15h OOD 2ND-DEGREE ALGEBRA: binomial products (b, d in 13..25, trained <=12!) + quadratics (|r| in 13..22 + Delta<0!)
        qd_cases = []
        for i in range(n_cases):
            if i % 2 == 0:
                a_b = rng.choice((1, 2, 3))
                c_b = rng.choice((1, 2, 3))
                b_b = rng.randint(13, 25)
                d_b = rng.randint(13, 25)
                op1, op2 = rng.choice(("+", "-")), rng.choice(("+", "-"))
                qd_cases.append((
                    espandi_binom_prompt(a_b, op1, b_b, c_b, op2, d_b),
                    extract_final(espandi_binom_answer(a_b, op1, b_b, c_b, op2, d_b, cfg.mode)),
                ))
            else:
                sub_k = (i // 2) % 3
                if sub_k == 0:
                    # Distinct unseen roots |r| in 13..22
                    r1 = rng.choice((-1, 1)) * rng.randint(13, 22)
                    r2 = rng.choice((-1, 1)) * rng.randint(13, 22)
                    while r2 == r1:
                        r2 = rng.choice((-1, 1)) * rng.randint(13, 22)
                    A_q, B_q, C_q = 1, -(r1 + r2), r1 * r2
                elif sub_k == 1:
                    # Double unseen root |r| in 13..20
                    r1 = rng.choice((-1, 1)) * rng.randint(13, 20)
                    A_q, B_q, C_q = 1, -2 * r1, r1 * r1
                else:
                    # Unsatisfiable Delta < 0 -> `insodd`
                    A_q = rng.choice((1, 2))
                    B_q = rng.randint(-12, 12)
                    C_q = (B_q * B_q) // (4 * A_q) + rng.randint(2, 18)
                qd_cases.append((
                    risolvi_quad_prompt(A_q, B_q, C_q),
                    extract_final(risolvi_quad_answer(A_q, B_q, C_q, mode=cfg.mode)),
                ))
        qd_preds = generate(model, [q for q, _ in qd_cases], device, max_new=240)
        qd_ok = sum(extract_final(p) == exp for (_, exp), p in zip(qd_cases, qd_preds))
        out["quadratica_ood"] = dict(acc=qd_ok / n_cases, correct=qd_ok, total=n_cases)

        # 15i OOD ANTI-PARROT (v1-v6 Logic): 1-Literal Flip Twin Test on `soddisfa` (SAT<->UNSAT) & `tautologia` (si<->no)!
        from neurosleep.tasks_advanced import eval_cnf, parse_sat_assignment, soddisfa_prompt, tautologia_prompt
        from neurosleep.vocab import SAT_VAR_IDS, UNSAT
        fl_sat_pairs, fl_taut_pairs = [], []
        half_n = max(1, n_cases // 2)
        for _ in range(half_n):
            v0, v1, v2 = rng.sample(list(SAT_VAR_IDS), 3)
            s0, s1 = rng.choice((True, False)), rng.choice((True, False))
            # (v0=s0) & (v1=s1) & (v0!=s0 | v1!=s1) is strictly UNSAT; flipping v1!=s1 -> v1=s1 makes it strictly SAT!
            c_unsat = [[(v0, s0)], [(v1, s1)], [(v0, not s0), (v1, not s1)], [(v0, not s0), (v2, True)]]
            c_sat = [[(v0, s0)], [(v1, s1)], [(v0, not s0), (v1, s1)], [(v0, not s0), (v2, True)]]
            rng.shuffle(c_unsat)
            rng.shuffle(c_sat)
            fl_sat_pairs.append((c_sat, c_unsat))
        for i in range(n_cases - half_n):
            v0, v1 = rng.sample(list(SAT_VAR_IDS), 2)
            pat = i % 3
            if pat == 0:
                f_yes = [LPAREN, LPAREN, v0, IMPLIES, v1, RPAREN, AND, v0, RPAREN, IMPLIES, v1]
                f_no = [LPAREN, LPAREN, v0, IMPLIES, v1, RPAREN, AND, v0, RPAREN, IMPLIES, LPAREN, NOT, v1, RPAREN]
            elif pat == 1:
                f_yes = [LPAREN, LPAREN, v0, OR, v1, RPAREN, AND, LPAREN, NOT, v0, RPAREN, RPAREN, IMPLIES, v1]
                f_no = [LPAREN, LPAREN, v0, OR, v1, RPAREN, AND, LPAREN, NOT, v0, RPAREN, RPAREN, IMPLIES, v0]
            else:
                f_yes = [v0, IMPLIES, LPAREN, v1, IMPLIES, v0, RPAREN]
                f_no = [v0, IMPLIES, LPAREN, v1, IMPLIES, LPAREN, NOT, v0, RPAREN, RPAREN]
            fl_taut_pairs.append((f_yes, f_no))
        q_fl_sat = [q for cs, cu in fl_sat_pairs for q in (soddisfa_prompt(cs), soddisfa_prompt(cu))]
        p_fl_sat = generate(model, q_fl_sat, device, max_new=180) if q_fl_sat else []
        q_fl_tau = [q for fy, fn in fl_taut_pairs for q in (tautologia_prompt(fy), tautologia_prompt(fn))]
        p_fl_tau = generate(model, q_fl_tau, device, max_new=180) if q_fl_tau else []
        fl_ok = 0
        for (cs, _), ps, pu in zip(fl_sat_pairs, p_fl_sat[0::2], p_fl_sat[1::2]):
            asg = parse_sat_assignment(extract_final(ps) or [])
            needed = {v for cl in cs for v, _ in cl}
            if asg is not None and needed.issubset(asg.keys()) and eval_cnf(cs, asg) and extract_final(pu) == [UNSAT]:
                fl_ok += 1
        for py, pn in zip(p_fl_tau[0::2], p_fl_tau[1::2]):
            if extract_final(py) == [YES] and extract_final(pn) == [NO]:
                fl_ok += 1
        out["sat_taut_flip_ood"] = dict(acc=fl_ok / n_cases, correct=fl_ok, total=n_cases)

        # 15j OOD ANTI-PARROT (v1-v6 Deduction/Syllogism): heavy dead-end distractors + shuffled premises!
        from neurosleep.tasks_fol import make_sillogismo_instance, sillogismo_answer, sillogismo_prompt
        ds_cases = []
        for i in range(n_cases):
            if i % 2 == 0:
                reach = (i % 4 == 0)
                rules, facts, target = make_deduci_instance(rng, n_hops=rng.randint(5, 6), n_distractors=4, reachable=reach)
                ds_cases.append((deduci_prompt(rules, facts, target), extract_final(deduci_answer(rules, facts, target, cfg.mode))))
            else:
                kind_s = ("barbara", "celarent", "darii", "trap_converse", "trap_undist_mid")[(i // 2) % 5]
                pr, qr = make_sillogismo_instance(rng, rng.randint(4, 5), kind=kind_s)
                used_syms = {x for st in pr + [qr] for x in st[1:]}
                unused = [s for s in DEDUCE_SYM_IDS if s not in used_syms]
                if len(unused) >= 3:
                    pr = list(pr) + [("all_pos", unused[0], unused[1]), ("all_pos", unused[1], unused[2])]
                    rng.shuffle(pr)
                ds_cases.append((sillogismo_prompt(pr, qr), extract_final(sillogismo_answer(pr, qr, cfg.mode))))
        ds_preds = generate(model, [q for q, _ in ds_cases], device, max_new=180)
        ds_ok = sum(extract_final(p) == exp for (_, exp), p in zip(ds_cases, ds_preds))
        out["deduci_sillogismo_distractor_ood"] = dict(acc=ds_ok / n_cases, correct=ds_ok, total=n_cases)

    return out


def evaluate_algebraic_laws(model: MathNet, cfg: TaskConfig, device: str | torch.device,
                            n_cases: int = 48, seed: int = 3003) -> dict[str, Any]:
    """Test mathematical laws and cross-modal coherence NEVER explicitly taught as identities."""
    rng = random.Random(seed)
    out: dict[str, Any] = {}

    # 1. Identity: a + 0 == a and 0 + a == a on unseen 4-6 digit numbers
    nums_id = [sample_number(rng, 4, 6, split=None) for _ in range(n_cases)]
    qs = [q for n in nums_id for q in (
        [SUM] + digits_of(n) + [SEP, 0, EQ],
        [SUM, 0, SEP] + digits_of(n) + [EQ],
    )]
    preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
    ok = sum(extract_final(p1) == digits_of(n) and extract_final(p2) == digits_of(n)
             for n, p1, p2 in zip(nums_id, preds[0::2], preds[1::2]))
    out["identity_zero_4_6d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)

    # 2. Operator equivalence: successivo(n) == aggiungi unita(n) == somma(n, 1) == n+1 (on 3-6 digits)
    nums_eq = [sample_number(rng, 3, 6, split=None) for _ in range(n_cases)]
    qs = [q for n in nums_eq for q in (
        [NEXT] + digits_of(n) + [EQ],
        [ADD_PLACE, ROLE_IDS[0]] + digits_of(n) + [EQ],
        [SUM] + digits_of(n) + [SEP, 1, EQ],
    )]
    preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
    ok = sum(
        extract_final(p1) == extract_final(p2) == extract_final(p3) == digits_of(n + 1)
        for n, p1, p2, p3 in zip(nums_eq, preds[0::3], preds[1::3], preds[2::3])
    )
    out["succ_eq_add1_eq_sum1_3_6d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)

    # 3. Compensation invariance: a + b == (a + 1) + (b - 1) == (a + 10) + (b - 10)
    comp_pairs = [(rng.randint(20, 450), rng.randint(20, 450)) for _ in range(n_cases)]
    qs = [q for a, b in comp_pairs for q in (
        [SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
        [SUM] + digits_of(a + 1) + [SEP] + digits_of(b - 1) + [EQ],
        [SUM] + digits_of(a + 10) + [SEP] + digits_of(b - 10) + [EQ],
    )]
    preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
    ok = sum(
        extract_final(p1) == extract_final(p2) == extract_final(p3) == digits_of(a + b)
        for (a, b), p1, p2, p3 in zip(comp_pairs, preds[0::3], preds[1::3], preds[2::3])
    )
    out["compensation_invariance"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)

    # 4. Associativity (chained model outputs): (a + b) + c == a + (b + c)
    triples = [(rng.randint(10, 300), rng.randint(10, 300), rng.randint(10, 300)) for _ in range(n_cases)]
    q_ab = [[SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b, _ in triples]
    q_bc = [[SUM] + digits_of(b) + [SEP] + digits_of(c) + [EQ] for _, b, c in triples]
    p_ab = generate(model, q_ab, device, max_new=_dynamic_budget(q_ab, cfg.mode, extra=24))
    p_bc = generate(model, q_bc, device, max_new=_dynamic_budget(q_bc, cfg.mode, extra=24))
    q_l, q_r, valid_idx = [], [], []
    for i, ((a, b, c), pab, pbc) in enumerate(zip(triples, p_ab, p_bc)):
        ab_toks, bc_toks = extract_final(pab), extract_final(pbc)
        if ab_toks and bc_toks and parse_digits(ab_toks) is not None and parse_digits(bc_toks) is not None:
            valid_idx.append(i)
            q_l.append([SUM] + ab_toks + [SEP] + digits_of(c) + [EQ])
            q_r.append([SUM] + digits_of(a) + [SEP] + bc_toks + [EQ])
    p_l = generate(model, q_l, device, max_new=_dynamic_budget(q_l, cfg.mode, extra=24)) if q_l else []
    p_r = generate(model, q_r, device, max_new=_dynamic_budget(q_r, cfg.mode, extra=24)) if q_r else []
    assoc_ok = 0
    for idx, pl, pr in zip(valid_idx, p_l, p_r):
        a, b, c = triples[idx]
        if extract_final(pl) == extract_final(pr) == digits_of(a + b + c):
            assoc_ok += 1
    out["associativity_chained"] = dict(acc=assoc_ok / n_cases, correct=assoc_ok, total=n_cases)

    # 5. Cross-modal coherence: compare objects vs digits vs mixed (seen 0..20 and OOD 21..35)
    for label, (lo, hi) in (("seen", (0, cfg.max_count)), ("ood", (cfg.max_count + 1, cfg.max_count + 15))):
        ab = [(rng.randint(lo, hi), rng.randint(lo, hi)) for _ in range(n_cases)]
        q_o = [[CMP] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ] for a, b in ab]
        q_d = [[CMP] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in ab]
        q_m = [[CMP] + [OBJ] * a + [SEP] + digits_of(b) + [EQ] for a, b in ab]
        po_budget = (8 * hi + 20) if cfg.cmp_mixed_scratchpad else 8
        pm_budget = (4 * hi + 16) if cfg.cmp_mixed_scratchpad else 8
        po = generate(model, q_o, device, max_new=po_budget)
        pd = generate(model, q_d, device, max_new=(12 if cfg.cmp_scratchpad else 8))
        pm = generate(model, q_m, device, max_new=pm_budget)
        agree = 0
        for (a, b), vo, vd, vm in zip(ab, po, pd, pm):
            exp = [LT if a < b else (SAME if a == b else GT)]
            if extract_final(vo) == extract_final(vd) == extract_final(vm) == exp:
                agree += 1
        out[f"cmp_cross_modal_{label}"] = dict(acc=agree / n_cases, correct=agree, total=n_cases)

    # 6. Round-trip coherence: show(n) -> count(emitted objects) == n (0..20)
    ns = list(range(0, cfg.max_count + 1))
    shown = generate(model, [[SHOW] + digits_of(n) + [EQ] for n in ns], device, max_new=4 * cfg.max_count + 8)
    counts_n = [_count_objects_in_show(s) for s in shown]
    recount_qs = [[COUNT] + [OBJ] * c + [EQ] for c in counts_n if c is not None]
    recounted = iter(generate(model, recount_qs, device, max_new=4 * cfg.max_count + 12))
    rt_ok = 0
    for n, c in zip(ns, counts_n):
        if c is not None:
            rc = next(recounted)
            if extract_final(rc) == digits_of(n):
                rt_ok += 1
    out["show_then_count_0_20"] = dict(acc=rt_ok / len(ns), correct=rt_ok, total=len(ns))

    # 7. Cross-modal addition coherence: somma(row_a, row_b) == somma(row_a, b) == somma(a, b)
    sm_pairs = [(rng.randint(0, 9), rng.randint(0, 9)) for _ in range(n_cases)]
    qs = [q for a, b in sm_pairs for q in (
        [SUM] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ],
        [SUM] + [OBJ] * a + [SEP] + digits_of(b) + [EQ],
        [SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
    )]
    preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=16))
    sm_ok = sum(
        extract_final(p1) == extract_final(p2) == extract_final(p3) == digits_of(a + b)
        for (a, b), p1, p2, p3 in zip(sm_pairs, preds[0::3], preds[1::3], preds[2::3])
    )
    out["sum_cross_modal"] = dict(acc=sm_ok / n_cases, correct=sm_ok, total=n_cases)

    # 8. Step 4 Algebraic Laws (inverse operations, negative antisymmetry, and self-cancellation OOD)
    if cfg.include_step4 or cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        # 8a. Inverse: (a + b) - b == a (chained model outputs on unseen 4-6d numbers)
        inv_pairs = [(sample_number(rng, 4, 6, split=None), sample_number(rng, 4, 6, split=None)) for _ in range(n_cases)]
        q_add = [[SUM] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in inv_pairs]
        p_add = generate(model, q_add, device, max_new=_dynamic_budget(q_add, cfg.mode, extra=24))
        q_sub, valid_idx = [], []
        for i, ((a, b), pa) in enumerate(zip(inv_pairs, p_add)):
            ab_toks = extract_final(pa)
            if ab_toks and parse_digits(ab_toks) is not None:
                valid_idx.append(i)
                q_sub.append([SUB] + ab_toks + [SEP] + digits_of(b) + [EQ])
        p_sub = generate(model, q_sub, device, max_new=_dynamic_budget(q_sub, cfg.mode, extra=36)) if q_sub else []
        inv1_ok = sum(extract_final(ps) == digits_of(inv_pairs[idx][0]) for idx, ps in zip(valid_idx, p_sub))
        out["sub_inverse_add"] = dict(acc=inv1_ok / n_cases, correct=inv1_ok, total=n_cases)

        # 8b. Inverse: (a - b) + b == a for a >= b (chained model outputs)
        inv2_pairs = []
        for _ in range(n_cases):
            x, y = sample_number(rng, 4, 6, split=None), sample_number(rng, 4, 6, split=None)
            inv2_pairs.append((max(x, y), min(x, y)))
        q_s = [[SUB] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in inv2_pairs]
        p_s = generate(model, q_s, device, max_new=_dynamic_budget(q_s, cfg.mode, extra=36))
        q_a, v2_idx = [], []
        for i, ((a, b), ps) in enumerate(zip(inv2_pairs, p_s)):
            d_toks = extract_final(ps)
            if d_toks and parse_digits(d_toks) is not None:
                v2_idx.append(i)
                q_a.append([SUM] + d_toks + [SEP] + digits_of(b) + [EQ])
        p_a = generate(model, q_a, device, max_new=_dynamic_budget(q_a, cfg.mode, extra=24)) if q_a else []
        inv2_ok = sum(extract_final(pa) == digits_of(inv2_pairs[idx][0]) for idx, pa in zip(v2_idx, p_a))
        out["add_inverse_sub"] = dict(acc=inv2_ok / n_cases, correct=inv2_ok, total=n_cases)

        # 8c. Antisymmetry of subtraction & negative numbers: sottrai(a, b) == -sottrai(b, a)
        anti_pairs = []
        for _ in range(n_cases):
            a = sample_number(rng, 4, 7, split=None)
            b = sample_number(rng, 4, 7, split=None)
            if a == b:
                a += 1
            anti_pairs.append((a, b))
        q_anti = [q for a, b in anti_pairs for q in (
            [SUB] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
            [SUB] + digits_of(b) + [SEP] + digits_of(a) + [EQ],
        )]
        p_anti = generate(model, q_anti, device, max_new=_dynamic_budget(q_anti, cfg.mode, extra=36))
        anti_ok = 0
        for (a, b), p1, p2 in zip(anti_pairs, p_anti[0::2], p_anti[1::2]):
            v1 = parse_signed_digits(extract_final(p1) or [])
            v2 = parse_signed_digits(extract_final(p2) or [])
            if v1 == a - b and v2 == b - a and v1 == -v2:
                anti_ok += 1
        out["sub_antisymmetry"] = dict(acc=anti_ok / n_cases, correct=anti_ok, total=n_cases)

        # 8d. Self-cancellation OOD: a - a == 0 on unseen 8-16 digit numbers
        zero_nums = [sample_number(rng, 8, 16, split=None) for _ in range(n_cases)]
        q_z = [[SUB] + digits_of(n) + [SEP] + digits_of(n) + [EQ] for n in zero_nums]
        p_z = generate(model, q_z, device, max_new=_dynamic_budget(q_z, cfg.mode, extra=48))
        z_ok = sum(extract_final(p) == [0] for p in p_z)
        out["sub_self_zero_ood"] = dict(acc=z_ok / n_cases, correct=z_ok, total=n_cases)

    # 9. Step 5 Algebraic Laws (NEVER explicitly taught as identities!)
    if cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        # 9a. Commutativity: a * b == b * a on unseen 2-3 digit pairs
        m_comm = [(sample_number(rng, 2, 3, split=None), sample_number(rng, 2, 3, split=None)) for _ in range(n_cases)]
        q_mc = [q for a, b in m_comm for q in (
            [MUL] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
            [MUL] + digits_of(b) + [SEP] + digits_of(a) + [EQ],
        )]
        p_mc = generate(model, q_mc, device, max_new=96)
        mc_ok = sum(
            extract_final(p1) == extract_final(p2) == digits_of(a * b)
            for (a, b), p1, p2 in zip(m_comm, p_mc[0::2], p_mc[1::2])
        )
        out["mul_commutativity_ood"] = dict(acc=mc_ok / n_cases, correct=mc_ok, total=n_cases)

        # 9b. Multiplicative identity OOD: a * 1 == a and 1 * a == a on unseen 8-16d numbers (a*1) + 2-4d (1*a)
        id1_nums = [sample_number(rng, 8, 16, split=None) for _ in range(n_cases)]
        q_id1 = [[MUL] + digits_of(n) + [SEP, 1, EQ] for n in id1_nums]
        p_id1 = generate(model, q_id1, device, max_new=64)
        id1_ok = sum(extract_final(p) == digits_of(n) for n, p in zip(id1_nums, p_id1))
        out["mul_identity_one_ood"] = dict(acc=id1_ok / n_cases, correct=id1_ok, total=n_cases)

        # 9c. Zero absorption OOD: a * 0 == 0 and 0 * a == 0 on unseen 8-16d numbers
        z0_nums = [sample_number(rng, 8, 16, split=None) for _ in range(n_cases)]
        q_z0 = [q for n in z0_nums for q in (
            [MUL] + digits_of(n) + [SEP, 0, EQ],
            [MUL, 0, SEP] + digits_of(n) + [EQ],
        )]
        p_z0 = generate(model, q_z0, device, max_new=32)
        z0_ok = sum(extract_final(p1) == [0] and extract_final(p2) == [0]
                    for p1, p2 in zip(p_z0[0::2], p_z0[1::2]))
        out["mul_zero_absorb_ood"] = dict(acc=z0_ok / n_cases, correct=z0_ok, total=n_cases)

        # 9d. Distributive law (chained model outputs): a * (b + c) == (a * b) + (a * c)
        dist_triples = [
            (sample_number(rng, 2, 3, split=None), rng.randint(10, 49), rng.randint(10, 49))
            for _ in range(n_cases)
        ]
        q_bc = [[SUM] + digits_of(b) + [SEP] + digits_of(c) + [EQ] for _, b, c in dist_triples]
        q_ab = [[MUL] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b, _ in dist_triples]
        q_ac = [[MUL] + digits_of(a) + [SEP] + digits_of(c) + [EQ] for a, _, c in dist_triples]
        p_bc = generate(model, q_bc, device, max_new=32)
        p_ab = generate(model, q_ab, device, max_new=80)
        p_ac = generate(model, q_ac, device, max_new=80)
        q_lhs, q_rhs, d_idx = [], [], []
        for i, ((a, b, c), pbc, pab, pac) in enumerate(zip(dist_triples, p_bc, p_ab, p_ac)):
            t_bc, t_ab, t_ac = extract_final(pbc), extract_final(pab), extract_final(pac)
            if (t_bc and t_ab and t_ac
                    and parse_digits(t_bc) is not None
                    and parse_digits(t_ab) is not None
                    and parse_digits(t_ac) is not None):
                d_idx.append(i)
                q_lhs.append([MUL] + digits_of(a) + [SEP] + t_bc + [EQ])
                q_rhs.append([SUM] + t_ab + [SEP] + t_ac + [EQ])
        p_lhs = generate(model, q_lhs, device, max_new=88) if q_lhs else []
        p_rhs = generate(model, q_rhs, device, max_new=48) if q_rhs else []
        dist_ok = 0
        for idx, pl, pr in zip(d_idx, p_lhs, p_rhs):
            a, b, c = dist_triples[idx]
            if extract_final(pl) == extract_final(pr) == digits_of(a * (b + c)):
                dist_ok += 1
        out["mul_distributive_law"] = dict(acc=dist_ok / n_cases, correct=dist_ok, total=n_cases)

        # 9e. Repeated addition equivalence (chained): a * 3 == (a + a) + a on unseen 3-6d numbers
        rep_nums = [sample_number(rng, 3, 6, split=None) for _ in range(n_cases)]
        q_m3 = [[MUL] + digits_of(a) + [SEP, 3, EQ] for a in rep_nums]
        q_aa = [[SUM] + digits_of(a) + [SEP] + digits_of(a) + [EQ] for a in rep_nums]
        p_m3 = generate(model, q_m3, device, max_new=40)
        p_aa = generate(model, q_aa, device, max_new=40)
        q_aaa, r_idx = [], []
        for i, (a, paa) in enumerate(zip(rep_nums, p_aa)):
            t_aa = extract_final(paa)
            if t_aa and parse_digits(t_aa) is not None:
                r_idx.append(i)
                q_aaa.append([SUM] + t_aa + [SEP] + digits_of(a) + [EQ])
        p_aaa = generate(model, q_aaa, device, max_new=40) if q_aaa else []
        rep_ok = 0
        for idx, paaa in zip(r_idx, p_aaa):
            a = rep_nums[idx]
            if extract_final(p_m3[idx]) == extract_final(paaa) == digits_of(a * 3):
                rep_ok += 1
        out["mul_repeated_addition"] = dict(acc=rep_ok / n_cases, correct=rep_ok, total=n_cases)

        # 9f. Cross-modal multiplication coherence: ●●● x ●●●● == ●●● x 4 == 3 x 4
        mm_pairs = [(rng.randint(0, 6), rng.randint(0, 6)) for _ in range(n_cases)]
        q_mm = [q for a, b in mm_pairs for q in (
            [MUL] + [OBJ] * a + [SEP] + [OBJ] * b + [EQ],
            [MUL] + [OBJ] * a + [SEP] + digits_of(b) + [EQ],
            [MUL] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
        )]
        p_mm = generate(model, q_mm, device, max_new=24)
        mm_ok = sum(
            extract_final(p1) == extract_final(p2) == extract_final(p3) == digits_of(a * b)
            for (a, b), p1, p2, p3 in zip(mm_pairs, p_mm[0::3], p_mm[1::3], p_mm[2::3])
        )
        out["mul_cross_modal"] = dict(acc=mm_ok / n_cases, correct=mm_ok, total=n_cases)

    # 10. Step 6 Euclidean Division Algebraic Laws (NEVER explicitly taught as identities!)
    if cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        # 10a. Euclidean identity (chained across dividi -> moltiplica -> somma!): q * b + r == a & 0 <= r < b
        euc_pairs = [
            (sample_number(rng, 3, 5, split=None), rng.randint(2, 9) if i % 2 == 0 else rng.randint(10, 89))
            for i in range(n_cases)
        ]
        q_div = [[DIV] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in euc_pairs]
        p_div = generate(model, q_div, device, max_new=48)
        q_mul, e_meta = [], []
        for i, ((a, b), pd) in enumerate(zip(euc_pairs, p_div)):
            fin = extract_final(pd)
            if fin and SEP in fin:
                si = fin.index(SEP)
                qv = parse_digits(fin[:si])
                rv = parse_digits(fin[si + 1:])
                if qv is not None and rv is not None and 0 <= rv < b:
                    e_meta.append((i, a, b, qv, rv))
                    q_mul.append([MUL] + digits_of(qv) + [SEP] + digits_of(b) + [EQ])
        p_mul = generate(model, q_mul, device, max_new=72) if q_mul else []
        q_add, e2_meta = [], []
        for (i, a, b, qv, rv), pm in zip(e_meta, p_mul):
            tm = extract_final(pm)
            if tm and parse_digits(tm) is not None:
                e2_meta.append((i, a))
                q_add.append([SUM] + tm + [SEP] + digits_of(rv) + [EQ])
        p_add = generate(model, q_add, device, max_new=36) if q_add else []
        euc_ok = sum(extract_final(pa) == digits_of(a) for (_, a), pa in zip(e2_meta, p_add))
        out["div_euclid_identity"] = dict(acc=euc_ok / n_cases, correct=euc_ok, total=n_cases)

        # 10b. Inverse of multiplication (chained): dividi(moltiplica(a, b), b) == (a, 0)
        dm_pairs = [
            (sample_number(rng, 2, 3, split=None), rng.randint(2, 9) if i % 2 == 0 else rng.randint(10, 49))
            for i in range(n_cases)
        ]
        q_m = [[MUL] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in dm_pairs]
        p_m = generate(model, q_m, device, max_new=64)
        q_d, dm_idx = [], []
        for i, ((a, b), pm) in enumerate(zip(dm_pairs, p_m)):
            tm = extract_final(pm)
            if tm and parse_digits(tm) is not None:
                dm_idx.append(i)
                q_d.append([DIV] + tm + [SEP] + digits_of(b) + [EQ])
        p_d = generate(model, q_d, device, max_new=56) if q_d else []
        dm_ok = sum(extract_final(pd) == (digits_of(dm_pairs[idx][0]) + [SEP, 0]) for idx, pd in zip(dm_idx, p_d))
        out["div_inverse_mul"] = dict(acc=dm_ok / n_cases, correct=dm_ok, total=n_cases)

        # 10c. Division by 1 OOD: dividi(n, 1) == (n, 0) on unseen 8-16d numbers
        d1_nums = [sample_number(rng, 8, 16, split=None) for _ in range(n_cases)]
        q_d1 = [[DIV] + digits_of(n) + [SEP, 1, EQ] for n in d1_nums]
        p_d1 = generate(model, q_d1, device, max_new=56)
        d1_ok = sum(extract_final(p) == (digits_of(n) + [SEP, 0]) for n, p in zip(d1_nums, p_d1))
        out["div_by_one_ood"] = dict(acc=d1_ok / n_cases, correct=d1_ok, total=n_cases)

        # 10d. Self-division: dividi(n, n) == (1, 0) on unseen 2-digit numbers
        ds_nums = [rng.randint(10, 99) for _ in range(n_cases)]
        q_ds = [[DIV] + digits_of(n) + [SEP] + digits_of(n) + [EQ] for n in ds_nums]
        p_ds = generate(model, q_ds, device, max_new=32)
        ds_ok = sum(extract_final(p) == [1, SEP, 0] for p in p_ds)
        out["div_self_one_ood"] = dict(acc=ds_ok / n_cases, correct=ds_ok, total=n_cases)

    # 11. Step 7 Formal Logic & Set Theory Laws (NEVER explicitly taught as identities!)
    if cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        # 11a. Double negation OOD: non ( non ( F ) ) == F on unseen 3-5 op formulas
        dn_fs = [make_logic_expr(rng, rng.randint(3, 5)) for _ in range(n_cases)]
        q_dn = [q for f in dn_fs for q in (
            [LOGIC] + f + [EQ],
            [LOGIC, NOT, LPAREN, NOT, LPAREN] + f + [RPAREN, RPAREN, EQ],
        )]
        p_dn = generate(model, q_dn, device, max_new=220)
        dn_ok = sum(
            extract_final(p1) == extract_final(p2) == extract_final(logic_answer(f, cfg.mode))
            for f, p1, p2 in zip(dn_fs, p_dn[0::2], p_dn[1::2])
        )
        out["logic_double_negation_ood"] = dict(acc=dn_ok / n_cases, correct=dn_ok, total=n_cases)

        # 11b. De Morgan (AND): non ( A e B ) == ( non ( A ) ) o ( non ( B ) )
        # 11c. De Morgan (OR):  non ( A o B ) == ( non ( A ) ) e ( non ( B ) )
        def _wrap(f: list[int]) -> list[int]:
            return [LPAREN] + f + [RPAREN] if len(f) > 1 else list(f)

        for label, op1, op2 in (("logic_de_morgan_and", AND, OR), ("logic_de_morgan_or", OR, AND)):
            pairs_f = [(make_logic_expr(rng, rng.randint(0, 2)), make_logic_expr(rng, rng.randint(0, 2))) for _ in range(n_cases)]
            q_dm, exps_dm = [], []
            for a, b in pairs_f:
                lhs = [NOT, LPAREN] + _wrap(a) + [op1] + _wrap(b) + [RPAREN]
                rhs = [LPAREN, NOT] + _wrap(a) + [RPAREN, op2, LPAREN, NOT] + _wrap(b) + [RPAREN]
                q_dm.extend(([LOGIC] + lhs + [EQ], [LOGIC] + rhs + [EQ]))
                exps_dm.append(extract_final(logic_answer(lhs, cfg.mode)))
            p_dm = generate(model, q_dm, device, max_new=200)
            dm_ok = sum(
                extract_final(p1) == extract_final(p2) == exp
                for exp, p1, p2 in zip(exps_dm, p_dm[0::2], p_dm[1::2])
            )
            out[label] = dict(acc=dm_ok / n_cases, correct=dm_ok, total=n_cases)

        # 11d. Contrapositive: ( A implica B ) == ( non B ) implica ( non A )
        cp_pairs = [(make_logic_expr(rng, rng.randint(0, 2)), make_logic_expr(rng, rng.randint(0, 2))) for _ in range(n_cases)]
        q_cp, exps_cp = [], []
        for a, b in cp_pairs:
            lhs = _wrap(a) + [IMPLIES] + _wrap(b)
            rhs = [LPAREN, NOT] + _wrap(b) + [RPAREN, IMPLIES, LPAREN, NOT] + _wrap(a) + [RPAREN]
            q_cp.extend(([LOGIC] + lhs + [EQ], [LOGIC] + rhs + [EQ]))
            exps_cp.append(extract_final(logic_answer(lhs, cfg.mode)))
        p_cp = generate(model, q_cp, device, max_new=200)
        cp_ok = sum(
            extract_final(p1) == extract_final(p2) == exp
            for exp, p1, p2 in zip(exps_cp, p_cp[0::2], p_cp[1::2])
        )
        out["logic_contrapositive"] = dict(acc=cp_ok / n_cases, correct=cp_ok, total=n_cases)

        # 11e & 11f. Commutativity of union & intersection on OOD 7-10 element sets
        for label, cmd_id in (("set_union_commutativity_ood", UNION), ("set_intersect_commutativity_ood", INTERSECT)):
            sp = []
            for _ in range(n_cases):
                pool = rng.sample(range(30), 14)
                a_el = sorted(rng.sample(pool, rng.randint(7, 10)))
                b_el = sorted(rng.sample(pool, rng.randint(7, 10)))
                sp.append((a_el, b_el))
            qs_c = [q for a, b in sp for q in (
                [cmd_id] + encode_set(a) + [SEMI] + encode_set(b) + [EQ],
                [cmd_id] + encode_set(b) + [SEMI] + encode_set(a) + [EQ],
            )]
            ps_c = generate(model, qs_c, device, max_new=(84 if cmd_id == UNION else 220))
            c_ok = 0
            for (a, b), p1, p2 in zip(sp, ps_c[0::2], ps_c[1::2]):
                exp = encode_set(sorted(set(a) | set(b)) if cmd_id == UNION else sorted(set(a) & set(b)))
                if extract_final(p1) == extract_final(p2) == exp:
                    c_ok += 1
            out[label] = dict(acc=c_ok / n_cases, correct=c_ok, total=n_cases)

        # 11g. Inclusion-Exclusion Theorem (chained across 5 commands: unione, intersezione, cardinalita, somma, sottrai!):
        #      |A U B| == |A| + |B| - |A n B|
        ie_pairs = []
        for _ in range(n_cases):
            pool = rng.sample(range(30), 10)
            a_el = sorted(rng.sample(pool, rng.randint(2, 6)))
            b_el = sorted(rng.sample(pool, rng.randint(2, 6)))
            ie_pairs.append((a_el, b_el))
        q_u = [[UNION] + encode_set(a) + [SEMI] + encode_set(b) + [EQ] for a, b in ie_pairs]
        q_i = [[INTERSECT] + encode_set(a) + [SEMI] + encode_set(b) + [EQ] for a, b in ie_pairs]
        q_ca = [[CARD] + encode_set(a) + [EQ] for a, _ in ie_pairs]
        q_cb = [[CARD] + encode_set(b) + [EQ] for _, b in ie_pairs]
        p_u = generate(model, q_u, device, max_new=64)
        p_i = generate(model, q_i, device, max_new=140)
        p_ca = generate(model, q_ca, device, max_new=96)
        p_cb = generate(model, q_cb, device, max_new=96)
        q_cu, q_ci, q_sum, ie_idx = [], [], [], []
        for i, ((a, b), pu, pi, pca, pcb) in enumerate(zip(ie_pairs, p_u, p_i, p_ca, p_cb)):
            fu, fi, fca, fcb = extract_final(pu), extract_final(pi), extract_final(pca), extract_final(pcb)
            if (fu and fi and fca and fcb
                    and parse_set(fu) is not None and parse_set(fi) is not None
                    and parse_digits(fca) is not None and parse_digits(fcb) is not None):
                ie_idx.append(i)
                q_cu.append([CARD] + fu + [EQ])
                q_ci.append([CARD] + fi + [EQ])
                q_sum.append([SUM] + fca + [SEP] + fcb + [EQ])
        p_cu = generate(model, q_cu, device, max_new=128) if q_cu else []
        p_ci = generate(model, q_ci, device, max_new=96) if q_ci else []
        p_sum = generate(model, q_sum, device, max_new=24) if q_sum else []
        q_sub_ie, ie2 = [], []
        for idx, pcu, pci, psum in zip(ie_idx, p_cu, p_ci, p_sum):
            fcu, fci, fsum = extract_final(pcu), extract_final(pci), extract_final(psum)
            if fcu and fci and fsum and parse_digits(fcu) is not None and parse_digits(fci) is not None and parse_digits(fsum) is not None:
                ie2.append((idx, fcu))
                q_sub_ie.append([SUB] + fsum + [SEP] + fci + [EQ])
        p_sub_ie = generate(model, q_sub_ie, device, max_new=28) if q_sub_ie else []
        ie_ok = 0
        for (idx, fcu), psub in zip(ie2, p_sub_ie):
            a_el, b_el = ie_pairs[idx]
            exp_card = digits_of(len(set(a_el) | set(b_el)))
            if fcu == extract_final(psub) == exp_card:
                ie_ok += 1
        out["set_inclusion_exclusion"] = dict(acc=ie_ok / n_cases, correct=ie_ok, total=n_cases)

        # 11h. Subset iff difference is empty: sottoinsieme(A, B) == si  <=>  differenza(A, B) == vuoto
        sd_pairs = []
        for i in range(n_cases):
            b_el = sorted(rng.sample(range(30), rng.randint(3, 6)))
            if i % 2 == 0:
                a_el = sorted(rng.sample(b_el, rng.randint(1, len(b_el))))
            else:
                outside = [v for v in range(30) if v not in b_el]
                a_el = sorted(rng.sample(b_el, rng.randint(1, min(4, len(b_el)))) + [rng.choice(outside)])
            sd_pairs.append((a_el, b_el))
        q_sub_s = [[SUBSET] + encode_set(a) + [SEMI] + encode_set(b) + [EQ] for a, b in sd_pairs]
        q_dif_s = [[SETDIFF] + encode_set(a) + [SEMI] + encode_set(b) + [EQ] for a, b in sd_pairs]
        p_sub_s = generate(model, q_sub_s, device, max_new=140)
        p_dif_s = generate(model, q_dif_s, device, max_new=140)
        sd_ok = 0
        for (a, b), ps, pd in zip(sd_pairs, p_sub_s, p_dif_s):
            fs, fd = extract_final(ps), extract_final(pd)
            is_sub = set(a).issubset(b)
            if is_sub and fs == [YES] and fd == [EMPTY]:
                sd_ok += 1
            elif (not is_sub) and fs == [NO] and fd == encode_set(sorted(set(a) - set(b))):
                sd_ok += 1
        out["set_subset_diff_empty"] = dict(acc=sd_ok / n_cases, correct=sd_ok, total=n_cases)

    # 12. Step 8 Symbolic Algebra & Multi-Hop Deduction Laws (NEVER explicitly taught as identities!)
    if cfg.include_step8 or cfg.include_step9:
        # 12a. Solve-then-Eval Soundness: risolvi(a*x +- b ~ c) -> x_hat -> valuta(a*x +- b ; x ~ x_hat) == c
        se_eqs = []
        for _ in range(n_cases):
            a = rng.randint(2, 9)
            op = rng.choice(("+", "-"))
            x_val = sample_number(rng, 2, 4, split=None)
            b = sample_number(rng, 2, 4, split=None)
            if op == "-" and a * x_val < b:
                b = rng.randint(1, a * x_val)
            c = a * x_val + b if op == "+" else a * x_val - b
            se_eqs.append((a, op, b, c, x_val))
        q_solve = [risolvi_prompt(a, op, b, c) for a, op, b, c, _ in se_eqs]
        p_solve = generate(model, q_solve, device, max_new=110)
        q_eval, se_idx = [], []
        for i, ((a, op, b, c, _), ps) in enumerate(zip(se_eqs, p_solve)):
            fx = extract_final(ps)
            x_hat = parse_digits(fx) if fx else None
            if x_hat is not None:
                se_idx.append(i)
                q_eval.append(valuta_prompt(a, op, b, x_hat))
        p_eval = generate(model, q_eval, device, max_new=110) if q_eval else []
        se_ok = sum(
            extract_final(pe) == digits_of(se_eqs[idx][3])
            for idx, pe in zip(se_idx, p_eval)
        )
        out["alg_solve_then_eval"] = dict(acc=se_ok / n_cases, correct=se_ok, total=n_cases)

        # 12b. Linearity of Evaluation: valuta(a*x ; x ~ v1+v2) == somma(valuta(a*x ; x ~ v1), valuta(a*x ; x ~ v2))
        lin_cases = [(rng.randint(2, 9), sample_number(rng, 2, 3, split=None), sample_number(rng, 2, 3, split=None))
                     for _ in range(n_cases)]
        q_l1 = [valuta_prompt(a, None, 0, v1) for a, v1, _ in lin_cases]
        q_l2 = [valuta_prompt(a, None, 0, v2) for a, _, v2 in lin_cases]
        q_ls = [valuta_prompt(a, None, 0, v1 + v2) for a, v1, v2 in lin_cases]
        p_l1 = generate(model, q_l1, device, max_new=72)
        p_l2 = generate(model, q_l2, device, max_new=72)
        p_ls = generate(model, q_ls, device, max_new=72)
        q_sum_l, lin_idx = [], []
        for i, ((a, v1, v2), p1, p2) in enumerate(zip(lin_cases, p_l1, p_l2)):
            f1, f2 = extract_final(p1), extract_final(p2)
            if f1 and f2 and parse_digits(f1) is not None and parse_digits(f2) is not None:
                lin_idx.append(i)
                q_sum_l.append([SUM] + f1 + [SEP] + f2 + [EQ])
        p_sum_l = generate(model, q_sum_l, device, max_new=48) if q_sum_l else []
        lin_ok = 0
        for idx, psum in zip(lin_idx, p_sum_l):
            a, v1, v2 = lin_cases[idx]
            exp = digits_of(a * (v1 + v2))
            if extract_final(p_ls[idx]) == extract_final(psum) == exp:
                lin_ok += 1
        out["alg_eval_linearity"] = dict(acc=lin_ok / n_cases, correct=lin_ok, total=n_cases)

        # 12b2. Equation Symmetry & Term-Order Invariance (NEVER explicitly taught as an identity!):
        # risolvi(a*x + b = c) == risolvi(c = b + a*x)  AND  risolvi(a*x + b = c_x*x + d) == risolvi(c_x*x + d = a*x + b)
        from neurosleep.tasks import risolvi2_prompt
        sym_qs, sym_exps = [], []
        for i in range(n_cases):
            if i % 2 == 0:
                a = rng.randint(2, 9)
                xv = rng.randint(10, 499)
                b = rng.randint(5, 399)
                c = a * xv + b
                sym_qs.extend((risolvi_prompt(a, "+", b, c), risolvi_prompt(a, "+", b, c, swap=True, order="bx")))
                sym_exps.append(digits_of(xv))
            else:
                cx = rng.randint(1, 4)
                da = rng.randint(1, 8 - cx)
                a = cx + da
                xv = rng.randint(5, 299)
                b = rng.randint(5, 299)
                d = b + da * xv
                sym_qs.extend((risolvi2_prompt(a, "+", b, cx, "+", d), risolvi2_prompt(cx, "+", d, a, "+", b)))
                sym_exps.append(digits_of(xv))
        p_sym = generate(model, sym_qs, device, max_new=128)
        sym_ok = sum(
            extract_final(p1) == extract_final(p2) == exp
            for exp, p1, p2 in zip(sym_exps, p_sym[0::2], p_sym[1::2])
        )
        out["risolvi_symmetry_invariance"] = dict(acc=sym_ok / n_cases, correct=sym_ok, total=n_cases)

        # 12c. Deduction Transitivity OOD (5-7 hops): extending chain s0->...->sk with sk->s_next preserves reachability
        tr_qs = []
        for _ in range(n_cases):
            syms = list(DEDUCE_SYM_IDS)
            rng.shuffle(syms)
            k = rng.randint(5, 6)
            chain = syms[:k + 2]
            r_base = [(chain[j], chain[j + 1]) for j in range(k)]
            r_ext = list(r_base) + [(chain[k], chain[k + 1])]
            rng.shuffle(r_base)
            rng.shuffle(r_ext)
            tr_qs.extend((deduci_prompt(r_base, [chain[0]], chain[k]),
                          deduci_prompt(r_ext, [chain[0]], chain[k + 1])))
        p_tr = generate(model, tr_qs, device, max_new=72)
        tr_ok = sum(extract_final(p1) == [YES] and extract_final(p2) == [YES]
                    for p1, p2 in zip(p_tr[0::2], p_tr[1::2]))
        out["deduci_transitivity_ood"] = dict(acc=tr_ok / n_cases, correct=tr_ok, total=n_cases)

        # 12d. Deduction Asymmetry OOD (5-7 hops): directed chain s0->...->sk gives `si` forward and `no` backward!
        as_qs = []
        for _ in range(n_cases):
            syms = list(DEDUCE_SYM_IDS)
            rng.shuffle(syms)
            k = rng.randint(5, 7)
            chain = syms[:k + 1]
            r_dir = [(chain[j], chain[j + 1]) for j in range(k)]
            rng.shuffle(r_dir)
            as_qs.extend((deduci_prompt(r_dir, [chain[0]], chain[k]),
                          deduci_prompt(r_dir, [chain[k]], chain[0])))
        p_as = generate(model, as_qs, device, max_new=72)
        as_ok = sum(extract_final(p1) == [YES] and extract_final(p2) == [NO]
                    for p1, p2 in zip(p_as[0::2], p_as[1::2]))
        out["deduci_asymmetry_ood"] = dict(acc=as_ok / n_cases, correct=as_ok, total=n_cases)

    # 13. Step 9 Sorting & Recursive GCD Laws (NEVER explicitly taught as identities!)
    if cfg.include_step9:
        # 13a. Sort idempotence OOD (7-8 elems): ordina(ordina(L)) == ordina(L)
        si_lists = [rng.sample(range(100), rng.randint(7, 8)) for _ in range(n_cases)]
        q_s1 = [[SORT_CMD] + encode_set(el) + [EQ] for el in si_lists]
        p_s1 = generate(model, q_s1, device, max_new=220)
        q_s2, si_idx = [], []
        for i, p1 in enumerate(p_s1):
            f1 = extract_final(p1)
            if f1 and parse_set(f1) is not None:
                si_idx.append(i)
                q_s2.append([SORT_CMD] + f1 + [EQ])
        p_s2 = generate(model, q_s2, device, max_new=220) if q_s2 else []
        si_ok = sum(
            extract_final(p_s1[idx]) == extract_final(p2) == encode_set(sorted(si_lists[idx]))
            for idx, p2 in zip(si_idx, p_s2)
        )
        out["sort_idempotence_ood"] = dict(acc=si_ok / n_cases, correct=si_ok, total=n_cases)

        # 13b. Sort preserves cardinality (chained ordina + cardinalita): cardinalita(ordina(L)) == cardinalita(L)
        sc_lists = [rng.sample(range(100), rng.randint(3, 6)) for _ in range(n_cases)]
        q_sc_s = [[SORT_CMD] + encode_set(el) + [EQ] for el in sc_lists]
        q_sc_c1 = [[CARD] + encode_set(el) + [EQ] for el in sc_lists]
        p_sc_s = generate(model, q_sc_s, device, max_new=140)
        p_sc_c1 = generate(model, q_sc_c1, device, max_new=80)
        q_sc_c2, sc_idx = [], []
        for i, ps in enumerate(p_sc_s):
            fs = extract_final(ps)
            if fs and parse_set(fs) is not None:
                sc_idx.append(i)
                q_sc_c2.append([CARD] + fs + [EQ])
        p_sc_c2 = generate(model, q_sc_c2, device, max_new=80) if q_sc_c2 else []
        sc_ok = sum(
            extract_final(p_sc_c1[idx]) == extract_final(pc2) == digits_of(len(sc_lists[idx]))
            for idx, pc2 in zip(sc_idx, p_sc_c2)
        )
        out["sort_preserves_card"] = dict(acc=sc_ok / n_cases, correct=sc_ok, total=n_cases)

        # 13c. GCD commutativity on unseen pairs: mcd(a, b) == mcd(b, a)
        gc_pairs = [(rng.randint(12, 99), rng.randint(12, 99)) for _ in range(n_cases)]
        q_gc = [q for a, b in gc_pairs for q in (
            [GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ],
            [GCD_CMD] + digits_of(b) + [SEP] + digits_of(a) + [EQ],
        )]
        p_gc = generate(model, q_gc, device, max_new=96)
        gc_ok = sum(
            extract_final(p1) == extract_final(p2) == digits_of(math.gcd(a, b))
            for (a, b), p1, p2 in zip(gc_pairs, p_gc[0::2], p_gc[1::2])
        )
        out["gcd_commutativity_ood"] = dict(acc=gc_ok / n_cases, correct=gc_ok, total=n_cases)

        # 13d. GCD divides both (chained mcd + dividi): g = mcd(a, b) => a % g == 0 and b % g == 0
        gd_pairs = []
        for _ in range(n_cases):
            g = rng.randint(2, 9)
            a = g * rng.randint(2, 99 // g)
            b = g * rng.randint(2, 99 // g)
            gd_pairs.append((a, b))
        q_gd = [[GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in gd_pairs]
        p_gd = generate(model, q_gd, device, max_new=96)
        q_da, q_db, gd_idx = [], [], []
        for i, ((a, b), pg) in enumerate(zip(gd_pairs, p_gd)):
            fg = extract_final(pg)
            gv = parse_digits(fg) if fg else None
            if gv is not None and gv >= 1:
                gd_idx.append((i, gv))
                q_da.append([DIV] + digits_of(a) + [SEP] + fg + [EQ])
                q_db.append([DIV] + digits_of(b) + [SEP] + fg + [EQ])
        p_da = generate(model, q_da, device, max_new=64) if q_da else []
        p_db = generate(model, q_db, device, max_new=64) if q_db else []
        gd_ok = 0
        for (idx, gv), pda, pdb in zip(gd_idx, p_da, p_db):
            a, b = gd_pairs[idx]
            exp_a = digits_of(a // gv) + [SEP, 0]
            exp_b = digits_of(b // gv) + [SEP, 0]
            if gv == math.gcd(a, b) and extract_final(pda) == exp_a and extract_final(pdb) == exp_b:
                gd_ok += 1
        out["gcd_divides_both"] = dict(acc=gd_ok / n_cases, correct=gd_ok, total=n_cases)

    if cfg.include_step11 or cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import (
            decimale_prompt, decimal_tokens, frazione_op_prompt, fraction_tokens,
            potenza_prompt, radice_prompt,
        )
        # 14a. Decimal addition commutativity: decimale(a + b) == decimale(b + a)
        dc_cases = []
        for _ in range(n_cases):
            sa, sb = rng.randint(1, 2), rng.randint(1, 2)
            ai, bi = rng.randint(10, 9999), rng.randint(10, 9999)
            s = max(sa, sb)
            exp = decimal_tokens(ai * (10 ** (s - sa)) + bi * (10 ** (s - sb)), s)
            dc_cases.append((decimale_prompt(ai, sa, "+", bi, sb), decimale_prompt(bi, sb, "+", ai, sa), exp))
        p_dc = generate(model, [q for q1, q2, _ in dc_cases for q in (q1, q2)], device, max_new=96)
        dc_ok = sum(extract_final(p1) == extract_final(p2) == exp
                    for (_, _, exp), p1, p2 in zip(dc_cases, p_dc[0::2], p_dc[1::2]))
        out["dec_commutativity_ood"] = dict(acc=dc_ok / n_cases, correct=dc_ok, total=n_cases)

        # 14b. Fraction multiplication commutativity: (a/b)*(c/d) == (c/d)*(a/b)
        fm_cases = []
        for _ in range(n_cases):
            a, b, c, d = rng.randint(1, 9), rng.randint(2, 12), rng.randint(1, 9), rng.randint(2, 12)
            fm_cases.append((frazione_op_prompt(a, b, "*", c, d), frazione_op_prompt(c, d, "*", a, b),
                             fraction_tokens(a * c, b * d)))
        p_fm = generate(model, [q for q1, q2, _ in fm_cases for q in (q1, q2)], device, max_new=180)
        fm_ok = sum(extract_final(p1) == extract_final(p2) == exp
                    for (_, _, exp), p1, p2 in zip(fm_cases, p_fm[0::2], p_fm[1::2]))
        out["frac_mul_commutativity"] = dict(acc=fm_ok / n_cases, correct=fm_ok, total=n_cases)

        # 14c. Square-root inverse on squares: radice(n * n) == n
        sq_ns = [rng.randint(5, 65) for _ in range(n_cases)]
        p_sq = generate(model, [radice_prompt(n * n) for n in sq_ns], device, max_new=150)
        sq_ok = sum(extract_final(p) == digits_of(n) for n, p in zip(sq_ns, p_sq))
        out["sqrt_square_inverse"] = dict(acc=sq_ok / n_cases, correct=sq_ok, total=n_cases)

        # 14d. Exponent product law: b^m * b^n == b^(m+n)
        pw_cases = [(rng.randint(2, 4), rng.randint(1, 3), rng.randint(1, 2)) for _ in range(n_cases)]
        q_pw = [q for b, m, n in pw_cases for q in (potenza_prompt(b, m), potenza_prompt(b, n), potenza_prompt(b, m + n))]
        p_pw = generate(model, q_pw, device, max_new=110)
        pw_ok = 0
        for (b, m, n), pm, pn, pmn in zip(pw_cases, p_pw[0::3], p_pw[1::3], p_pw[2::3]):
            vm, vn, vmn = parse_digits(extract_final(pm) or []), parse_digits(extract_final(pn) or []), parse_digits(extract_final(pmn) or [])
            if vm is not None and vn is not None and vmn == vm * vn == (b ** (m + n)):
                pw_ok += 1
        out["pow_product_rule"] = dict(acc=pw_ok / n_cases, correct=pw_ok, total=n_cases)

    if cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import calcola_prompt, disequazione_prompt
        # 15a. Calcola distributive law: a * (b + c) == (a * b) + (a * c)
        cd_cases = [(rng.randint(2, 9), rng.randint(2, 12), rng.randint(2, 12)) for _ in range(n_cases)]
        q_cd = [q for a, b, c in cd_cases for q in (
            calcola_prompt(("*", a, ("+", b, c))),
            calcola_prompt(("+", ("*", a, b), ("*", a, c))),
        )]
        p_cd = generate(model, q_cd, device, max_new=120)
        cd_ok = sum(extract_final(p1) == extract_final(p2) == digits_of(a * (b + c))
                    for (a, b, c), p1, p2 in zip(cd_cases, p_cd[0::2], p_cd[1::2]))
        out["calc_distributive_law"] = dict(acc=cd_ok / n_cases, correct=cd_ok, total=n_cases)

        # 15b. Implicit Operator Precedence Law: calcola(a + b * c) == calcola(a + (b * c)) == a + b*c
        cp_cases = [(rng.randint(2, 20), rng.randint(2, 12), rng.randint(2, 12)) for _ in range(n_cases)]
        q_cp = [q for a, b, c in cp_cases for q in (
            calcola_prompt(("+", a, ("*", b, c)), minimal_parens=True),
            calcola_prompt(("+", a, ("*", b, c)), minimal_parens=False),
        )]
        p_cp = generate(model, q_cp, device, max_new=96)
        cp_ok = sum(extract_final(p1) == extract_final(p2) == digits_of(a + b * c)
                    for (a, b, c), p1, p2 in zip(cp_cases, p_cp[0::2], p_cp[1::2]))
        out["calc_precedence_law"] = dict(acc=cp_ok / n_cases, correct=cp_ok, total=n_cases)

        # 15c. Inequality Flip & Commutativity Invariance: disequazione(a*x + b > c) == disequazione(c < b + a*x)
        iq_cases = []
        for i in range(n_cases):
            a = rng.randint(2, 9)
            k = rng.randint(5, 399)
            b = rng.randint(5, 399)
            c = a * k + b
            rel = ">" if i % 2 == 0 else "<"
            rel_id = GT if rel == ">" else LT
            iq_cases.append((
                disequazione_prompt(a, "+", b, rel, c),
                disequazione_prompt(a, "+", b, rel, c, swap=True, order="bx"),
                [VAR_X, rel_id] + digits_of(k),
            ))
        p_iq = generate(model, [q for q1, q2, _ in iq_cases for q in (q1, q2)], device, max_new=110)
        iq_ok = sum(extract_final(p1) == extract_final(p2) == exp
                    for (_, _, exp), p1, p2 in zip(iq_cases, p_iq[0::2], p_iq[1::2]))
        out["ineq_flip_invariance"] = dict(acc=iq_ok / n_cases, correct=iq_ok, total=n_cases)

    if cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_advanced import (
            deduci_neg_prompt, eval_cnf, make_cnf_instance, parse_sat_assignment, soddisfa_prompt,
        )
        # 16a. Modus Tollens vs Denying-the-Antecedent fallacy: (a->...->z ; non z ? non a == si) AND (non a ? non z == no)
        mt_qs = []
        for _ in range(n_cases):
            syms = list(DEDUCE_SYM_IDS)
            rng.shuffle(syms)
            k = rng.randint(4, 6)
            ch = syms[:k + 1]
            rs = [(ch[i], ch[i + 1]) for i in range(k)]
            rng.shuffle(rs)
            mt_qs.extend((deduci_neg_prompt(rs, [(ch[-1], False)], (ch[0], False)),
                          deduci_neg_prompt(rs, [(ch[0], False)], (ch[-1], False))))
        p_mt = generate(model, mt_qs, device, max_new=110)
        mt_ok = sum(extract_final(p1) == [YES] and extract_final(p2) == [NO]
                    for p1, p2 in zip(p_mt[0::2], p_mt[1::2]))
        out["deduci_mt_soundness"] = dict(acc=mt_ok / n_cases, correct=mt_ok, total=n_cases)

        # 16b. SAT Model Soundness: every satisfiable CNF gets a verified satisfying assignment
        sc_cls = [make_cnf_instance(rng, 3, rng.randint(3, 5), want_sat=True) for _ in range(n_cases)]
        p_sc = generate(model, [soddisfa_prompt(c) for c in sc_cls], device, max_new=140)
        sc_ok = 0
        for cls, p in zip(sc_cls, p_sc):
            asg = parse_sat_assignment(extract_final(p) or [])
            needed = {v for cl in cls for v, _ in cl}
            if asg is not None and needed.issubset(asg.keys()) and eval_cnf(cls, asg):
                sc_ok += 1
        out["sat_model_soundness"] = dict(acc=sc_ok / n_cases, correct=sc_ok, total=n_cases)

    if cfg.include_step14 or cfg.include_step15:
        from neurosleep.tasks_fol import (
            eval_pred, filtra_prompt, make_balanced_set, make_random_atom,
            make_sillogismo_instance, quantifica_answer, quantifica_prompt, sillogismo_prompt,
        )
        # 17a. De Morgan's Law for Quantifiers: not(forall x in S. P(x)) <=> exists x in S. not P(x)
        # Checks BOTH opposite verdicts AND identical first witness/counterexample element!
        dm_cases = []
        for i in range(n_cases):
            atom = make_random_atom(rng)
            el = make_balanced_set(rng, atom, rng.randint(4, 8), want_all_true=(i % 2 == 0))
            dm_cases.append((
                el, atom,
                quantifica_prompt("ogni", el, atom),
                quantifica_prompt("esiste", el, ("not", atom)),
            ))
        p_dm = generate(model, [q for _, _, q1, q2 in dm_cases for q in (q1, q2)], device, max_new=150)
        dm_ok = 0
        for (el, atom, _, _), p1, p2 in zip(dm_cases, p_dm[0::2], p_dm[1::2]):
            e1 = extract_final(quantifica_answer("ogni", el, atom, cfg.mode))
            e2 = extract_final(quantifica_answer("esiste", el, ("not", atom), cfg.mode))
            if extract_final(p1) == e1 and extract_final(p2) == e2:
                dm_ok += 1
        out["fol_demorgan_quantifier"] = dict(acc=dm_ok / n_cases, correct=dm_ok, total=n_cases)

        # 17b. Cross-task FOL Coherence: filtra(S, P) == S <=> quantifica(ogni, S, P) == si
        #      AND filtra(S, P) != vuoto <=> quantifica(esiste, S, P) == si
        fc_cases = []
        for i in range(n_cases):
            atom = make_random_atom(rng)
            mode_k = i % 3
            el = (make_balanced_set(rng, atom, rng.randint(4, 7), want_all_true=True) if mode_k == 0
                  else (make_balanced_set(rng, atom, rng.randint(4, 7), want_any_true=False) if mode_k == 1
                        else sorted(rng.sample(range(1, 100), rng.randint(4, 7)))))
            fc_cases.append((el, atom, filtra_prompt(el, atom), quantifica_prompt("ogni", el, atom),
                             quantifica_prompt("esiste", el, atom)))
        p_fc = generate(model, [q for _, _, qf, qa, qe in fc_cases for q in (qf, qa, qe)], device, max_new=150)
        fc_ok = 0
        for (el, atom, _, _, _), pf, pa, pe in zip(fc_cases, p_fc[0::3], p_fc[1::3], p_fc[2::3]):
            kept = [x for x in el if eval_pred(atom, x)]
            ff = extract_final(pf)
            fa = extract_final(pa) or []
            fe = extract_final(pe) or []
            ok_f = (ff == encode_set(kept))
            ok_a = (fa[:1] == ([YES] if len(kept) == len(el) else [NO]))
            ok_e = (fe[:1] == ([YES] if len(kept) > 0 else [NO]))
            if ok_f and ok_a and ok_e:
                fc_ok += 1
        out["fol_filter_quantifier_coherence"] = dict(acc=fc_ok / n_cases, correct=fc_ok, total=n_cases)

        # 17c. Syllogism Soundness vs Fallacies: valid Barbara/Darii == si AND Converse/Undistributed Middle == no
        sy_qs = []
        for i in range(n_cases):
            k_len = rng.randint(4, 6)
            pr_v, qr_v = make_sillogismo_instance(rng, k_len, kind=("barbara" if i % 2 == 0 else "darii"))
            pr_f, qr_f = make_sillogismo_instance(rng, k_len, kind=("trap_undist_mid" if i % 2 == 0 else "trap_ex_converse"))
            sy_qs.extend((sillogismo_prompt(pr_v, qr_v), sillogismo_prompt(pr_f, qr_f)))
        p_sy = generate(model, sy_qs, device, max_new=140)
        sy_ok = sum(extract_final(p1) == [YES] and extract_final(p2) == [NO]
                    for p1, p2 in zip(p_sy[0::2], p_sy[1::2]))
        out["fol_syllogism_soundness"] = dict(acc=sy_ok / n_cases, correct=sy_ok, total=n_cases)

    if cfg.include_step15:
        from neurosleep.tasks_advanced import calcola_prompt
        from neurosleep.tasks_compositional import (
            espandi_prompt, fattorizza_prompt, logica_smt_prompt, mcm_prompt, primo_prompt,
        )
        from neurosleep.tasks_fol import quantifica_prompt
        from neurosleep.vocab import STAR

        # 18a. Fundamental Arithmetic Identity (NEVER taught): mcm(a, b) * mcd(a, b) == a * b
        lg_pairs = [(rng.randint(6, 40), rng.randint(6, 40)) for _ in range(n_cases)]
        p_lcm = generate(model, [mcm_prompt(a, b) for a, b in lg_pairs], device, max_new=180)
        p_gcd = generate(model, [[GCD_CMD] + digits_of(a) + [SEP] + digits_of(b) + [EQ] for a, b in lg_pairs], device, max_new=120)
        lg_ok = 0
        for (a, b), pl, pg in zip(lg_pairs, p_lcm, p_gcd):
            vl = parse_digits(extract_final(pl) or [])
            vg = parse_digits(extract_final(pg) or [])
            if vl == math.lcm(a, b) and vg == math.gcd(a, b) and vl * vg == a * b:
                lg_ok += 1
        out["lcm_gcd_product_law"] = dict(acc=lg_ok / n_cases, correct=lg_ok, total=n_cases)

        # 18b. Factorization Soundness + Primality Self-Consistency (chained fattorizza -> primo!):
        # Product of predicted factors == n AND model itself classifies every distinct factor as `primo == si`!
        fp_ns = [rng.randint(12, 145) for _ in range(n_cases)]
        p_fac = generate(model, [fattorizza_prompt(n) for n in fp_ns], device, max_new=160)
        uniq_factors: dict[int, int] = {}
        parsed_facs: list[list[int] | None] = []
        for n, pf in zip(fp_ns, p_fac):
            fin = extract_final(pf)
            if not fin:
                parsed_facs.append(None)
                continue
            parts: list[list[int]] = [[]]
            for tk in fin:
                if tk == STAR:
                    parts.append([])
                else:
                    parts[-1].append(tk)
            vals = [parse_digits(pt) for pt in parts]
            if any(v is None or v < 2 for v in vals):
                parsed_facs.append(None)
                continue
            iv = [int(v) for v in vals]  # type: ignore[arg-type]
            parsed_facs.append(iv)
            for v in iv:
                uniq_factors[v] = v
        uf_list = sorted(uniq_factors.keys())
        p_pr = generate(model, [primo_prompt(v) for v in uf_list], device, max_new=120) if uf_list else []
        prime_ok_map = {v: (extract_final(pp) == [YES]) for v, pp in zip(uf_list, p_pr)}
        fp_ok = 0
        for n, iv in zip(fp_ns, parsed_facs):
            if iv is not None:
                prod = 1
                for v in iv:
                    prod *= v
                if prod == n and all(prime_ok_map.get(v, False) for v in iv):
                    fp_ok += 1
        out["factor_product_and_prime_law"] = dict(acc=fp_ok / n_cases, correct=fp_ok, total=n_cases)

        # 18c. 3-Command Cross-Domain Equivalence (`espandi` -> `valuta` == `calcola`):
        # Expand k*(a*x + b) -> E, feed `valuta E ; x ~ v` back into the model, compare with `calcola k * (a*v + b)`!
        ev_cases = [(rng.randint(2, 7), rng.randint(2, 6), rng.randint(1, 15), rng.randint(2, 12)) for _ in range(n_cases)]
        p_exp = generate(model, [espandi_prompt([(k, a, "+", b, False, "ax")]) for k, a, b, _ in ev_cases], device, max_new=130)
        q_val, q_cal, ev_idx = [], [], []
        for i, ((k, a, b, v), pe) in enumerate(zip(ev_cases, p_exp)):
            fe = extract_final(pe)
            if fe and VAR_X in fe:
                ev_idx.append(i)
                q_val.append([EVAL_CMD] + fe + [SEMI, VAR_X, SAME] + digits_of(v) + [EQ])
                q_cal.append(calcola_prompt(("*", k, ("+", ("*", a, v), b)), minimal_parens=True))
        p_val = generate(model, q_val, device, max_new=110) if q_val else []
        p_cal = generate(model, q_cal, device, max_new=120) if q_cal else []
        ev_ok = 0
        for idx, pv, pc in zip(ev_idx, p_val, p_cal):
            k, a, b, v = ev_cases[idx]
            exp_t = digits_of(k * (a * v + b))
            if extract_final(pv) == extract_final(pc) == exp_t:
                ev_ok += 1
        out["expand_eval_equivalence"] = dict(acc=ev_ok / n_cases, correct=ev_ok, total=n_cases)

        # 18d. Algebra <-> FOL Coherence (chained `risolvi` -> `quantifica esiste`):
        # Solve a*x + b = c -> x0, build set S containing x0 + distractors, ask `quantifica esiste S ; a*x + b ~ c` -> `si , x0`!
        fa_cases = []
        for _ in range(n_cases):
            a = rng.randint(2, 5)
            x0 = rng.randint(4, 24)
            b = rng.randint(1, 12)
            c = a * x0 + b
            distr = [v for v in rng.sample(range(1, 30), 6) if v != x0][:4]
            s_el = sorted(distr + [x0])
            fa_cases.append((a, b, c, x0, s_el))
        p_rs = generate(model, [risolvi_prompt(a, "+", b, c) for a, b, c, _, _ in fa_cases], device, max_new=110)
        q_qf, fa_idx = [], []
        for i, ((a, b, c, x0, s_el), pr) in enumerate(zip(fa_cases, p_rs)):
            xh = parse_digits(extract_final(pr) or [])
            if xh == x0:
                fa_idx.append(i)
                q_qf.append(quantifica_prompt("esiste", s_el, ("alg", a, "+", b, "~", c)))
        p_qf = generate(model, q_qf, device, max_new=180) if q_qf else []
        fa_ok = sum(extract_final(pq) == ([YES, SEP] + digits_of(fa_cases[idx][3])) for idx, pq in zip(fa_idx, p_qf))
        out["fol_algebra_solve_coherence"] = dict(acc=fa_ok / n_cases, correct=fa_ok, total=n_cases)

        # 18e. SMT Order Trichotomy & Mutual Exclusion (NEVER taught!):
        # `(a+0 < b) o (a+0 ~ b) o (a+0 > b) == vero` AND `(a+0 < b) e (a+0 > b) == falso`
        sm_qs = []
        for _ in range(n_cases):
            u, v, rhs = rng.randint(1, 20), rng.randint(1, 15), rng.randint(5, 35)
            at_lt = (u, "+", v, "<", rhs)
            at_eq = (u, "+", v, "~", rhs)
            at_gt = (u, "+", v, ">", rhs)
            tr_tri = ("o", ("o", at_lt, at_eq), at_gt)
            tr_exc = ("e", at_lt, at_gt)
            sm_qs.extend((logica_smt_prompt(tr_tri), logica_smt_prompt(tr_exc)))
        p_sm = generate(model, sm_qs, device, max_new=180)
        sm_ok = sum(extract_final(p1) == [TRUE] and extract_final(p2) == [FALSE]
                    for p1, p2 in zip(p_sm[0::2], p_sm[1::2]))
        out["smt_trichotomy_law"] = dict(acc=sm_ok / n_cases, correct=sm_ok, total=n_cases)

        # 18f. 2nd-Degree Symbolic Round-Trip Law (NEVER taught!):
        # `espandi (x - r1) * (x - r2) -> P(x)` then feed P(x) directly to `risolvi P(x) = 0` -> MUST return `r1 , r2`!
        from neurosleep.tasks_compositional import espandi_binom_prompt
        qr_pairs = []
        for _ in range(n_cases):
            r1 = rng.randint(-9, 7)
            r2 = rng.randint(r1 + 1, 12)
            if r1 == 0:
                r1 = -2
            if r2 == 0:
                r2 = 3
            if r1 > r2:
                r1, r2 = r2, r1
            qr_pairs.append((r1, r2))
        q_ex2 = [
            espandi_binom_prompt(1, "-" if r1 > 0 else "+", abs(r1), 1, "-" if r2 > 0 else "+", abs(r2))
            for r1, r2 in qr_pairs
        ]
        p_ex2 = generate(model, q_ex2, device, max_new=150)
        q_rq2, qr_idx = [], []
        for i, pe in enumerate(p_ex2):
            fe = extract_final(pe)
            if fe and VAR_X in fe:
                qr_idx.append(i)
                q_rq2.append([SOLVE_CMD] + fe + [SAME, 0, EQ])
        p_rq2 = generate(model, q_rq2, device, max_new=220) if q_rq2 else []
        qr_ok = 0
        for idx, ps in zip(qr_idx, p_rq2):
            r1, r2 = qr_pairs[idx]
            exp_roots = signed_digits_of(r1) + [SEP] + signed_digits_of(r2)
            if extract_final(ps) == exp_roots:
                qr_ok += 1
        out["quadratic_expand_solve_law"] = dict(acc=qr_ok / n_cases, correct=qr_ok, total=n_cases)

        # 18g. Cross-Representation Rational Law (`decimale` <-> `frazione`, NEVER taught!):
        # Exact terminating rationals added/subtracted in BOTH decimal and fraction domains must agree!
        from fractions import Fraction
        from neurosleep.tasks_advanced import decimale_prompt, frazione_op_prompt
        dyadic_pool = (
            (1, 2, 5, 1), (1, 4, 25, 2), (3, 4, 75, 2),
            (1, 5, 2, 1), (2, 5, 4, 1), (3, 5, 6, 1), (4, 5, 8, 1),
            (1, 10, 1, 1), (3, 10, 3, 1), (7, 10, 7, 1), (9, 10, 9, 1),
        )
        df_cases = []
        for i in range(n_cases):
            n1, d1, v1, s1 = rng.choice(dyadic_pool)
            n2, d2, v2, s2 = rng.choice(dyadic_pool)
            k1, k2 = rng.randint(0, 4), rng.randint(0, 4)
            f1 = Fraction(k1 * d1 + n1, d1)
            f2 = Fraction(k2 * d2 + n2, d2)
            a_int = k1 * (10 ** s1) + v1
            b_int = k2 * (10 ** s2) + v2
            op_df = "+" if (i % 2 == 0 or f1 < f2) else "-"
            df_cases.append((a_int, s1, b_int, s2, f1, f2, op_df))
        q_dec = [decimale_prompt(ai, s1, op, bi, s2) for ai, s1, bi, s2, _, _, op in df_cases]
        q_frc = [frazione_op_prompt(f1.numerator, f1.denominator, op, f2.numerator, f2.denominator)
                 for _, _, _, _, f1, f2, op in df_cases]
        p_dec = generate(model, q_dec, device, max_new=130)
        p_frc = generate(model, q_frc, device, max_new=180)
        df_ok = 0
        for (_, _, _, _, f1, f2, op), pd, pf in zip(df_cases, p_dec, p_frc):
            fd, ff = extract_final(pd), extract_final(pf)
            if not fd or not ff:
                continue
            try:
                dec_s = decode_tokens(fd + [END], show_work=False).replace(" ", "")
                frc_s = decode_tokens(ff + [END], show_work=False).replace(" ", "")
                v_dec = Fraction(dec_s)
                v_frc = Fraction(frc_s)
                true_f = (f1 + f2) if op == "+" else (f1 - f2)
                if v_dec == v_frc == true_f:
                    df_ok += 1
            except (ValueError, ZeroDivisionError):
                pass
        out["decimal_fraction_equivalence"] = dict(acc=df_ok / n_cases, correct=df_ok, total=n_cases)

    return out


# ---------------------------------------------------------------------------
# Mechanistic internal representation probes
# ---------------------------------------------------------------------------

@torch.no_grad()
def hidden_states_at_eq(model: MathNet, questions: list[list[int]],
                        device: str | torch.device) -> torch.Tensor:
    """Return per-layer hidden states at the trailing '=' token: shape (N, layers, width)."""
    was_training = model.training
    model.eval()
    out: list[torch.Tensor | None] = [None] * len(questions)
    for q_len, idxs in group_by_length(questions, chunk=64):
        x = torch.tensor([questions[i] for i in idxs], dtype=torch.long, device=device)
        pfx = torch.full((len(idxs),), q_len, dtype=torch.long, device=device)
        _, layers = model(x, prefix_lens=pfx, states=True)
        for j, orig_i in enumerate(idxs):
            out[orig_i] = torch.stack([h[j, -1].float() for h in layers])
    model.train(was_training)
    return torch.stack(out)  # type: ignore[arg-type]


def _ridge(h: torch.Tensor, y: torch.Tensor, lam: float = 1e-1) -> torch.Tensor:
    h = torch.nan_to_num(h.float(), nan=0.0, posinf=0.0, neginf=0.0)
    h_aug = torch.cat([h, torch.ones(len(h), 1, device=h.device, dtype=torch.float32)], dim=1)
    eye = torch.eye(h_aug.shape[1], device=h.device, dtype=torch.float32)
    eye[-1, -1] = 1e-4  # tiny intercept ridge prevents numerical singularity on collinear layers
    A = h_aug.T @ h_aug + lam * eye
    b = h_aug.T @ y.float()
    try:
        return torch.linalg.solve(A, b)
    except RuntimeError:
        return torch.linalg.lstsq(A, b.unsqueeze(-1)).solution.squeeze(-1)


def _r2(w: torch.Tensor, h: torch.Tensor, y: torch.Tensor) -> float:
    pred = torch.cat([h, torch.ones(len(h), 1, device=h.device)], dim=1) @ w
    denom = ((y - y.mean()) ** 2).sum().clamp_min(1e-8)
    return float(1.0 - ((pred - y) ** 2).sum() / denom)


def evaluate_probes(model: MathNet, cfg: TaskConfig, device: str | torch.device) -> dict[str, Any]:
    """Measure internal conceptual alignment:
    1. Same-operator cross-modal probe: `successivo ●...● =` vs `successivo n =` (pure modality alignment)
    2. Cross-command probe: `conta ●...● =` vs `mostra n =` (direct continuity with numero.py)
    3. Emergent operator alignment: cosine similarity of `successivo n`, `aggiungi unita n`, `somma n 1`
    """
    ns = list(range(0, cfg.max_count + 1))
    y = torch.tensor(ns, dtype=torch.float32, device=device)
    even = (y.long() % 2 == 0)
    odd = ~even

    # 1. Same-operator, same-format (CMP against anchor 10): pure modality alignment without output-format confound
    h_cmp_obj = hidden_states_at_eq(model, [[CMP] + [OBJ] * n + [SEP, 1, 0, EQ] for n in ns], device)
    h_cmp_dig = hidden_states_at_eq(model, [[CMP] + digits_of(n) + [SEP, 1, 0, EQ] for n in ns], device)

    # 2. Cross-command (COUNT vs SHOW, direct continuity with numero.py)
    h_cnt = hidden_states_at_eq(model, [[COUNT] + [OBJ] * n + [EQ] for n in ns], device)
    h_shw = hidden_states_at_eq(model, [[SHOW] + digits_of(n) + [EQ] for n in ns], device)

    same_op: dict[str, dict[str, float]] = {}
    cross_cmd: dict[str, dict[str, float]] = {}
    for lyr in range(h_cmp_obj.shape[1]):
        ro, rd = h_cmp_obj[:, lyr], h_cmp_dig[:, lyr]
        same_op[f"L{lyr+1}"] = dict(
            obj=_r2(_ridge(ro[even], y[even]), ro[odd], y[odd]),
            dig=_r2(_ridge(rd[even], y[even]), rd[odd], y[odd]),
            obj_to_dig=_r2(_ridge(ro[even], y[even]), rd[odd], y[odd]),
            dig_to_obj=_r2(_ridge(rd[even], y[even]), ro[odd], y[odd]),
        )
        rc, rs = h_cnt[:, lyr], h_shw[:, lyr]
        cross_cmd[f"L{lyr+1}"] = dict(
            obj=_r2(_ridge(rc[even], y[even]), rc[odd], y[odd]),
            dig=_r2(_ridge(rs[even], y[even]), rs[odd], y[odd]),
            obj_to_dig=_r2(_ridge(rc[even], y[even]), rs[odd], y[odd]),
            dig_to_obj=_r2(_ridge(rs[even], y[even]), rc[odd], y[odd]),
        )

    # 3. Emergent operator alignment on unseen 3-digit numbers
    test_nums = [n for n in range(100, 350) if number_split(n) == "test"][:32]
    h_succ = hidden_states_at_eq(model, [[NEXT] + digits_of(n) + [EQ] for n in test_nums], device)
    h_add1 = hidden_states_at_eq(model, [[ADD_PLACE, ROLE_IDS[0]] + digits_of(n) + [EQ] for n in test_nums], device)
    h_sum1 = hidden_states_at_eq(model, [[SUM] + digits_of(n) + [SEP, 1, EQ] for n in test_nums], device)
    h_add10 = hidden_states_at_eq(model, [[ADD_PLACE, ROLE_IDS[1]] + digits_of(n) + [EQ] for n in test_nums], device)

    # Last layer cosine similarities (control: unrelated operation +10)
    last_s, last_a1, last_sm1, last_a10 = h_succ[:, -1], h_add1[:, -1], h_sum1[:, -1], h_add10[:, -1]
    op_align = dict(
        cos_succ_add1=float(F.cosine_similarity(last_s, last_a1).mean()),
        cos_succ_sum1=float(F.cosine_similarity(last_s, last_sm1).mean()),
        cos_add1_sum1=float(F.cosine_similarity(last_a1, last_sm1).mean()),
        cos_control_succ_add10=float(F.cosine_similarity(last_s, last_a10).mean()),
    )

    best_same_op = max(v["obj_to_dig"] for v in same_op.values())
    best_cross_cmd = max(v["obj_to_dig"] for v in cross_cmd.values())
    return dict(
        best_same_op_obj_to_dig_r2=best_same_op,
        best_cross_cmd_obj_to_dig_r2=best_cross_cmd,
        same_operator=same_op,
        cross_command=cross_cmd,
        operator_alignment=op_align,
    )


def evaluate_base8(model: MathNet, cfg: TaskConfig, device: str | torch.device,
                   n_cases: int = 48, seed: int = 4004) -> dict[str, Any]:
    """Evaluate Base-8 addition and successor (seen 1-2 digits and OOD 3-4 digits)."""
    rng = random.Random(seed)
    out: dict[str, Any] = {}
    for wa, wb in ((2, 2), (3, 3), (4, 4)):
        pairs = [(sample_number(rng, wa, wa, split=None, base=8),
                  sample_number(rng, wb, wb, split=None, base=8)) for _ in range(n_cases)]
        qs = [[BASE8, SUM] + digits_of(a, 8) + [SEP] + digits_of(b, 8) + [EQ] for a, b in pairs]
        preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
        ok = sum(extract_final(p) == digits_of(a + b, 8) for (a, b), p in zip(pairs, preds))
        out[f"base8_somma_{wa}+{wb}"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)
    for w in (2, 3, 4, 6):
        nums = [sample_number(rng, w, w, split=None, base=8) for _ in range(n_cases)]
        qs = [[BASE8, NEXT] + digits_of(n, 8) + [EQ] for n in nums]
        preds = generate(model, qs, device, max_new=_dynamic_budget(qs, cfg.mode, extra=24))
        ok = sum(extract_final(p) == digits_of(n + 1, 8) for n, p in zip(nums, preds))
        out[f"base8_next_{w}d"] = dict(acc=ok / n_cases, correct=ok, total=n_cases)
    return out


def full_exam(model: MathNet, cfg: TaskConfig, device: str | torch.device,
              n_seen: int = 32, n_ood: int = 32) -> dict[str, Any]:
    """Run the complete NeuroSleep understanding & extreme-OOD (up to 20-digit) exam."""
    import time as _time
    _t0 = _time.perf_counter()
    seen = evaluate_task_suite(model, cfg, device, n_per_task=n_seen)
    if n_seen >= 8:
        _sm = sum(v["acc"] for v in seen.values()) / len(seen)
        print(f"  [exam] seen ({len(seen)} tasks, n={n_seen}): mean={_sm:.4f} ({_time.perf_counter()-_t0:.0f}s)", flush=True)
    ood = evaluate_length_generalization(model, cfg, device, n_cases=n_ood)
    if n_seen >= 8:
        print(f"  [exam] ood ({len(ood)} suites, n={n_ood}) done ({_time.perf_counter()-_t0:.0f}s)", flush=True)
    laws = evaluate_algebraic_laws(model, cfg, device, n_cases=n_ood)
    if n_seen >= 8:
        _lm = sum(v["acc"] for v in laws.values()) / len(laws)
        print(f"  [exam] laws ({len(laws)} laws, n={n_ood}): mean={_lm:.4f} ({_time.perf_counter()-_t0:.0f}s)", flush=True)
    probes = evaluate_probes(model, cfg, device)

    seen_mean = sum(v["acc"] for v in seen.values()) / len(seen)
    d = cfg.max_digits
    pv_widths = (max(cfg.place_digits + 2, 8), 12, 20)
    ood_pv_keys = [f"{t}_{w}d" for t in ("cifra", "valore") for w in pv_widths]

    summary = dict(
        seen_mean=seen_mean,
        somma_seen_max_both=ood[f"somma_{d}+{d}"]["both_acc"],
        somma_ood_p1_both=ood[f"somma_{d+1}+{d+1}"]["both_acc"],
        somma_8d_both=ood["somma_8+8"]["both_acc"],
        somma_12d_both=ood["somma_12+12"]["both_acc"],
        somma_16d_both=ood["somma_16+16"]["both_acc"],
        somma_20d_both=ood["somma_20+20"]["both_acc"],
        somma_20_7_both=ood["somma_20+7"]["both_acc"],
        next_20d=ood["next_20d"]["acc"],
        prev_20d=ood["prev_20d"]["acc"],
        aggiungi_20d=ood["aggiungi_20d"]["acc"],
        pv_20d=(ood["cifra_20d"]["acc"] + ood["valore_20d"]["acc"]) / 2.0,
        ood_pv_mean=sum(ood[k]["acc"] for k in ood_pv_keys) / len(ood_pv_keys),
        cmp_20d=ood["cmp_digits_20d"]["acc"],
        count_21_40=ood[f"count_{cfg.max_count+1}_{2*cfg.max_count}"]["acc"],
        count_41_60=ood[f"count_{2*cfg.max_count+1}_{3*cfg.max_count}"]["acc"],
        show_21_40=ood[f"show_{cfg.max_count+1}_{2*cfg.max_count}"]["acc"],
        laws_mean=sum(v["acc"] for v in laws.values()) / len(laws),
        probe_same_op_r2=probes["best_same_op_obj_to_dig_r2"],
        probe_cross_cmd_r2=probes["best_cross_cmd_obj_to_dig_r2"],
        cos_succ_add1=probes["operator_alignment"]["cos_succ_add1"],
        cos_succ_sum1=probes["operator_alignment"]["cos_succ_sum1"],
    )
    if cfg.include_step4 or cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        summary.update(
            sottrai_seen_max_both=ood[f"sottrai_{d}-{d}"]["both_acc"],
            sottrai_8d_both=ood["sottrai_8-8"]["both_acc"],
            sottrai_12d_both=ood["sottrai_12-12"]["both_acc"],
            sottrai_16d_both=ood["sottrai_16-16"]["both_acc"],
            sottrai_20d_both=ood["sottrai_20-20"]["both_acc"],
            sottrai_20_7_both=ood["sottrai_20-7"]["both_acc"],
            cmp_signed_12d=ood["cmp_signed_12d"]["acc"],
            cmp_signed_20d=ood["cmp_signed_20d"]["acc"],
        )
    if cfg.include_step5 or cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        summary.update(
            mul_7x1=ood["moltiplica_7x1"]["acc"],
            mul_8x1=ood["moltiplica_8x1"]["acc"],
            mul_12x1=ood["moltiplica_12x1"]["acc"],
            mul_16x1=ood["moltiplica_16x1"]["acc"],
            mul_20x1=ood["moltiplica_20x1"]["acc"],
            mul_4x2=ood["moltiplica_4x2"]["acc"],
            mul_6x2=ood["moltiplica_6x2"]["acc"],
            mul_8x2=ood["moltiplica_8x2"]["acc"],
            mul_3x3=ood["moltiplica_3x3"]["acc"],
            mul_4x3=ood["moltiplica_4x3"]["acc"],
            mul_4x4=ood["moltiplica_4x4"]["acc"],
        )
    if cfg.include_step6 or cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        summary.update(
            div_7_1=ood["dividi_7/1"]["acc"],
            div_8_1=ood["dividi_8/1"]["acc"],
            div_12_1=ood["dividi_12/1"]["acc"],
            div_16_1=ood["dividi_16/1"]["acc"],
            div_20_1=ood["dividi_20/1"]["acc"],
            div_4_2=ood["dividi_4/2"]["acc"],
            div_6_2=ood["dividi_6/2"]["acc"],
            div_8_2=ood["dividi_8/2"]["acc"],
        )
    if cfg.include_step7 or cfg.include_step8 or cfg.include_step9:
        summary.update(
            logic_5_6=ood["logica_5_6"]["acc"],
            logic_7_9=ood["logica_7_9"]["acc"],
            logic_7_9_trace=ood["logica_7_9"]["full_trace_acc"],
            logic_adv_sens1=ood["logica_adv_sens1_6_10"]["acc"],
            logic_adv_sens1_trace=ood["logica_adv_sens1_6_10"]["full_trace_acc"],
            member_12_20=ood["appartiene_12_20"]["acc"],
            card_21_32=ood["cardinalita_21_32"]["acc"],
            union_8_12=ood["unione_8_12"]["acc"],
            inter_8_12=ood["intersezione_8_12"]["acc"],
            diff_8_12=ood["differenza_8_12"]["acc"],
            subset_8_12=ood["sottoinsieme_8_12"]["acc"],
        )
    if cfg.include_step8 or cfg.include_step9:
        summary.update(
            valuta_6_8d=ood["valuta_6_8d"]["acc"],
            risolvi_6_8d=ood["risolvi_6_8d"]["acc"],
            risolvi_2sided_ood=ood["risolvi_2sided_ood"]["acc"],
            deduci_6_8=ood["deduci_6_8"]["acc"],
            deduci_9_10=ood["deduci_9_10"]["acc"],
            deduci_horn_ood=ood["deduci_horn_ood"]["acc"],
            deduci_horn_trace=ood["deduci_horn_ood"]["full_trace_acc"],
        )
    if cfg.include_step9 or cfg.include_step11 or cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        summary.update(
            ordina_7_10=ood["ordina_7_10"]["acc"],
            mcd_3d_ood=ood["mcd_3d_ood"]["acc"],
        )
    if cfg.include_step11 or cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        summary.update(
            decimale_5_6d_ood=ood["decimale_5_6d_ood"]["acc"],
            frazione_ood=ood["frazione_ood"]["acc"],
            radice_ood=ood["radice_2500_9999_ood"]["acc"],
            modulo_6_8d_ood=ood["modulo_6_8d_ood"]["acc"],
        )
    if cfg.include_step12 or cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        summary.update(
            calcola_5_7_ood=ood["calcola_5_7_ops_ood"]["acc"],
            calcola_5_7_trace=ood["calcola_5_7_ops_ood"]["full_trace_acc"],
            disequazione_ood=ood["disequazione_4_5d_ood"]["acc"],
            sistema_ood=ood["sistema_ood"]["acc"],
        )
    if cfg.include_step13 or cfg.include_step14 or cfg.include_step15:
        summary.update(
            deduci_mt_6_8_ood=ood["deduci_mt_6_8_ood"]["acc"],
            deduci_mt_trace=ood["deduci_mt_6_8_ood"]["full_trace_acc"],
            soddisfa_4v_ood=ood["soddisfa_4v_ood"]["acc"],
            tautologia_3v_ood=ood["tautologia_3v_ood"]["acc"],
        )
    if cfg.include_step14 or cfg.include_step15:
        summary.update(
            quantifica_8_14_ood=ood["quantifica_8_14_ood"]["acc"],
            filtra_8_14_ood=ood["filtra_8_14_ood"]["acc"],
            sillogismo_6_8_ood=ood["sillogismo_6_8_ood"]["acc"],
            sillogismo_6_8_trace=ood["sillogismo_6_8_ood"]["full_trace_acc"],
        )
    if cfg.include_step15:
        summary.update(
            espandi_semplifica_ood=ood["espandi_semplifica_ood"]["acc"],
            risolvi_parens_ood=ood["risolvi_parens_ood"]["acc"],
            logica_smt_flip_ood=ood["logica_smt_flip_ood"]["acc"],
            stat_7_9_ood=ood["stat_7_9_ood"]["acc"],
            primo_fattorizza_ood=ood["primo_fattorizza_ood"]["acc"],
            mcm_41_99_ood=ood["mcm_41_99_ood"]["acc"],
            sequenza_ood=ood["sequenza_ood"]["acc"],
            quadratica_ood=ood["quadratica_ood"]["acc"],
            sat_taut_flip_ood=ood["sat_taut_flip_ood"]["acc"],
            deduci_sillogismo_distractor_ood=ood["deduci_sillogismo_distractor_ood"]["acc"],
        )
    return dict(summary=summary, seen=seen, ood=ood, laws=laws, probes=probes)
