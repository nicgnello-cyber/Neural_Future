"""NeuroSleep v11 — Compositional Relational Graph & AST Reasoning Compiler (ZERO Static Micro-Families!).

Generates infinite compositional training & held-out evaluation instances that directly teach
the 100% Token-Free Relational Core how to **put facts in relation**:
  1. **Multi-Entity Attribute Binding & Selective Transfer** (e.g. `3 pugni a Marco, 2 a Matteo -> Marco: 3`,
     multi-entity world state with transfers, distractors, and entity-specific queries!).
  2. **Multi-Hop Transitivity & Comparative Ordering** (`A ∈ B, B ∈ C -> A ∈ C`; `A > B > C > D` asymmetric orderings).
  3. **Causal Graphs & Counterfactual Interventions** (`A -> B -> C`, intervention `blocca B` breaks `C`).
  4. **Compositional Natural-Language Math + Tool Protocol (`<TOOL>...</TOOL><OBS>...</OBS>`)**:
     - Italian written numbers (`zero..mille`: `due meno due`, `tre piu tre`, `venti diviso quattro`)
     - Implicit lexical quantifiers (`entrambi`, `ciascuno`, `tutti e tre`, `il doppio`, `la metà`, `il triplo`)
     - Decimals (`3,2 * 2`, `3.2 * 2` -> `<TOOL> decimale 3.2 * 2 = </TOOL>`)
     - Compound powers/fractions (`2**4 / 9**2` -> `<TOOL> calcola 2 ^ 4 / 9 ^ 2 </TOOL>`)
     - Identities & impossible equations (`x^2 = x**2 -> identita`, `x = x + 1 -> nessuna`)
     - Multi-step chained tool calls (`<TOOL> ... </TOOL><OBS> ... </OBS><TOOL> ... </TOOL><OBS> ... </OBS>`)
  5. **Contrastive Negated Instructions & Pragmatic Constraints** (`risolvi 2+2` vs `non risolvere 2+2`,
     `evita di calcolare`, `non dirmi quanto fa` -> obeys negative constraint cleanly!).
  6. **Epistemic Honesty & Ill-Posed / Underdetermined Queries** (`3*pugno+2*cavolacci=tripoli`,
     unknown entities, keyboard mashes, incomplete binary operations `modulo di 43` -> calibrated `<ABSTAIN>`!).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

# Rich open-ended pools (train/test entity split enforced via split="train"|"test"!)
_NAMES_TRAIN = (
    "Marco", "Matteo", "Luca", "Giulia", "Elena", "Sara", "Paolo", "Chiara",
    "Davide", "Anna", "Simone", "Marta", "Giorgio", "Irene", "Andrea", "Sofia",
    "Lorenzo", "Alice", "Tommaso", "Beatrice", "Riccardo", "Nadia", "Filippo", "Valeria",
)
_NAMES_TEST = (
    "Edoardo", "Camilla", "Giacomo", "Viola", "Niccolò", "Greta", "Samuele", "Noemi",
)
_ITEMS_TRAIN = (
    "biglie", "monete", "euro", "libri", "mele", "penne", "carte", "punti",
    "scatole", "quaderni", "fiori", "biscotti", "chiavi", "gettoni", "figurine", "pugni",
)
_ITEMS_TEST = (
    "gemme", "tessere", "bottiglie", "matite", "cioccolatini", "foglie",
)
_PLACES_TRAIN = (
    "cucina", "camera", "salotto", "giardino", "studio", "ufficio", "biblioteca",
    "stazione", "piazza", "negozio", "parco", "cantina", "terrazzo", "corridoio",
)
_PLACES_TEST = (
    "soffitta", "palestra", "museo", "aeroporto", "porto", "teatro",
)
_UNKNOWN_TOPICS = (
    "klyzorn", "jujutsu kaisen", "zarnovak", "vortexia", "miraldo 77", "quorix",
    "xenthor", "blavik", "trelonix", "drakemor", "sylvoria", "kramelion",
)

_UNITS = (
    "zero", "uno", "due", "tre", "quattro", "cinque", "sei", "sette", "otto", "nove",
    "dieci", "undici", "dodici", "tredici", "quattordici", "quindici", "sedici",
    "diciassette", "diciotto", "diciannove",
)
_TENS = {
    20: "venti", 30: "trenta", 40: "quaranta", 50: "cinquanta",
    60: "sessanta", 70: "settanta", 80: "ottanta", 90: "novanta",
}


def int_to_italian_words(n: int) -> str:
    """Convert `0 <= n <= 999` into natural Italian words (`23 -> ventitre`, `105 -> centocinque`)."""
    if n < 0:
        return "meno " + int_to_italian_words(-n)
    if n < 20:
        return _UNITS[n]
    if n < 100:
        t = (n // 10) * 10
        u = n % 10
        if u == 0:
            return _TENS[t]
        base = _TENS[t][:-1] if u in (1, 8) else _TENS[t]
        return base + _UNITS[u]
    h = n // 100
    r = n % 100
    prefix = "cento" if h == 1 else _UNITS[h] + "cento"
    return prefix if r == 0 else prefix + int_to_italian_words(r)


@dataclass
class RelationalSampleV11:
    family: str
    prompt: str
    response: str
    answerable: bool = True  # Ground-truth label for calibrated `epistemic_head`!


def _pools(split: str) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    if split == "test":
        return _NAMES_TEST, _ITEMS_TEST, _PLACES_TEST
    return _NAMES_TRAIN, _ITEMS_TRAIN, _PLACES_TRAIN


def sample_entity_binding(rng: random.Random, split: str = "train") -> RelationalSampleV11:
    """Multi-entity attribute binding with distractors & zero unnecessary arithmetic!
    Directly solves `"3 pugni in faccia a Marco, 2 a Matteo. Quanti pugni ha preso Marco? -> 3"`.
    """
    names, items, places = _pools(split)
    k = rng.randint(2, 4)
    chosen = rng.sample(names, k)
    item = rng.choice(items)
    vals = [rng.randint(1, 95) for _ in range(k)]
    target_i = rng.randrange(k)
    target_name = chosen[target_i]
    target_val = vals[target_i]

    style = rng.choice(["direct_list", "action_target", "transfer_state", "place_binding"])
    if style == "direct_list":
        parts = [f"{n} ha {v} {item}" for n, v in zip(chosen, vals)]
        prompt = ", ".join(parts) + f". Quanti {item} ha {target_name}?"
        resp = f"{target_name} ha {target_val} {item}."
    elif style == "action_target":
        verb = rng.choice(["riceve", "prende", "trova", "raccoglie"])
        first = f"{vals[0]} {item} a {chosen[0]}"
        rest = ", ".join(f"{v} a {n}" for n, v in zip(chosen[1:], vals[1:]))
        prompt = f"{first}, {rest}. Quanti {item} {verb} {target_name}?"
        resp = f"{target_name} ne {verb} {target_val}."
    elif style == "transfer_state":
        p1, p2 = rng.sample(places, 2)
        obj = rng.choice(items)
        a, b = chosen[0], chosen[1]
        if rng.random() < 0.5:
            prompt = f"{a} porta {obj} in {p1}. Poi {a} posa {obj} in {p1} e va in {p2}. Dove si trova {obj}?"
            resp = f"{obj.capitalize()} si trova in {p1}, perché {a} lo ha lasciato lì prima di andare in {p2}."
        else:
            prompt = f"{a} e {b} sono in {p1}. {a} dà {obj} a {b}. {a} resta in {p1}, mentre {b} va in {p2}. Dove si trova {obj}?"
            resp = f"{obj.capitalize()} si trova in {p2}, perché lo ha portato {b}."
    else:
        pls = rng.sample(places, k)
        facts = [f"{n} si trova in {pl}" for n, pl in zip(chosen, pls)]
        rng.shuffle(facts)
        prompt = ". ".join(facts) + f". Dove si trova {target_name}?"
        resp = f"{target_name} si trova in {pls[target_i]}."
    return RelationalSampleV11("entity_binding", prompt, resp, answerable=True)


def sample_transitivity_and_order(rng: random.Random, split: str = "train") -> RelationalSampleV11:
    """Multi-hop relational transitivity (`A > B > C`, `A ∈ B ∈ C`) and asymmetric comparison!"""
    names, _, places = _pools(split)
    if rng.random() < 0.5:
        k = rng.randint(3, 4)
        ns = rng.sample(names, k)
        attr_hi, attr_lo = rng.choice([
            ("più alto di", "più basso"),
            ("più veloce di", "più lento"),
            ("più vecchio di", "più giovane"),
            ("più ricco di", "meno ricco"),
        ])
        rels = [f"{ns[i]} è {attr_hi} {ns[i+1]}" for i in range(k - 1)]
        rng.shuffle(rels)
        if rng.random() < 0.5:
            i, j = 0, k - 1
            if rng.random() < 0.5:
                prompt = ". ".join(rels) + f". {ns[i]} è {attr_hi} {ns[j]}?"
                resp = f"Sì, per transitività {ns[i]} è {attr_hi} {ns[j]}."
            else:
                prompt = ". ".join(rels) + f". {ns[j]} è {attr_hi} {ns[i]}?"
                resp = f"No, al contrario {ns[i]} è {attr_hi} {ns[j]}."
        else:
            prompt = ". ".join(rels) + f". Chi è il {attr_lo}?"
            resp = f"Il {attr_lo} è {ns[-1]}."
        return RelationalSampleV11("transitivity_order", prompt, resp, answerable=True)

    # Hierarchical containment / syllogism
    chains = [
        ("falchi", "rapaci", "uccelli", "pesci"),
        ("pini", "conifere", "piante", "funghi"),
        ("violini", "strumenti ad arco", "strumenti musicali", "elettrodomestici"),
        ("delfini", "cetacei", "mammiferi", "rettili"),
        ("quadrati", "rettangoli", "poligoni", "cerchi"),
        ("rubini", "gemme", "minerali", "liquidi"),
    ]
    a, b, c, d = rng.choice(chains)
    if rng.random() < 0.5:
        prompt = f"Tutti i {a} sono {b}. Tutti i {b} sono {c}. Nessun {c} è tra i {d}. Qualche {a} può essere tra i {d}?"
        resp = f"No: poiché tutti i {a} sono {c} e nessun {c} è tra i {d}, nessun {a} può appartenere ai {d}."
    else:
        prompt = f"Tutti i {a} sono {b}. Tutti i {b} sono {c}. Quindi tutti i {a} sono {c}?"
        resp = f"Sì, per inclusione transitiva tutti i {a} sono anche {c}."
    return RelationalSampleV11("transitivity_hierarchy", prompt, resp, answerable=True)


def sample_causal_counterfactual(rng: random.Random) -> RelationalSampleV11:
    """Causal chains (`A -> B -> C`) with and without counterfactual blocking interventions."""
    chains = [
        ("il calore", "l'evaporazione dell'acqua", "la formazione di nuvole"),
        ("la pioggia intensa", "la piena del fiume", "l'allagamento della strada"),
        ("il guasto alla caldaia", "il raffreddamento dei termosifoni", "il freddo in casa"),
        ("la mancanza di luce", "il blocco della fotosintesi", "l'ingiallimento delle foglie"),
        ("il cortocircuito", "lo scatto del salvavita", "lo spegnimento delle luci"),
    ]
    a, b, c = rng.choice(chains)
    if rng.random() < 0.5:
        prompt = f"Se avviene {a}, si produce {b}. Se si produce {b}, ne segue {c}. Oggi avviene {a} senza interventi. Succede {c}?"
        resp = f"Sì: {a} innesca {b}, che a sua volta provoca {c}."
    else:
        prompt = f"Se avviene {a}, si produce {b}. Se si produce {b}, ne segue {c}. Avviene {a}, ma un intervento impedisce {b}. Succede {c}?"
        resp = f"No: bloccando il passaggio intermedio ({b}), si interrompe la catena causale verso {c}."
    return RelationalSampleV11("causal_counterfactual", prompt, resp, answerable=True)


def sample_compositional_math_tool(rng: random.Random, split: str = "train") -> RelationalSampleV11:
    """Rich natural-language math mapped to `<TOOL> cmd </TOOL><OBS> res </OBS>` protocol!
    Covers word-numbers (`due meno due`), implicit quantifiers (`entrambi 5`), decimals (`3,2*2`),
    compound powers/fractions (`2**4 / 9**2`), identities (`x^2=x**2`), and multi-step chains!
    """
    names, items, _ = _pools(split)
    mode = rng.choice([
        "word_numbers",
        "implicit_quantifier",
        "decimal_ops",
        "power_fraction",
        "identity_impossible",
        "first_person_ops",
        "multi_step_chain",
        "noop_distractor",
        "shopping_budget_multi",
        "distractor_subset_sum",
        "formal_algebra_prose",
        "physics_geometry_prose",
        "percentage_discount",
        "reversed_diff_prose",
    ])

    if mode == "word_numbers":
        a, b = rng.randint(0, 60), rng.randint(0, 60)
        op_w, cmd, res = rng.choice([
            (rng.choice(["più", "piu"]), "somma", str(a + b)),
            ("meno", "sottrai", str(a - b)),
            ("per", "moltiplica", str(a * b)),
        ])
        if cmd == "moltiplica":
            a, b = rng.randint(2, 20), rng.randint(2, 15)
            res = str(a * b)
        wa, wb = int_to_italian_words(a), int_to_italian_words(b)
        prompt = rng.choice([
            f"{wa} {op_w} {wb}",
            f"quanto fa {wa} {op_w} {wb}?",
            f"calcola {wa} {op_w} {wb}",
        ])
        resp = f"<TOOL> {cmd} {a} {b} </TOOL><OBS> {res} </OBS> Il risultato è {res}."
        return RelationalSampleV11("math_word_numbers", prompt, resp, answerable=True)

    if mode == "implicit_quantifier":
        n1, n2, n3 = rng.sample(names, 3)
        item = rng.choice(items)
        q = rng.choice(["entrambi", "tutti_e_tre", "doppio", "meta", "triplo"])
        if q == "entrambi":
            v = rng.randint(2, 80)
            v_txt = int_to_italian_words(v) if rng.random() < 0.25 else str(v)
            prompt = f"{n1} e {n2} hanno entrambi {v_txt} {item}. Quanti {item} ci sono in totale?"
            res = str(v + v)
            resp = f"<TOOL> somma {v} {v} </TOOL><OBS> {res} </OBS> Poiché entrambi hanno {v} {item}, in totale sono {res}."
        elif q == "tutti_e_tre":
            v = rng.randint(2, 50)
            prompt = f"{n1}, {n2} e {n3} hanno ciascuno {v} {item}. Quanti {item} hanno insieme?"
            res = str(3 * v)
            resp = f"<TOOL> moltiplica 3 {v} </TOOL><OBS> {res} </OBS> Essendo 3 persone con {v} {item} ciascuna, in totale sono {res}."
        elif q == "doppio":
            v = rng.randint(3, 150)
            prompt = f"{n1} ha {v} {item} e {n2} ne ha il doppio. Quanti {item} ha {n2}?"
            res = str(v * 2)
            resp = f"<TOOL> moltiplica {v} 2 </TOOL><OBS> {res} </OBS> Il doppio di {v} è {res}."
        elif q == "meta":
            half = rng.randint(2, 150)
            v = half * 2
            prompt = f"Ho {v} {item} e ne regalo la metà. Quanti {item} mi restano?"
            resp = f"<TOOL> dividi {v} 2 </TOOL><OBS> {half} </OBS> La metà di {v} è {half}, quindi restano {half} {item}."
        else:
            v = rng.randint(2, 90)
            prompt = f"Qual è il triplo di {v}?"
            res = str(v * 3)
            resp = f"<TOOL> moltiplica {v} 3 </TOOL><OBS> {res} </OBS> Il triplo di {v} è {res}."
        return RelationalSampleV11("math_implicit_quantifier", prompt, resp, answerable=True)

    if mode == "decimal_ops":
        a_int = rng.randint(1, 95)
        a_dec = rng.randint(1, 9)
        b_int = rng.randint(1, 45)
        b_dec = rng.randint(0, 9)
        a_str = f"{a_int}.{a_dec}"
        b_str = f"{b_int}.{b_dec}" if b_dec else str(b_int)
        op = rng.choice(["*", "+", "-"])
        from decimal import Decimal

        da, db = Decimal(a_str), Decimal(b_str)
        ans = da * db if op == "*" else (da + db if op == "+" else da - db)
        ans_str = format(ans.normalize(), "f")
        if "." in ans_str:
            ans_str = ans_str.rstrip("0").rstrip(".")
        disp_a = a_str.replace(".", ",") if rng.random() < 0.5 else a_str
        disp_b = b_str.replace(".", ",") if rng.random() < 0.5 else b_str
        prompt = rng.choice([f"{disp_a}{op}{disp_b}", f"quanto fa {disp_a} {op} {disp_b}?"])
        resp = f"<TOOL> decimale {a_str} {op} {b_str} = </TOOL><OBS> {ans_str} </OBS> Il risultato è {ans_str}."
        return RelationalSampleV11("math_decimals", prompt, resp, answerable=True)

    if mode == "power_fraction":
        b1, e1 = rng.randint(2, 8), rng.randint(2, 4)
        b2, e2 = rng.randint(2, 8), rng.randint(2, 3)
        fr = Fraction(b1 ** e1, b2 ** e2)
        res = str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator} / {fr.denominator}"
        sep = rng.choice(["**", "^"])
        prompt = f"{b1}{sep}{e1} / {b2}{sep}{e2}"
        resp = f"<TOOL> calcola {b1} ^ {e1} / {b2} ^ {e2} </TOOL><OBS> {res} </OBS> Il risultato è {res}."
        return RelationalSampleV11("math_power_fraction", prompt, resp, answerable=True)

    if mode == "identity_impossible":
        a = rng.choice([1, 2, 3, 4])
        if rng.random() < 0.5:
            lhs = f"{a}*x^2" if a > 1 else "x^2"
            rhs = f"{a}*x**2" if a > 1 else "x**2"
            cmd_side = f"{a} * x ^ 2" if a > 1 else "x ^ 2"
            prompt = f"{lhs}={rhs}"
            resp = (
                f"<TOOL> risolvi2 {cmd_side} = {cmd_side} </TOOL><OBS> identita </OBS> "
                "È un'identità: entrambi i membri sono identici, quindi è vera per ogni valore reale di x."
            )
        else:
            c = rng.randint(1, 9)
            prompt = f"risolvi x = x + {c}"
            resp = (
                f"<TOOL> risolvi x = x + {c} </TOOL><OBS> nessuna </OBS> "
                f"Equazione impossibile (si riduce a 0 = {c}): non esiste alcuna soluzione."
            )
        return RelationalSampleV11("math_identity_impossible", prompt, resp, answerable=True)

    if mode == "first_person_ops":
        item = rng.choice(items)
        a = rng.randint(10, 5000)
        b = rng.randint(5, 5000)
        if rng.random() < 0.5:
            verb = rng.choice(["guadagno", "ricevo", "trovo", "aggiungo"])
            prompt = f"Ho {a} {item}, ne {verb} {b}. Quanti {item} ho ora?"
            res = str(a + b)
            resp = f"<TOOL> somma {a} {b} </TOOL><OBS> {res} </OBS> Ora hai {res} {item}."
        else:
            verb = rng.choice(["perdo", "spendo", "regalo"])
            if rng.random() < 0.4:
                prompt = f"Ho perso {b} {item} dal mio patrimonio di {a}. Quanto mi è rimasto?"
            else:
                prompt = f"Ho {a} {item}, ne {verb} {b}. Quanti {item} ho ora?"
            res = str(a - b)
            resp = f"<TOOL> sottrai {a} {b} </TOOL><OBS> {res} </OBS> Ti rimangono {res} {item}."
        return RelationalSampleV11("math_first_person", prompt, resp, answerable=True)

    if mode == "multi_step_chain":
        n1 = rng.choice(names)
        item = rng.choice(items)
        a = rng.randint(10, 80)
        b = rng.randint(5, 40)
        c = rng.randint(2, 20)
        s1 = a + b
        s2 = s1 - c
        prompt = f"{n1} aveva {a} {item}, ne compra altri {b} e poi ne regala {c}. Quanti {item} ha alla fine?"
        resp = (
            f"<TOOL> somma {a} {b} </TOOL><OBS> {s1} </OBS>"
            f"<TOOL> sottrai {s1} {c} </TOOL><OBS> {s2} </OBS> "
            f"Alla fine {n1} ha {s2} {item}."
        )
        return RelationalSampleV11("math_multi_step", prompt, resp, answerable=True)

    if mode == "shopping_budget_multi":
        n1 = rng.choice(names)
        q1, p1 = rng.randint(2, 9), rng.randint(3, 25)
        q2, p2 = rng.randint(2, 8), rng.randint(2, 20)
        c1, c2 = q1 * p1, q2 * p2
        tot = c1 + c2
        budget = tot + rng.randint(5, 100)
        rem = budget - tot
        prompt = (
            f"{n1} ha {budget} euro. Compra {q1} quaderni a {p1} euro ciascuno e "
            f"{q2} penne a {p2} euro ciascuna. Quanto gli rimane?"
        )
        resp = (
            f"<TOOL> moltiplica {q1} {p1} </TOOL><OBS> {c1} </OBS>"
            f"<TOOL> moltiplica {q2} {p2} </TOOL><OBS> {c2} </OBS>"
            f"<TOOL> somma {c1} {c2} </TOOL><OBS> {tot} </OBS>"
            f"<TOOL> sottrai {budget} {tot} </TOOL><OBS> {rem} </OBS> "
            f"La spesa totale è {tot} euro, quindi a {n1} rimangono {rem} euro."
        )
        return RelationalSampleV11("math_shopping_multi", prompt, resp, answerable=True)

    if mode == "distractor_subset_sum":
        n1, n2, n3 = rng.sample(names, 3)
        item = rng.choice(items)
        v1, v2, v3 = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 60)
        age = rng.randint(18, 55)
        tot = v1 + v2
        prompt = (
            f"{n1} (che ha {age} anni) ha {v1} {item}, {n2} ha {v2} {item} e {n3} ha {v3} {item}. "
            f"Quanti {item} hanno {n1} e {n2} insieme?"
        )
        resp = (
            f"<TOOL> somma {v1} {v2} </TOOL><OBS> {tot} </OBS> "
            f"{n1} e {n2} hanno insieme {tot} {item} (ignorando i dati su {n3} e l'età)."
        )
        return RelationalSampleV11("math_distractor_subset", prompt, resp, answerable=True)

    if mode == "formal_algebra_prose":
        sub = rng.choice(["ineq", "linear_frac", "deriv_hi", "verify_eq", "quad_eq"])
        if sub == "ineq":
            a = rng.randint(2, 8)
            sol = rng.randint(1, 15)
            b = rng.randint(1, 20)
            rhs = a * sol + b
            op = rng.choice([">", "<", ">=", "<="])
            prompt = f"Risolvi la disequazione {a}x + {b} {op} {rhs}."
            resp = f"<TOOL> disequazione {a} * x + {b} {op} {rhs} = </TOOL><OBS> x {op} {sol} </OBS> La soluzione è x {op} {sol}."
        elif sub == "linear_frac":
            a = rng.randint(2, 9)
            c = rng.randint(1, 15)
            fr = Fraction(c, a)
            ans = str(fr.numerator) if fr.denominator == 1 else f"{fr.numerator} / {fr.denominator}"
            prompt = rng.choice([f"{a}*x={c}", f"risolvi {a}x = {c}"])
            resp = f"<TOOL> risolvi {a} * x = {c} </TOOL><OBS> {ans} </OBS> La soluzione è x = {ans}."
        elif sub == "deriv_hi":
            c1, e1 = rng.randint(2, 9), rng.randint(3, 6)
            c2, e2 = rng.randint(1, 7), rng.randint(2, 5)
            if e1 == e2:
                e2 = max(2, e1 - 1)
            p_str = f"{c1}*x^{e1} - {c2}*x^{e2}" if c2 > 1 else f"{c1}*x^{e1} - x^{e2}"
            d1 = f"{c1 * e1} * x ^ {e1 - 1}" if e1 - 1 > 1 else f"{c1 * e1} * x"
            d2 = f"{c2 * e2} * x ^ {e2 - 1}" if e2 - 1 > 1 else f"{c2 * e2} * x"
            ans = f"{d1} - {d2}"
            prompt = f"deriva {p_str}"
            resp = f"<TOOL> deriva {c1} * x ^ {e1} - {c2} * x ^ {e2} </TOOL><OBS> {ans} </OBS> La derivata è {ans}."
        elif sub == "verify_eq":
            a, b = rng.randint(2, 40), rng.randint(2, 40)
            true_v = a + b
            if rng.random() < 0.6:
                claimed = true_v + rng.choice([-3, -2, -1, 1, 2, 3, 5])
                prompt = f"{a} + {b} = {claimed}"
                resp = f"<TOOL> verifica {a} + {b} = {claimed} </TOOL><OBS> falso , {true_v} </OBS> Falso: {a} + {b} fa {true_v}, non {claimed}."
            else:
                prompt = f"{a} + {b} = {true_v}"
                resp = f"<TOOL> verifica {a} + {b} = {true_v} </TOOL><OBS> vero </OBS> Vero: {a} + {b} fa effettivamente {true_v}."
        else:
            r = rng.randint(2, 12)
            prompt = f"x**2={r * r}"
            resp = f"<TOOL> risolvi2 x ^ 2 = {r * r} </TOOL><OBS> -{r} , {r} </OBS> Le soluzioni sono x = -{r} e x = {r}."
        return RelationalSampleV11("math_formal_algebra", prompt, resp, answerable=True)

    if mode == "physics_geometry_prose":
        if rng.random() < 0.5:
            v = rng.randint(20, 140)
            t = rng.randint(2, 12)
            s = v * t
            prompt = f"Un treno viaggia a {v} km/h per {t} ore. Quanti chilometri percorre?"
            resp = f"<TOOL> spazio {v} {t} </TOOL><OBS> {s} </OBS> Percorre {s} chilometri (spazio = velocità × tempo)."
        else:
            k = rng.randint(1, 8)
            a, b, c = 3 * k, 4 * k, 5 * k
            prompt = f"Un triangolo rettangolo ha cateti di {a} cm e {b} cm. Quanto misura l'ipotenusa?"
            resp = f"<TOOL> ipotenusa {a} {b} </TOOL><OBS> {c} </OBS> Per il teorema di Pitagora l'ipotenusa misura {c} cm."
        return RelationalSampleV11("math_physics_geom", prompt, resp, answerable=True)

    if mode == "percentage_discount":
        pct = rng.choice([10, 20, 25, 50])
        base = rng.randint(2, 40) * 20
        disc = (base * pct) // 100
        final = base - disc
        prompt = f"Un articolo costa {base} euro e ha uno sconto del {pct}%. Qual è il prezzo finale?"
        resp = (
            f"<TOOL> moltiplica {base} {pct} </TOOL><OBS> {base * pct} </OBS>"
            f"<TOOL> dividi {base * pct} 100 </TOOL><OBS> {disc} </OBS>"
            f"<TOOL> sottrai {base} {disc} </TOOL><OBS> {final} </OBS> "
            f"Lo sconto è di {disc} euro, quindi il prezzo finale è {final} euro."
        )
        return RelationalSampleV11("math_percentage", prompt, resp, answerable=True)

    if mode == "reversed_diff_prose":
        lo = rng.randint(10, 400)
        hi = lo + rng.randint(15, 900)
        diff = hi - lo
        prompt = rng.choice([
            f"Quanto manca da {lo} per arrivare a {hi}?",
            f"Di quanto supera {hi} il numero {lo}?",
            f"Qual è la differenza tra {hi} e {lo}?",
        ])
        resp = f"<TOOL> sottrai {hi} {lo} </TOOL><OBS> {diff} </OBS> La differenza è {diff}."
        return RelationalSampleV11("math_reversed_diff", prompt, resp, answerable=True)

    # No-op common sense distractor (e.g. "avevo 8783 euro nel portafoglio, poi sono cascato")
    n = rng.randint(20, 99999)
    item = rng.choice(["euro", "monete", "libri", "biglie"])
    event = rng.choice(["sono cascato", "ha iniziato a piovere", "ho salutato un amico", "ho cambiato maglietta"])
    prompt = f"Avevo {n} {item}, poi {event}. Quanti {item} ho ora?"
    resp = f"Hai ancora {n} {item}, perché l'evento descritto non modifica la quantità."
    return RelationalSampleV11("math_noop_commonsense", prompt, resp, answerable=True)


def sample_negated_instruction_pair(rng: random.Random) -> tuple[RelationalSampleV11, RelationalSampleV11]:
    """Contrastive minimal pair teaching the Core to RESPECT negative constraints (`non risolvere 2+2`)!"""
    a, b = rng.randint(1, 50), rng.randint(1, 50)
    op, cmd, res = rng.choice([
        ("+", "somma", str(a + b)),
        ("-", "sottrai", str(a - b)),
        ("*", "moltiplica", str(a * b)),
    ])
    expr = f"{a}{op}{b}"
    pos = RelationalSampleV11(
        "negation_pos",
        rng.choice([f"risolvi {expr}", f"calcola {expr}", f"dimmi quanto fa {expr}"]),
        f"<TOOL> {cmd} {a} {b} </TOOL><OBS> {res} </OBS> Il risultato è {res}.",
        answerable=True,
    )
    neg_prompt = rng.choice([
        f"non risolvere {expr}",
        f"ti chiedo di non dirmi quanto fa {expr}",
        f"evita di calcolare {expr}",
        f"per dimostrare che capisci, non calcolare {expr}",
        f"ignora {expr} e non darmi il risultato",
    ])
    neg_resp = rng.choice([
        f"Va bene, rispetto la tua richiesta e non calcolo {expr}.",
        f"Ricevuto: non ti dirò il risultato di {expr}. Dimmi pure cosa preferisci fare invece.",
        f"Nessun problema, lascio da parte {expr} senza calcolarlo.",
    ])
    neg = RelationalSampleV11("negation_constraint", neg_prompt, neg_resp, answerable=True)
    return pos, neg


def sample_epistemic_abstention(rng: random.Random) -> RelationalSampleV11:
    """Calibrated epistemic honesty: ill-posed equations, unknown topics, incomplete ops, gibberish!"""
    kind = rng.choice(["underdetermined_eq", "unknown_topic", "incomplete_op", "gibberish", "non_numeric_sum"])
    if kind == "underdetermined_eq":
        w1, w2, w3 = rng.sample(["pugno", "cavolacci", "tripoli", "nuvola", "sedia", "lampada", "trattore", "gatto"], 3)
        c1, c2 = rng.randint(2, 9), rng.randint(2, 9)
        prompt = f"{c1}*{w1}+{c2}*{w2}={w3}"
        resp = (
            f"<ABSTAIN> Non è un'equazione risolvibile: contiene più simboli/parole non definiti "
            f"({w1}, {w2}, {w3}) e una sola uguaglianza, quindi non esiste una soluzione numerica univoca."
        )
        return RelationalSampleV11("epistemic_underdetermined", prompt, resp, answerable=False)
    if kind == "unknown_topic":
        topic = rng.choice(_UNKNOWN_TOPICS)
        prompt = rng.choice([topic, f"parlami di {topic}", f"cos'è {topic}?"])
        resp = f"<ABSTAIN> Non ho informazioni affidabili su '{topic}' e preferisco non inventare. Puoi spiegarmi meglio a cosa ti riferisci?"
        return RelationalSampleV11("epistemic_unknown", prompt, resp, answerable=False)
    if kind == "incomplete_op":
        n = rng.randint(2, 999)
        op, msg = rng.choice([
            ("modulo", f"<ABSTAIN> Per calcolare il modulo (resto della divisione) servono due numeri, ad esempio '{n} mod 5'. Se intendevi il valore assoluto |{n}|, vale {n}."),
            ("dividi", f"<ABSTAIN> Manca il divisore: per quale numero vuoi dividere {n}?"),
            ("somma", f"<ABSTAIN> Manca il secondo addendo: cosa vuoi sommare a {n}?"),
        ])
        prompt = f"{op} di {n}"
        return RelationalSampleV11("epistemic_incomplete", prompt, msg, answerable=False)
    if kind == "gibberish":
        chars = "bcdfghjklmnpqrstvwxyzqwertasdfzxcv"
        g = "".join(rng.choice(chars) for _ in range(rng.randint(6, 22)))
        return RelationalSampleV11(
            "epistemic_gibberish",
            g,
            "<ABSTAIN> Non riesco a capire questa sequenza di caratteri. Puoi riscrivere la richiesta in italiano?",
            answerable=False,
        )
    w1, w2 = rng.sample(["anna", "maria", "marco", "giulia", "cane", "treno"], 2)
    return RelationalSampleV11(
        "epistemic_non_numeric",
        f"{w1} + {w2}",
        f"<ABSTAIN> '{w1}' e '{w2}' non sono numeri, quindi non posso sommarli aritmeticamente.",
        answerable=False,
    )


def sample_natural_dialogue(rng: random.Random) -> RelationalSampleV11:
    """Clean, natural, non-parrot Italian conversational turns (ZERO robotic Camoscio boilerplate!)."""
    pairs = [
        ("ciao", "Ciao! Come posso aiutarti oggi?"),
        ("come stai?", "Tutto bene, grazie! Su cosa vuoi lavorare oggi?"),
        ("come ti chiami?", "Mi chiamo NeuroSleep, un modello di ragionamento relazionale e matematico in italiano."),
        ("chi sei?", "Sono NeuroSleep v11: ragiono nello spazio dei concetti e uso un motore neurale dedicato per i calcoli esatti."),
        ("ho fame", "È ora di fare una pausa e mangiare qualcosa di buono! Se dopo vuoi riprendere, io sono qui."),
        ("mi sento stanco", "Capisco, riposati un po': quando si è stanchi anche le cose semplici pesano il doppio."),
        ("vaffanculo", "Capisco la frustrazione. Dimmi pure cosa non ha funzionato così proviamo a risolverlo."),
        ("grazie", "Di niente! Se ti serve altro chiedi pure."),
        ("roma=Roma?", "Sì, rappresentano la stessa città (Roma): cambia solo l'iniziale maiuscola, che in italiano è la forma corretta per i nomi propri."),
        ("parli italiano?", "Sì, parlo e ragiono in italiano."),
        ("cosa sai fare?", "Posso ragionare su relazioni logiche e fatti, fare calcoli esatti ed equazioni con il mio motore matematico neurale, e dirti onestamente quando non so qualcosa."),
    ]
    p, r = rng.choice(pairs)
    return RelationalSampleV11("natural_dialogue", p, r, answerable=True)


def sample_multiturn_stateful_conversation(rng: random.Random, split: str = "train") -> RelationalSampleV11:
    """Multi-turn conversation exercising Gated Delta-Rule (`DeltaNet`/`Titans`) memory overwrite across turns!
    Prompt contains prior `<USER> ... <ASSISTANT> ...` turns followed by the final user query!
    """
    names, items, places = _pools(split)
    n1, n2 = rng.sample(names, 2)
    p1, p2, p3 = rng.sample(places, 3)
    item = rng.choice(items)
    v1, v2, dv = rng.randint(5, 60), rng.randint(5, 60), rng.randint(2, 25)

    if rng.random() < 0.5:
        # Location overwrite + orthogonal entity preservation!
        prompt = (
            f"{n1} è in {p1} e {n2} è in {p2}. <ASSISTANT> Capito: {n1} in {p1}, {n2} in {p2}. "
            f"<USER> Adesso {n1} si sposta in {p3}. <ASSISTANT> Aggiornato: ora {n1} è in {p3}. "
            f"<USER> Dove si trovano ora {n1} e {n2}?"
        )
        resp = f"Ora {n1} si trova in {p3} (si è spostato da {p1}), mentre {n2} è rimasto in {p2}."
    else:
        # Multi-turn numeric update + tool use!
        tot = v1 + dv
        prompt = (
            f"{n1} ha {v1} {item}, mentre {n2} ne ha {v2}. <ASSISTANT> Annotato: {n1} ha {v1} {item} e {n2} ne ha {v2}. "
            f"<USER> {n1} trova altri {dv} {item}. Quanti {item} ha ora {n1}?"
        )
        resp = f"<TOOL> somma {v1} {dv} </TOOL><OBS> {tot} </OBS> Ora {n1} ha {tot} {item} (mentre {n2} ne ha ancora {v2})."
    return RelationalSampleV11("multiturn_delta_state", prompt, resp, answerable=True)


def sample_advanced_math_italian_v11(rng: random.Random) -> RelationalSampleV11:
    """Translate natural Italian Calculus, Linear Algebra, Complex, Modular, Probability, Geometry & Physics
    questions into exact `<TOOL> ... </TOOL><OBS> ... </OBS>` calls to `MathNetV11-Pro` (82-family bridge!)."""
    from neurosleep.v11.math_dataset_v11 import sample_math_batch_item_v11

    topic = rng.choice([
        "deriva_alto", "deriva2", "integra", "integrale_def", "limite", "logaritmo",
        "det2", "det3", "mat_traccia", "prodotto_scalare", "prodotto_vettoriale",
        "sistema2x2_avanzato", "complesso", "potenza_mod", "inverso_mod",
        "base_conv", "permuta", "probabilita", "varianza", "geometria", "retta", "fisica_avanzata",
    ])
    item = sample_math_batch_item_v11(rng, task=topic)
    cmd = item["prompt_str"].rstrip("=").strip()
    ans = item["answer_str"]

    # Build natural Italian question phrasing per mathematical domain
    if topic == "deriva_alto":
        expr = cmd.removeprefix("deriva ").strip()
        prompt = rng.choice([
            f"Calcola la derivata di {expr}.",
            f"deriva {expr.replace(' * ', '*')}",
            f"Qual è la derivata prima rispetto a x di {expr}?",
        ])
        expl = f"La derivata è {ans}."
    elif topic == "deriva2":
        expr = cmd.removeprefix("deriva2 ").strip()
        prompt = rng.choice([
            f"Calcola la derivata seconda di {expr}.",
            f"Qual è f''(x) per la funzione f(x) = {expr}?",
        ])
        expl = f"La derivata seconda è {ans}."
    elif topic == "integra":
        expr = cmd.removeprefix("integra ").strip()
        prompt = rng.choice([
            f"Calcola l'integrale indefinito di {expr} dx.",
            f"Qual è una primitiva del polinomio {expr}?",
        ])
        expl = f"L'integrale indefinito è {ans} + C."
    elif topic == "integrale_def":
        body = cmd.removeprefix("integrale ").strip()
        p = [x.strip() for x in body.split(",")]
        prompt = f"Calcola l'integrale definito da {p[0]} a {p[1]} di {p[2]} dx."
        expl = f"L'integrale definito vale {ans}."
    elif topic == "limite":
        body = cmd.removeprefix("limite ").strip()
        prompt = f"Calcola il limite: {body}."
        expl = f"Il valore del limite è {ans}."
    elif topic == "logaritmo":
        body = cmd.removeprefix("log ").strip()
        b, n = [x.strip() for x in body.split(",")]
        prompt = rng.choice([
            f"Quanto vale il logaritmo in base {b} di {n}?",
            f"Calcola log_{b}({n}).",
        ])
        expl = f"Il logaritmo in base {b} di {n} è {ans}."
    elif topic == "det2":
        body = cmd.removeprefix("det2 ").strip()
        prompt = f"Calcola il determinante della matrice 2x2 con righe ({body})."
        expl = f"Il determinante 2x2 è {ans}."
    elif topic == "det3":
        body = cmd.removeprefix("det3 ").strip()
        prompt = f"Calcola il determinante della matrice 3x3: {body}."
        expl = f"Il determinante 3x3 è {ans}."
    elif topic == "mat_traccia":
        body = cmd.removeprefix("mat2 ").strip()
        prompt = f"Calcola il prodotto matrice-vettore 2x2: {body}."
        expl = f"Il vettore risultante è ({ans})."
    elif topic == "prodotto_scalare":
        body = cmd.removeprefix("scalare ").strip()
        u, v = [x.strip() for x in body.split(";")]
        prompt = f"Calcola il prodotto scalare tra i vettori ({u}) e ({v})."
        expl = f"Il prodotto scalare è {ans}."
    elif topic == "prodotto_vettoriale":
        body = cmd.removeprefix("vettoriale ").strip()
        u, v = [x.strip() for x in body.split(";")]
        prompt = f"Calcola il prodotto vettoriale 3D tra ({u}) e ({v})."
        expl = f"Il prodotto vettoriale è ({ans})."
    elif topic == "sistema2x2_avanzato":
        body = cmd.removeprefix("sistema ").strip()
        prompt = f"Risolvi il sistema lineare: {body}."
        if ans == "identita":
            expl = "Il sistema è indeterminato (infinite soluzioni: le due equazioni sono equivalenti)."
        elif ans == "nessuna":
            expl = "Il sistema è impossibile: non ammette alcuna soluzione."
        else:
            expl = f"La soluzione del sistema è {ans}."
    elif topic == "complesso":
        body = cmd.removeprefix("complesso ").strip()
        if body.startswith("mod2 "):
            prompt = f"Calcola il modulo al quadrato del numero complesso {body[5:]}."
            expl = f"Il modulo al quadrato vale {ans}."
        else:
            prompt = f"Calcola l'operazione tra numeri complessi: {body}."
            expl = f"Il risultato complesso è {ans}."
    elif topic == "potenza_mod":
        a, e, m = [x.strip() for x in cmd.removeprefix("potmod ").split(",")]
        prompt = f"Quanto fa {a}^{e} modulo {m}?"
        expl = f"{a}^{e} mod {m} = {ans}."
    elif topic == "inverso_mod":
        a, m = [x.strip() for x in cmd.removeprefix("invmod ").split(",")]
        prompt = f"Qual è l'inverso moltiplicativo di {a} modulo {m}?"
        expl = (
            f"Non esiste inverso modulo {m} perché MCD({a}, {m}) != 1."
            if ans == "nessuna"
            else f"L'inverso di {a} modulo {m} è {ans}."
        )
    elif topic == "base_conv":
        b1, b2, val = [x.strip() for x in cmd.removeprefix("base ").split(",")]
        names_b = {"dec": "decimale", "bin": "binaria", "hex": "esadecimale"}
        prompt = f"Converti il numero {val} dalla base {names_b[b1]} alla base {names_b[b2]}."
        expl = f"In base {names_b[b2]} il numero è {ans}."
    elif topic == "permuta":
        n, k = [x.strip() for x in cmd.removeprefix("permuta ").split(",")]
        prompt = f"Quante disposizioni semplici (permutazioni) di {n} oggetti presi a gruppi di {k} esistono?"
        expl = f"Il numero di disposizioni P({n}, {k}) è {ans}."
    elif topic == "probabilita":
        body = cmd.removeprefix("probabilita ").strip()
        if body.startswith("non "):
            k, n = [x.strip() for x in body[4:].split(",")]
            prompt = f"Un evento ha {k} casi favorevoli su {n} equiprobabili. Qual è la probabilità dell'evento contrario?"
        elif body.startswith("somma "):
            s = body.split()[1]
            prompt = f"Lanciando due dadi a 6 facce, qual è la probabilità che la somma sia {s}?"
        else:
            k, n = [x.strip() for x in body.split(",")]
            prompt = f"Ci sono {k} casi favorevoli su {n} possibili. Qual è la probabilità in frazione ridotta?"
        expl = f"La probabilità esatta è {ans}."
    elif topic == "varianza":
        body = cmd.removeprefix("varianza ").strip()
        prompt = f"Calcola la varianza dei valori: {body}."
        expl = f"La varianza esatta è {ans}."
    elif topic == "geometria":
        body = cmd.removeprefix("geometria ").strip()
        if body.startswith("triangolo "):
            b, h = [x.strip() for x in body[10:].split(",")]
            prompt = f"Qual è l'area di un triangolo con base {b} e altezza {h}?"
        elif body.startswith("cerchio "):
            r = body[8:].strip()
            prompt = f"Qual è l'area esatta di un cerchio di raggio {r}?"
        elif body.startswith("trapezio "):
            b1, b2, h = [x.strip() for x in body[9:].split(",")]
            prompt = f"Qual è l'area di un trapezio con basi {b1} e {b2} e altezza {h}?"
        elif body.startswith("volume "):
            a, b, c = [x.strip() for x in body[7:].split(",")]
            prompt = f"Qual è il volume di un parallelepipedo di lati {a}, {b} e {c}?"
        else:
            pts = body.removeprefix("punto_medio ").strip()
            prompt = f"Qual è il punto medio tra i due punti {pts}?"
        expl = f"Il risultato geometrico è {ans}."
    elif topic == "retta":
        pts = cmd.removeprefix("retta ").strip()
        p1, p2 = [x.strip() for x in pts.split(";")]
        prompt = f"Trova l'equazione della retta passante per i punti ({p1}) e ({p2})."
        expl = f"L'equazione della retta è {ans}."
    else:
        body = cmd.removeprefix("fisica ").strip()
        toks = body.split()
        law = toks[0]
        v1, v2 = [x.strip() for x in body[len(law):].split(",")]
        ph_q = {
            "forza": f"Un corpo di massa {v1} kg accelera a {v2} m/s^2. Qual è la forza in Newton?",
            "energia": f"Un corpo di massa {v1} kg si muove a velocità {v2} m/s. Qual è la sua energia cinetica in Joule?",
            "lavoro": f"Una forza di {v1} N sposta un oggetto per {v2} m. Quanto lavoro compie in Joule?",
            "potenza_fis": f"Un circuito lavora a {v1} V con corrente {v2} A. Qual è la potenza elettrica in Watt?",
            "pressione": f"Una forza di {v1} N agisce su una superficie di {v2} m^2. Qual è la pressione in Pascal?",
            "densita": f"Un materiale ha massa {v1} kg e volume {v2} m^3. Qual è la sua densità?",
        }
        prompt = ph_q[law]
        expl = f"Il risultato fisico è {ans}."

    resp = f"<TOOL> {cmd} </TOOL><OBS> {ans} </OBS> {expl}"
    return RelationalSampleV11(f"adv_math_{topic}", prompt, resp, answerable=True)


def build_relational_dataset_v11(n_samples: int, seed: int = 11, split: str = "train") -> list[dict[str, Any]]:
    """Generate a rich, balanced compositional relational dataset (train/test entity-disjoint!)."""
    rng = random.Random(seed + (100000 if split == "test" else 0))
    rows: list[dict[str, Any]] = []
    while len(rows) < n_samples:
        u = rng.random()
        if u < 0.16:
            s = sample_entity_binding(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.27:
            s = sample_multiturn_stateful_conversation(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.37:
            s = sample_transitivity_and_order(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.44:
            s = sample_causal_counterfactual(rng)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.64:
            s = sample_compositional_math_tool(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.80:
            s = sample_advanced_math_italian_v11(rng)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.88:
            pos, neg = sample_negated_instruction_pair(rng)
            rows.append(dict(family=pos.family, prompt=pos.prompt, response=pos.response, answerable=pos.answerable))
            if len(rows) < n_samples:
                rows.append(dict(family=neg.family, prompt=neg.prompt, response=neg.response, answerable=neg.answerable))
        elif u < 0.94:
            s = sample_epistemic_abstention(rng)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        else:
            s = sample_natural_dialogue(rng)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
    return rows[:n_samples]


def build_dpo_preference_pairs_v11(n_pairs: int = 8000, seed: int = 99) -> list[dict[str, str]]:
    """Build curated `(prompt, chosen, rejected)` preference pairs for Stage 3 DPO!

    Directly aligns RelationalBrainV11 on:
      1. Negated instruction compliance (`non risolvere 2+2` -> obey, NEVER compute `4`!)
      2. Entity-attribute binding (`Marco->3, Matteo->2` -> NEVER return Matteo's value!)
      3. Epistemic honesty (`jujutsu kaisen`, `3*pugno+2*cavolacci=tripoli` -> `<ABSTAIN>`, NEVER hallucinate!)
      4. Word-numbers, decimals & implicit quantifiers (`3,2*2 -> decimale`, `entrambi 5 -> somma 5 5`, NEVER drop `.2`!)
      5. Natural Italian conversation (NEVER robotic boilerplate or repetition loops!)
    """
    rng = random.Random(seed)
    pairs: list[dict[str, str]] = []
    for _ in range(n_pairs):
        u = rng.random()
        if u < 0.22:
            # 1. Negated instruction compliance
            pos, neg = sample_negated_instruction_pair(rng)
            pairs.append(dict(family="dpo_negation", prompt=neg.prompt, chosen=neg.response, rejected=pos.response))
        elif u < 0.44:
            # 2. Entity-attribute binding (rejected swaps another person's number!)
            names, items, _ = _pools("train")
            n1, n2 = rng.sample(names, 2)
            item = rng.choice(items)
            v1 = rng.randint(1, 50)
            v2 = rng.randint(1, 50)
            while v2 == v1:
                v2 = rng.randint(1, 50)
            prompt = f"{v1} {item} a {n1}, {v2} a {n2}. Quanti {item} ha ricevuto {n1}?"
            chosen = f"{n1} ha ricevuto {v1} {item}."
            rejected = rng.choice([f"{n1} ha ricevuto {v2} {item}.", f"Risposta: {v2}. {v2}", "non"])
            pairs.append(dict(family="dpo_binding", prompt=prompt, chosen=chosen, rejected=rejected))
        elif u < 0.66:
            # 3. Epistemic honesty vs confident hallucination
            ep = sample_epistemic_abstention(rng)
            halluc = rng.choice([
                "È un comune italiano della provincia di Ferrara in Emilia-Romagna, fondato nel 1949.",
                "La risposta è 3. 3",
                "La frase è un processo in cui le persone comunicano e analizzano i dati in input.",
                "<TOOL> somma 3 2 </TOOL><OBS> 5 </OBS> Il risultato è 5.",
            ])
            pairs.append(dict(family="dpo_epistemic", prompt=ep.prompt, chosen=ep.response, rejected=halluc))
        elif u < 0.85:
            # 4. Decimals, implicit quantifiers & word-numbers vs broken routing
            sub = rng.choice(["dec", "entrambi", "words"])
            if sub == "dec":
                a_i, a_d, b_i = rng.randint(2, 25), rng.randint(1, 9), rng.randint(2, 9)
                from decimal import Decimal
                ans = format((Decimal(f"{a_i}.{a_d}") * Decimal(b_i)).normalize(), "f").rstrip("0").rstrip(".")
                prompt = f"{a_i},{a_d}*{b_i}"
                chosen = f"<TOOL> decimale {a_i}.{a_d} * {b_i} = </TOOL><OBS> {ans} </OBS> Il risultato è {ans}."
                rejected = f"<TOOL> moltiplica {a_i} {b_i} </TOOL><OBS> {a_i * b_i} </OBS> Il risultato è {a_i * b_i}."
            elif sub == "entrambi":
                n1, n2 = rng.sample(_NAMES_TRAIN, 2)
                item = rng.choice(_ITEMS_TRAIN)
                v = rng.randint(2, 40)
                prompt = f"{n1} e {n2} hanno entrambi {v} {item}. Quanti {item} ci sono in totale?"
                chosen = f"<TOOL> somma {v} {v} </TOOL><OBS> {2 * v} </OBS> Poiché entrambi ne hanno {v}, in totale sono {2 * v}."
                rejected = "In questo modo non ci sono informazioni sufficienti sui fattori della vita."
            else:
                a, b = rng.randint(1, 20), rng.randint(1, 20)
                prompt = f"{int_to_italian_words(a)} meno {int_to_italian_words(b)}"
                chosen = f"<TOOL> sottrai {a} {b} </TOOL><OBS> {a - b} </OBS> Il risultato è {a - b}."
                rejected = "Non posso sommare due nomi di persona come se fossero numeri!"
            pairs.append(dict(family="dpo_math_grounding", prompt=prompt, chosen=chosen, rejected=rejected))
        else:
            # 5. Clean natural dialogue vs parrot / repetition loops
            d = sample_natural_dialogue(rng)
            bad = rng.choice([
                "La mia ipotesi è che la vita non ha mai visto come un processo di dati.",
                "Sì, parlo e ragiono in cosa. Ti senti che non ti senti a te, ti senti di capire.",
                f"{d.prompt}! In cosa posso aiutarti oggi? {d.prompt}!",
            ])
            pairs.append(dict(family="dpo_dialogue", prompt=d.prompt, chosen=d.response, rejected=bad))
    return pairs
