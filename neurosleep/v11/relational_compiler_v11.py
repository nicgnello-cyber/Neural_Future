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


def build_relational_dataset_v11(n_samples: int, seed: int = 11, split: str = "train") -> list[dict[str, Any]]:
    """Generate a rich, balanced compositional relational dataset (train/test entity-disjoint!)."""
    rng = random.Random(seed + (100000 if split == "test" else 0))
    rows: list[dict[str, Any]] = []
    while len(rows) < n_samples:
        u = rng.random()
        if u < 0.22:
            s = sample_entity_binding(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.36:
            s = sample_transitivity_and_order(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.46:
            s = sample_causal_counterfactual(rng)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.74:
            s = sample_compositional_math_tool(rng, split=split)
            rows.append(dict(family=s.family, prompt=s.prompt, response=s.response, answerable=s.answerable))
        elif u < 0.84:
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
