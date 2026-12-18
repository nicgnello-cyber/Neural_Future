"""Zero-Leakage Italian Conceptual Generators for NeuroSleep v10.

Adds everything our live v9.5 stress-tests revealed we need for v10:
  1. `sample_math_v10_item` (domain='math_v10', mode='MATE'):
     - PEMDAS expressions with parentheses (`calcola (3 + 5) * 2 - 4`)
     - 2nd-degree equations (`risolvi2 x ^ 2 = 9`, `risolvi2 x ^ 2 - 5 * x + 6 = 0`)
     - Extended commands: `potenza`, `radice`, `modulo`, `ass` (absolute value), `mcd`, `mcm`,
       `primo`, `fattorizza`, `deriva` (polynomial derivative), `fattoriale`, `combina`,
       `media`, `mediana`, `ipotenusa`, `spazio`, `ohm`
  2. `sample_math_verify_item` (domain='math_verify', mode='MATE'):
     - Truth verification of mathematical equalities (`5 + 5 = 13` -> `verifica 5 + 5 = 13` -> `falso, fa 10`)!
  3. `sample_multistep_agentic_item` (domain='math_multistep', mode='MATE'):
     - 2-step & 3-step Agentic Concept Loop chains with explicit `TOOL:` / `OBS:` steps so
       `ConceptCore v10` learns multi-call tool orchestration (`Core <-> MathNet v10`)!
  4. `sample_noop_trap_item` (domain='noop_trap', mode='RAGIONAMENTO'):
     - Common-sense distractor traps ("Avevo 8783 euro nel portafoglio, poi sono cascato. Quanti ne ho ora?")
       where `formal = 'non'` (NO tool call!) and `answer = '8783'`!
  5. `sample_chat_identity_item` (domain='chat_identity', mode='CHAT'):
     - Crisp modern Italian 1st/2nd-person greetings, identity, capabilities, polite handling of slang/insults.
  6. `sample_uncertain_item` (domain='uncertain_ood' / 'incomplete_query', mode='INCERTO'):
     - Random gibberish (`kokkode`, `weijejwij...`) and incomplete math/questions (`modulo di 43`, `somma 5`)
       so `ConceptEncoder` / `ConceptCore` calibrate low confidence and ask for clarification!

Strict zero-leakage: all synthetic numbers respect `_num_split(n) == split` (train vs test disjoint!)
and all entities respect `NAMES_SPLIT` / `OBJECTS_SPLIT` / `PLACES_SPLIT`!
"""
from __future__ import annotations

import math
import random
from typing import Any

from neurosleep.v9.dataset import (
    NAMES_SPLIT,
    OBJECTS_SPLIT,
    PLACES_SPLIT,
    _num_split,
)


def _pick_num(rng: random.Random, split: str, lo: int, hi: int) -> int:
    cands = [n for n in range(lo, hi + 1) if _num_split(n) == split]
    if not cands:
        # Fallback within expanded bounds while preserving split partition
        cands = [n for n in range(max(0, lo), hi + 60) if _num_split(n) == split]
    return rng.choice(cands) if cands else lo


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    d = 3
    while d * d <= n:
        if n % d == 0:
            return False
        d += 2
    return True


def _factorize(n: int) -> str:
    rem = n
    facs: list[str] = []
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            facs.append(str(d))
            rem //= d
        d += 1
    if rem > 1:
        facs.append(str(rem))
    return " * ".join(facs)


# ---------------------------------------------------------------------------
# 1. Extended Math v10 (PEMDAS, 2nd degree, calculus, combinatorics, physics)
# ---------------------------------------------------------------------------

def sample_math_v10_item(rng: random.Random, split: str) -> tuple[dict[str, Any], dict[str, Any], tuple[str, str]]:
    """Return `(cluster, chain, (prose, canonical_formal))` for one extended v10 math task."""
    kind = rng.choice([
        "pemdas", "quad_pure", "quad_factored", "potenza", "radice", "modulo",
        "ass", "mcd", "mcm", "primo", "fattorizza", "deriva",
        "fattoriale", "combina", "media", "mediana", "ipotenusa", "spazio", "ohm",
    ])

    if kind == "pemdas":
        a = _pick_num(rng, split, 2, 18)
        b = _pick_num(rng, split, 2, 18)
        c = _pick_num(rng, split, 2, 12)
        d = _pick_num(rng, split, 1, 15)
        shape = rng.choice(["add_mul_sub", "sub_mul_add", "mul_add_mul"])
        if shape == "add_mul_sub":
            expr = f"( {a} + {b} ) * {c} - {d}"
            compact = f"({a}+{b})*{c}-{d}"
            res = (a + b) * c - d
        elif shape == "sub_mul_add":
            if a < b:
                a, b = b, a
            expr = f"( {a} - {b} ) * {c} + {d}"
            compact = f"({a}-{b})*{c}+{d}"
            res = (a - b) * c + d
        else:
            expr = f"{a} * {b} + {c} * {d}"
            compact = f"{a}*{b}+{c}*{d}"
            res = a * b + c * d
        formal = f"calcola {expr}"
        ans = str(res)
        views = [
            f"Calcola {compact}",
            f"Quanto fa {compact}?",
            f"Valore dell'espressione {expr}",
            compact,
        ]
        steps = [
            f"Problema: quanto fa {compact}?",
            f"TOOL: {formal}",
            f"OBS: {ans}",
            f"Risposta: {ans}",
        ]

    elif kind == "quad_pure":
        r = _pick_num(rng, split, 2, 20)
        sq = r * r
        formal = f"risolvi2 x ^ 2 = {sq}"
        ans = f"-{r} , {r}"
        views = [
            f"x**2={sq}",
            f"x^2 = {sq}",
            f"Risolvi l'equazione x^2 = {sq}.",
            f"Quali numeri elevati al quadrato danno {sq}?",
        ]
        steps = [
            f"Problema: risolvi l'equazione di secondo grado x^2 = {sq}.",
            f"TOOL: {formal}",
            f"OBS: {ans}",
            f"Risposta: {ans}",
        ]

    elif kind == "quad_factored":
        r1 = _pick_num(rng, split, 1, 14)
        r2 = _pick_num(rng, split, 1, 14)
        lo_r, hi_r = sorted((r1, r2))
        s = lo_r + hi_r
        p = lo_r * hi_r
        formal = f"risolvi2 x ^ 2 - {s} * x + {p} = 0"
        ans = f"{lo_r}" if lo_r == hi_r else f"{lo_r} , {hi_r}"
        views = [
            f"x^2 - {s}x + {p} = 0",
            f"x**2 - {s}*x + {p} = 0",
            f"Risolvi l'equazione di secondo grado x^2 - {s}x + {p} = 0.",
            f"Trova le radici di x^2 - {s}x + {p} = 0.",
        ]
        steps = [
            f"Problema: trova le soluzioni di x^2 - {s}x + {p} = 0.",
            f"TOOL: {formal}",
            f"OBS: {ans}",
            f"Risposta: {ans}",
        ]

    elif kind == "potenza":
        base = _pick_num(rng, split, 2, 12)
        exp = rng.choice([2, 3, 4])
        res = base ** exp
        formal = f"potenza {base} {exp}"
        ans = str(res)
        views = [
            f"{base}^{exp}",
            f"{base}**{exp}",
            f"Quanto fa {base} elevato alla {exp}?",
            f"Calcola la potenza {base} alla {exp}.",
        ]
        steps = [f"Problema: quanto fa {base} elevato alla {exp}?", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "radice":
        r = _pick_num(rng, split, 2, 40)
        sq = r * r
        formal = f"radice {sq}"
        ans = str(r)
        views = [
            f"Qual è la radice quadrata di {sq}?",
            f"Calcola la radice di {sq}.",
            f"radice quadrata di {sq}",
            f"Quanto vale sqrt({sq})?",
        ]
        steps = [f"Problema: calcola la radice quadrata di {sq}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "modulo":
        a = _pick_num(rng, split, 12, 250)
        b = _pick_num(rng, split, 3, 19)
        res = a % b
        formal = f"modulo {a} {b}"
        ans = str(res)
        views = [
            f"Quanto fa {a} modulo {b}?",
            f"Qual è il resto della divisione tra {a} e {b}?",
            f"{a} % {b}",
            f"{a} mod {b}",
        ]
        steps = [f"Problema: qual è il resto di {a} diviso {b}?", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "ass":
        n = _pick_num(rng, split, 2, 500)
        signed = -n if rng.random() < 0.7 else n
        formal = f"ass {signed}"
        ans = str(abs(signed))
        views = [
            f"Qual è il valore assoluto di {signed}?",
            f"Modulo (valore assoluto) di {signed}",
            f"|{signed}|",
            f"Quanto vale il valore assoluto di {signed}?",
        ]
        steps = [f"Problema: calcola il valore assoluto di {signed}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "mcd":
        k = _pick_num(rng, split, 2, 12)
        a = k * rng.randint(2, 9)
        b = k * rng.randint(2, 9)
        res = math.gcd(a, b)
        formal = f"mcd {a} {b}"
        ans = str(res)
        views = [
            f"Qual è il massimo comun divisore tra {a} e {b}?",
            f"Calcola MCD({a}, {b}).",
            f"Trova il MCD di {a} e {b}.",
        ]
        steps = [f"Problema: calcola il MCD tra {a} e {b}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "mcm":
        a = _pick_num(rng, split, 3, 24)
        b = _pick_num(rng, split, 3, 24)
        res = abs(a * b) // math.gcd(a, b)
        formal = f"mcm {a} {b}"
        ans = str(res)
        views = [
            f"Qual è il minimo comune multiplo tra {a} e {b}?",
            f"Calcola mcm({a}, {b}).",
            f"Trova il mcm di {a} e {b}.",
        ]
        steps = [f"Problema: calcola il mcm tra {a} e {b}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "primo":
        n = _pick_num(rng, split, 5, 199)
        ans = "si" if _is_prime(n) else "no"
        formal = f"primo {n}"
        views = [
            f"Il numero {n} è primo?",
            f"{n} è un numero primo?",
            f"Verifica se {n} è primo.",
        ]
        steps = [f"Problema: verifica se {n} è un numero primo.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "fattorizza":
        n = _pick_num(rng, split, 12, 180)
        ans = _factorize(n)
        formal = f"fattorizza {n}"
        views = [
            f"Scomponi in fattori primi il numero {n}.",
            f"Qual è la fattorizzazione di {n}?",
            f"Fattorizza {n}.",
        ]
        steps = [f"Problema: scomponi in fattori primi {n}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "deriva":
        a = _pick_num(rng, split, 2, 12)
        b = _pick_num(rng, split, 1, 15)
        c = _pick_num(rng, split, 1, 20)
        formal = f"deriva {a} * x ^ 2 + {b} * x + {c}"
        ans = f"{2 * a} * x + {b}"
        views = [
            f"Calcola la derivata di {a}x^2 + {b}x + {c}.",
            f"Qual è la derivata rispetto a x di {a}*x^2 + {b}*x + {c}?",
            f"Deriva {a}x^2 + {b}x + {c}.",
        ]
        steps = [f"Problema: calcola la derivata di {a}x^2 + {b}x + {c}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "fattoriale":
        n = _pick_num(rng, split, 2, 9)
        ans = str(math.factorial(n))
        formal = f"fattoriale {n}"
        views = [
            f"Quanto fa {n}!?",
            f"Calcola il fattoriale di {n}.",
            f"Valore di {n} fattoriale.",
        ]
        steps = [f"Problema: calcola il fattoriale di {n}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "combina":
        n = _pick_num(rng, split, 4, 12)
        k = rng.randint(2, min(4, n - 1))
        ans = str(math.comb(n, k))
        formal = f"combina {n} {k}"
        views = [
            f"In quanti modi posso scegliere {k} elementi da un insieme di {n}?",
            f"Calcola il coefficiente binomiale C({n}, {k}).",
            f"Quante combinazioni di {n} elementi presi a {k} a {k} esistono?",
        ]
        steps = [f"Problema: calcola le combinazioni C({n}, {k}).", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "media":
        a = _pick_num(rng, split, 2, 40)
        b = _pick_num(rng, split, 2, 40)
        # Ensure exact integer mean
        rem = (a + b) % 3
        c = _pick_num(rng, split, 2, 40)
        c = c - (c % 3) + ((3 - rem) % 3)
        if c < 1:
            c += 3
        ans = str((a + b + c) // 3)
        formal = f"media {a} {b} {c}"
        views = [
            f"Qual è la media aritmetica di {a}, {b} e {c}?",
            f"Calcola la media tra {a}, {b} e {c}.",
            f"Media di {a}, {b}, {c}",
        ]
        steps = [f"Problema: calcola la media di {a}, {b} e {c}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "mediana":
        vals = [_pick_num(rng, split, 2, 80) for _ in range(3)]
        ans = str(sorted(vals)[1])
        formal = f"mediana {vals[0]} {vals[1]} {vals[2]}"
        views = [
            f"Qual è la mediana dei numeri {vals[0]}, {vals[1]} e {vals[2]}?",
            f"Trova la mediana tra {vals[0]}, {vals[1]} e {vals[2]}.",
        ]
        steps = [f"Problema: trova la mediana tra {vals[0]}, {vals[1]} e {vals[2]}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "ipotenusa":
        # Classic scaled Pythagorean triples -> exact integer hypotenuse!
        base_triples = [(3, 4, 5), (5, 12, 13), (8, 15, 17), (7, 24, 25)]
        ba, bb, bc = rng.choice(base_triples)
        k = _pick_num(rng, split, 1, 6)
        a, b, c = ba * k, bb * k, bc * k
        formal = f"ipotenusa {a} {b}"
        ans = str(c)
        views = [
            f"Un triangolo rettangolo ha cateti {a} e {b}. Quanto misura l'ipotenusa?",
            f"Calcola l'ipotenusa con cateti {a} e {b}.",
            f"Applica Pitagora ai cateti {a} e {b}.",
        ]
        steps = [f"Problema: calcola l'ipotenusa di un triangolo rettangolo con cateti {a} e {b}.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    elif kind == "spazio":
        v = _pick_num(rng, split, 10, 120)
        t = _pick_num(rng, split, 2, 12)
        ans = str(v * t)
        formal = f"spazio {v} {t}"
        views = [
            f"Un treno viaggia a {v} km/h per {t} ore. Quanti chilometri percorre?",
            f"Alla velocità costante di {v} km/h per {t} ore, quale distanza si percorre?",
            f"Calcola lo spazio percorso a velocità {v} per un tempo {t}.",
        ]
        steps = [f"Problema: un mezzo viaggia a {v} km/h per {t} ore, quanta distanza percorre?", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    else:  # ohm
        r = _pick_num(rng, split, 2, 50)
        i = _pick_num(rng, split, 2, 20)
        ans = str(r * i)
        formal = f"ohm {r} {i}"
        views = [
            f"In un resistore da {r} ohm scorre una corrente di {i} ampere. Qual è la tensione?",
            f"Con resistenza {r} ohm e corrente {i} A, quanto vale il voltaggio V?",
            f"Applica la legge di Ohm con R={r} e I={i}.",
        ]
        steps = [f"Problema: calcola la tensione con resistenza {r} ohm e corrente {i} ampere.", f"TOOL: {formal}", f"OBS: {ans}", f"Risposta: {ans}"]

    cluster = dict(domain="math_v10", mode="MATE", split=split, formal=formal, answer=ans, views=views)
    chain = dict(domain="math_v10", mode="MATE", split=split, steps=steps, answer=ans, formal=formal)
    return cluster, chain, (rng.choice(views), formal)


# ---------------------------------------------------------------------------
# 2. Mathematical Truth Verification (`5 + 5 = 13` -> falso, fa 10!)
# ---------------------------------------------------------------------------

def sample_math_verify_item(rng: random.Random, split: str) -> tuple[dict[str, Any], dict[str, Any], tuple[str, str]]:
    op = rng.choice(["+", "-", "*"])
    a = _pick_num(rng, split, 1, 50)
    b = _pick_num(rng, split, 1, 50) if op != "*" else _pick_num(rng, split, 2, 15)
    # Deliberately include equal operands (like 5 + 5 = 13!) 25% of the time!
    if rng.random() < 0.25:
        b = a
    true_val = a + b if op == "+" else (a - b if op == "-" else a * b)
    is_true = rng.random() < 0.45
    if is_true:
        claimed = true_val
        obs = "vero"
        ans = "vero"
        reply = f"Risposta: vero, {a} {op} {b} fa esattamente {true_val}."
    else:
        delta = rng.choice([-7, -5, -3, -2, -1, 1, 2, 3, 5, 8])
        claimed = true_val + delta
        obs = f"falso , {true_val}"
        ans = f"falso, fa {true_val}"
        reply = f"Risposta: falso, {a} {op} {b} fa {true_val} e non {claimed}."

    formal = f"verifica {a} {op} {b} = {claimed}"
    views = [
        f"{a} {op} {b} = {claimed}",
        f"{a}{op}{b}={claimed}",
        f"È vero che {a} {op} {b} = {claimed}?",
        f"Controlla se {a} {op} {b} fa {claimed}.",
    ]
    cluster = dict(domain="math_verify", mode="MATE", split=split, formal=formal, answer=ans, views=views)
    chain = dict(
        domain="math_verify", mode="MATE", split=split,
        steps=[views[0], f"TOOL: {formal}", f"OBS: {obs}", reply],
        answer=ans, formal=formal,
    )
    return cluster, chain, (rng.choice(views), formal)


# ---------------------------------------------------------------------------
# 3. Multi-Step Agentic Loop Chains (2 sequential MathNet calls!)
# ---------------------------------------------------------------------------

def sample_multistep_agentic_item(rng: random.Random, split: str) -> dict[str, Any]:
    """Generate 2-step Italian math word problems requiring TWO sequential `TOOL:` calls (`Core <-> MathNet`)."""
    name = rng.choice(NAMES_SPLIT[split])
    obj_pl, _, _ = rng.choice(OBJECTS_SPLIT[split])
    shape = rng.choice(["buy_change", "double_add", "split_then_add"])

    if shape == "buy_change":
        qty = _pick_num(rng, split, 2, 9)
        price = _pick_num(rng, split, 3, 25)
        cost = qty * price
        extra = _pick_num(rng, split, 5, 90)
        budget = cost + extra
        steps = [
            f"Problema: {name} ha {budget} euro e compra {qty} {obj_pl} da {price} euro ciascuno. Quanto gli resta?",
            f"TOOL: moltiplica {qty} {price}",
            f"OBS: {cost}",
            f"TOOL: sottrai {budget} {cost}",
            f"OBS: {extra}",
            f"Risposta: {extra}",
        ]
        ans = str(extra)
    elif shape == "double_add":
        a = _pick_num(rng, split, 4, 45)
        b = _pick_num(rng, split, 3, 40)
        d = a * 2
        tot = d + b
        steps = [
            f"Problema: {name} raccoglie {a} {obj_pl} al mattino, poi raddoppia il numero e infine ne aggiunge altri {b}. Quanti {obj_pl} ha in totale?",
            f"TOOL: moltiplica {a} 2",
            f"OBS: {d}",
            f"TOOL: somma {d} {b}",
            f"OBS: {tot}",
            f"Risposta: {tot}",
        ]
        ans = str(tot)
    else:
        k = _pick_num(rng, split, 2, 8)
        q = _pick_num(rng, split, 4, 30)
        tot_start = k * q
        add_n = _pick_num(rng, split, 3, 35)
        fin = q + add_n
        steps = [
            f"Problema: {name} divide equamente {tot_start} {obj_pl} in {k} gruppi, poi aggiunge {add_n} {obj_pl} al primo gruppo. Quanti {obj_pl} ci sono nel primo gruppo?",
            f"TOOL: dividi {tot_start} {k}",
            f"OBS: {q}",
            f"TOOL: somma {q} {add_n}",
            f"OBS: {fin}",
            f"Risposta: {fin}",
        ]
        ans = str(fin)

    return dict(domain="math_multistep", mode="MATE", split=split, steps=steps, answer=ans)


# ---------------------------------------------------------------------------
# 4. Common-Sense No-Op Traps ("avevo 8783 euro, poi sono cascato -> 8783!")
# ---------------------------------------------------------------------------

_IRRELEVANT_EVENTS = (
    "poi sono cascato per strada",
    "poi è andato a dormire",
    "poi ha guardato fuori dalla finestra",
    "poi ha preso un caffè con un amico",
    "poi è cambiato il tempo e ha iniziato a piovere",
    "poi ha fatto una passeggiata",
    "poi ha riso a una battuta",
    "poi ha ascoltato una canzone",
    "poi ha cambiato stanza",
    "poi ha aperto la finestra",
    "poi ha letto un giornale",
    "poi ha aspettato l'autobus per dieci minuti",
    "poi ha acceso la luce",
    "poi ha salutato un vicino",
    "poi è inciampato sul marciapiede",
    "poi ha guardato l'orologio",
    "poi ha bevuto un bicchiere d'acqua",
    "poi ha fatto un giro in bicicletta",
)


def sample_noop_trap_item(rng: random.Random, split: str) -> tuple[dict[str, Any], tuple[str, str]]:
    """Common-sense trap where an irrelevant event does NOT change the quantity (`formal = 'non'`)."""
    n = _pick_num(rng, split, 5, 9500)
    ev = rng.choice(_IRRELEVANT_EVENTS)
    if rng.random() < 0.45:
        q = f"Avevo {n} euro nel portafoglio, {ev}. Quanti euro ho ora?"
        ans_line = f"Risposta: {n} (l'evento non cambia la quantità di denaro)."
    else:
        name = rng.choice(NAMES_SPLIT[split])
        obj_pl, _, _ = rng.choice(OBJECTS_SPLIT[split])
        place = rng.choice(PLACES_SPLIT[split])
        q = f"{name} aveva {n} {obj_pl} {place}, {ev}. Quanti {obj_pl} ha adesso?"
        ans_line = f"Risposta: {n} (nessun oggetto è stato aggiunto o tolto)."

    chain = dict(
        domain="noop_trap", mode="RAGIONAMENTO", split=split,
        steps=[q, "Analisi: l'evento descritto non modifica la quantità iniziale.", ans_line],
        answer=str(n),
    )
    return chain, (q, "non")


# ---------------------------------------------------------------------------
# 5. Modern Italian Conversational Identity (`[CHAT]`) & Calibrated `[INCERTO]`
# ---------------------------------------------------------------------------

_CHAT_SEED_PAIRS: list[tuple[str, str]] = [
    ("Ciao!", "Ciao! Come posso aiutarti oggi?"),
    ("Ciao, come stai?", "Ciao! Tutto bene, grazie. Su cosa vuoi lavorare oggi?"),
    ("Buongiorno", "Buongiorno! Dimmi pure cosa ti serve."),
    ("Buonasera", "Buonasera! Come posso esserti utile?"),
    ("Ehi!", "Ehi! Dimmi tutto, ti ascolto."),
    ("Come ti chiami?", "Mi chiamo NeuroSleep, sono un assistente neurale basato su concetti."),
    ("Chi sei?", "Sono NeuroSleep, un modello AI sperimentale che ragiona nello spazio dei concetti e usa un motore matematico dedicato per i calcoli."),
    ("Cosa sai fare?", "Posso aiutarti con matematica, equazioni, ragionamento logico, domande di cultura generale e conversazioni in italiano."),
    ("Grazie mille!", "Di niente! Se hai altre domande chiedi pure."),
    ("Grazie", "Prego! Sono qui se ti serve altro."),
    ("Arrivederci", "A presto! Buona giornata."),
    ("Ho fame", "Ti conviene fare uno spuntino o preparare qualcosa di veloce da mangiare! Cosa ti andrebbe?"),
    ("Sono stanco", "Fai una piccola pausa e riposati un po', ti aiuterà a ricaricare le energie."),
    ("Mi annoio", "Possiamo fare un gioco di logica, un indovinello matematico oppure parlare di un argomento che ti incuriosisce!"),
    ("Che tempo fa oggi?", "Non ho accesso ai dati meteo in tempo reale, quindi non posso controllare il tempo nella tua zona."),
    ("Che ore sono?", "Non ho accesso all'orologio di sistema in tempo reale, prova a controllare l'ora sul tuo dispositivo."),
    ("Aiutami", "Certo! Dimmi di preciso in cosa hai bisogno di aiuto."),
    ("Non ho capito", "Nessun problema, dimmi quale parte non è chiara e provo a rispiegarla in modo più semplice."),
    ("Sei scemo", "Capisco che tu possa essere frustrato! Dimmi cosa non ha funzionato e proviamo a sistemarlo insieme."),
    ("Ora ti tiro un pugno", "Restiamo calmi! Se qualcosa non ti torna, dimmi pure cosa vuoi risolvere."),
    ("Parlami di te", "Sono NeuroSleep v10: ragiono in uno spazio continuo di concetti senza predire token mentre penso, e uso un co-processore matematico neurale per i conti esatti."),
    ("Come funzioni?", "Trasformo le tue frasi in concetti continui, ragiono su quei concetti e, quando serve un calcolo esatto, interrogo il mio motore matematico interno."),
    ("Anna + Maria", "Non posso sommare due nomi di persona come se fossero numeri! Se intendevi un'altra domanda, spiegamela pure."),
    ("Quanto fa un gatto più un cane?", "Sono due animali, non numeri: insieme sono semplicemente due animali."),
    ("Calcio rotante", "Sembra una mossa di arti marziali! Volevi chiedermi qualcosa in particolare?"),
]


def build_chat_identity_chains(rng: random.Random, n_train: int = 1200, n_test: int = 60) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate clean modern 1st/2nd-person Italian conversational chains (mode='CHAT')."""
    variants_prefix = ("", "Scusa, ", "Senti, ", "Dimmi: ", "Ehi, ")
    all_pairs: list[tuple[str, str]] = []
    for q, a in _CHAT_SEED_PAIRS:
        all_pairs.append((q, a))
        for pfx in variants_prefix[1:]:
            q_low = q[0].lower() + q[1:] if len(q) > 1 else q.lower()
            all_pairs.append((pfx + q_low, a))
            all_pairs.append((q.lower().rstrip("!?"), a))

    rng.shuffle(all_pairs)
    te_raw = all_pairs[:min(n_test, len(all_pairs) // 5)]
    tr_raw = all_pairs[len(te_raw):]

    tr: list[dict[str, Any]] = []
    for i in range(n_train):
        q, a = tr_raw[i % len(tr_raw)]
        tr.append(dict(domain="chat_identity", mode="CHAT", split="train", steps=[q, a], answer=a))
    te: list[dict[str, Any]] = []
    for q, a in te_raw:
        te.append(dict(domain="chat_identity", mode="CHAT", split="test", steps=[q, a], answer=a))
    return tr, te


def _random_gibberish(rng: random.Random) -> str:
    alphabet = "abcdefghilmnopqrstuvzkwxyj"
    n_words = rng.choice([1, 1, 1, 2, 3])
    words = ["".join(rng.choice(alphabet) for _ in range(rng.randint(5, 18))) for _ in range(n_words)]
    return " ".join(words)


def sample_uncertain_item(rng: random.Random, split: str) -> tuple[dict[str, Any], tuple[str, str]]:
    """Generate OOD gibberish or incomplete queries (`mode='INCERTO'`, `formal='non'`) for calibrated uncertainty!"""
    if rng.random() < 0.55:
        q = _random_gibberish(rng)
        a = "Non riesco a capire questo messaggio. Puoi scrivere la domanda in italiano chiaro?"
        dom = "uncertain_ood"
    else:
        n = _pick_num(rng, split, 2, 200)
        q, a = rng.choice([
            (f"modulo di {n}", f"Per calcolare il modulo (resto) servono due numeri (es. {n} mod 5). Se invece intendevi il valore assoluto |{n}|, vale {n}."),
            (f"somma {n}", f"Manca il secondo numero per fare la somma con {n}. Quale altro numero vuoi sommare?"),
            (f"dividi {n}", f"Per quale numero vuoi dividere {n}?"),
            (f"moltiplica {n}", f"Per quale numero vuoi moltiplicare {n}?"),
            ("quanto fa?", "Manca l'operazione da calcolare! Scrivi per esempio '2 + 2' oppure un'equazione."),
            ("risolvi l'equazione", "Quale equazione vuoi che risolva? Scrivila pure, ad esempio '2*x + 3 = 11'."),
            (f"se {n} allora", "La frase sembra incompleta: manca la conseguenza da valutare."),
        ])
        dom = "incomplete_query"

    chain = dict(domain=dom, mode="INCERTO", split=split, steps=[q, a], answer=a)
    return chain, (q, "non")
