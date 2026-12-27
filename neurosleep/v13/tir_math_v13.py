"""NeuroSleep v13 — Tool-Integrated Mathematical Reasoning (`<THINK>` + `<PYTHON>` + Live Sandbox `<OBS>`)
AND Pure Conceptual Mathematical Reasoning / Anti-Parrot Proofs (NO calculator needed!).

Key design invariant:
  - The LLM learns **HOW to reason mathematically** (proofs, counterexamples, premise ablation, alien axioms,
    modeling word problems, choosing equations/inequalities/derivatives),
  - AND delegates **exact arithmetic, symbolic algebra, inequalities, radicals, calculus, matrices, physics,
    chemistry, symbol counting, and 2D/3D numerical checks** to our hardened Python/SymPy sandbox (`<PYTHON>...</PYTHON>`).
  - Every `<PYTHON>` training sample is executed LIVE through `run_python_sandbox_v13` so `<OBS>` matches runtime 100%!
"""
from __future__ import annotations

import random
from typing import Any

from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13


# ---------------------------------------------------------------------------
# 1. Pure Conceptual Mathematical Reasoning & Anti-Parrot Proofs (ZERO Python Tool!)
# ---------------------------------------------------------------------------

_CONCEPTUAL_MATH_QA_IT: tuple[tuple[str, str, str], ...] = (
    (
        "Perché non si può dividere per zero?",
        "Dividere a per b significa cercare l'unico numero c tale che b * c = a.",
        "Perché se b = 0 e a != 0, non esiste alcun numero c tale che 0 * c = a (impossibile); se invece a = 0, qualunque numero c soddisfa 0 * c = 0 (forma indeterminata 0/0). Quindi la divisione per zero non è definita.",
    ),
    (
        "Cosa rappresenta geometricamente la derivata di una funzione in un punto?",
        "La derivata è il limite del rapporto incrementale quando h tende a 0.",
        "Geometricamente, la derivata f'(x0) è il coefficiente angolare (la pendenza) della retta tangente al grafico della funzione nel punto x0. Indica il tasso di variazione istantaneo: se è positiva la funzione cresce, se è negativa decresce.",
    ),
    (
        "Quando un'equazione di secondo grado ax^2 + bx + c = 0 non ha soluzioni reali?",
        "Le soluzioni reali dipendono dal segno del discriminante Delta = b^2 - 4ac.",
        "Quando il discriminante Delta = b^2 - 4ac è strettamente negativo (Delta < 0), perché nei numeri reali non esiste la radice quadrata di un numero negativo. In quel caso esistono solo due soluzioni complesse coniugate.",
    ),
    (
        "Perché moltiplicando o dividendo una disequazione per un numero negativo si inverte il verso?",
        "Moltiplicare per -1 riflette la retta reale rispetto allo zero, invertendo l'ordine.",
        "Perché l'operazione di moltiplicare per un numero negativo inverte l'ordine sulla retta reale: ad esempio 2 < 5, ma moltiplicando per -1 si ottiene -2 > -5. Quindi il verso della disequazione va sempre capovolto.",
    ),
    (
        "Che differenza c'è tra un'equazione e un'identità?",
        "Confronto l'insieme dei valori della variabile che rendono vera l'uguaglianza.",
        "Un'identità (come (x + 1)^2 = x^2 + 2x + 1) è vera per tutti i valori della variabile nel dominio, mentre un'equazione (come 2x + 1 = 7) è soddisfatta solo da particolari valori chiamati soluzioni.",
    ),
    (
        "Che legame c'è tra funzione esponenziale e logaritmo?",
        "Sono funzioni inverse l'una dell'altra su domini compatibili.",
        "Il logaritmo in base b è la funzione inversa dell'esponenziale b^x: scrivere y = log_b(x) significa esattamente b^y = x (con b > 0, b != 1 e x > 0).",
    ),
)


def sample_conceptual_math_proof_sft_v13(rng: random.Random) -> dict[str, Any]:
    """Pure conceptual math reasoning & ALL anti-parrot proof controls (NO Python tool!)."""
    kind = rng.choices(
        ["concept_qa", "alpha_parity", "alpha_trans", "premise_ablation", "false_conjecture", "alien_axiom"],
        weights=[22, 16, 14, 16, 16, 16],
    )[0]

    if kind == "concept_qa":
        q, th, ans = rng.choice(_CONCEPTUAL_MATH_QA_IT)
        return {
            "prompt": q,
            "response": f"<THINK> {th} </THINK> {ans}",
            "answerable": True,
            "source": "math_conceptual",
        }

    v1, v2, v3 = rng.choice([("p", "q", "r"), ("a", "b", "c"), ("u", "v", "w"), ("m", "n", "s")])

    if kind == "alpha_parity":
        prompt = f"Dimostra in modo rigoroso che se {v1} e {v2} sono entrambi numeri interi pari, allora anche {v1} + {v2} è pari."
        resp = (
            f"<THINK> Uso la definizione di numero pari: {v1} = 2k e {v2} = 2h con k, h interi, poi raccolgo 2. </THINK> "
            f"Poiché {v1} e {v2} sono pari, esistono due interi k e h tali che {v1} = 2k e {v2} = 2h. "
            f"Sommando otteniamo {v1} + {v2} = 2k + 2h = 2(k + h). Poiché (k + h) è un intero, {v1} + {v2} è un multiplo di 2, quindi è pari. QED."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "alpha_trans":
        rel_txt, rel_sym = rng.choice([("strettamente minore di", "<"), ("un divisore intero positivo di", "divide")])
        prompt = f"Sappiamo che {v1} è {rel_txt} {v2} e che {v2} è {rel_txt} {v3}. Si può dimostrare che {v1} è {rel_txt} {v3}?"
        if rel_sym == "<":
            th = f"La relazione d'ordine {v1} < {v2} e {v2} < {v3} è transitiva: ({v2}-{v1}) > 0 e ({v3}-{v2}) > 0."
            ans = (
                f"Sì: poiché {v1} < {v2} e {v2} < {v3}, le differenze ({v2} - {v1}) e ({v3} - {v2}) sono entrambe positive; "
                f"la loro somma ({v3} - {v1}) è quindi positiva, cioè {v1} < {v3}. QED."
            )
        else:
            th = f"Scrivo {v2} = {v1}*k e {v3} = {v2}*h con k, h interi positivi, poi sostituisco."
            ans = (
                f"Sì: se {v1} divide {v2} allora {v2} = {v1}·k, e se {v2} divide {v3} allora {v3} = {v2}·h = {v1}·(k·h). "
                f"Poiché k·h è un intero positivo, {v1} divide {v3}. QED."
            )
        return {"prompt": prompt, "response": f"<THINK> {th} </THINK> {ans}", "answerable": True, "source": "math_conceptual"}

    if kind == "premise_ablation":
        sub = rng.choice(["missing_pos", "missing_parity", "missing_prime"])
        if sub == "missing_pos":
            prompt = f"Sapendo SOLO che {v1} < {v2} (senza sapere nulla sul segno di {v3}), si può dimostrare che {v1} * {v3} < {v2} * {v3}?"
            resp = (
                f"<THINK> Controllo le ipotesi: manca il segno di {v3}. Se {v3} <= 0 la disuguaglianza fallisce. </THINK> "
                f"No, l'affermazione non è dimostrabile senza un'ipotesi sul segno di {v3}: "
                f"ad esempio con {v1} = 1, {v2} = 2 e {v3} = -1 si ottiene -1 < -2, che è falso (serve {v3} > 0)."
            )
        elif sub == "missing_parity":
            prompt = f"Sapendo SOLO che {v1} è pari (senza sapere se {v2} sia pari o dispari), segue che {v1} + {v2} è pari?"
            resp = (
                f"<THINK> Manca l'ipotesi sulla parità di {v2}: se {v2} è dispari, pari + dispari = dispari. </THINK> "
                f"No, non è dimostrabile perché manca l'ipotesi su {v2}: con {v1} = 2 e {v2} = 3 la somma è 5, che è dispari."
            )
        else:
            prompt = f"Sapendo SOLO che un intero {v1} > 1 divide il prodotto {v2} * {v3}, segue sempre che {v1} divide {v2} oppure {v1} divide {v3}?"
            resp = (
                f"<THINK> Il lemma di Euclide richiede che {v1} sia primo! Se {v1} è composto fallisce. </THINK> "
                f"No, manca l'ipotesi che {v1} sia primo: controesempio {v1} = 6, {v2} = 2, {v3} = 3 (6 divide 6, ma non divide né 2 né 3)."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "false_conjecture":
        sub = rng.choice(["square_mono", "sqrt_add", "sum_primes"])
        if sub == "square_mono":
            prompt = f"È vero che per ogni coppia di numeri reali {v1} < {v2} vale sempre {v1}^2 < {v2}^2?"
            resp = (
                f"<THINK> Verifico con numeri negativi: elevare al quadrato cambia l'ordine per i negativi. </THINK> "
                f"No, è falso! Controesempio: {v1} = -3 e {v2} = 1 soddisfano -3 < 1, ma (-3)^2 = 9 non è minore di 1^2 = 1."
            )
        elif sub == "sqrt_add":
            prompt = f"È vero che per ogni {v1}, {v2} > 0 vale sempre sqrt({v1} + {v2}) = sqrt({v1}) + sqrt({v2})?"
            resp = (
                f"<THINK> Provo un controesempio numerico semplice come {v1}=9, {v2}=16. </THINK> "
                f"No, è falso! Controesempio: con {v1} = 9 e {v2} = 16, sqrt(9 + 16) = sqrt(25) = 5, mentre sqrt(9) + sqrt(16) = 3 + 4 = 7 != 5."
            )
        else:
            prompt = f"È vero che la somma di due numeri primi è sempre un numero pari?"
            resp = (
                "<THINK> Quasi tutti i primi sono dispari, tranne il 2! Controllo 2 + 3. </THINK> "
                "No, è falso! Controesempio: 2 e 3 sono entrambi primi, ma 2 + 3 = 5, che è dispari (vale solo per primi entrambi dispari)."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    # Alien-Axiom World Test (invented operator `★` — zero memorization possible!)
    op = "★"
    id_e = rng.choice(["0", "e"])
    if rng.random() < 0.65:
        prompt = (
            f"Considera un'operazione inventata {op} con soli due assiomi: "
            f"(1) {v1} {op} {v2} = {v2} {op} {v1} (commutatività) e (2) {v1} {op} {id_e} = {v1} (elemento neutro). "
            f"Dimostra che ({v1} {op} {id_e}) {op} {v2} = {v2} {op} {v1}."
        )
        resp = (
            f"<THINK> Applico prima l'assioma (2) dentro la parentesi, poi l'assioma (1). </THINK> "
            f"Per l'assioma (2) abbiamo ({v1} {op} {id_e}) = {v1}, quindi ({v1} {op} {id_e}) {op} {v2} = {v1} {op} {v2}. "
            f"Per l'assioma (1) di commutatività, {v1} {op} {v2} = {v2} {op} {v1}. QED."
        )
    else:
        prompt = (
            f"Considera un'operazione inventata {op} con un SOLO assioma: {v1} {op} {id_e} = {v1}. "
            f"Possiamo dimostrare che {v1} {op} {v2} = {v2} {op} {v1}?"
        )
        resp = (
            f"<THINK> L'unico assioma parla solo dell'elemento neutro {id_e}, non garantisce commutatività. </THINK> "
            f"No, non è dimostrabile: manca l'assioma di commutatività (esistono operazioni non commutative con elemento neutro, come la sottrazione con 0 a destra)."
        )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}


# ---------------------------------------------------------------------------
# 2. Tool-Integrated Math/Science/Word-Problems (`<THINK>` + `<PYTHON>` + LIVE `<OBS>`)
# ---------------------------------------------------------------------------

def _tir_row(prompt: str, think: str, py_code: str, answer_fn) -> dict[str, Any]:
    """Execute `py_code` LIVE through `run_python_sandbox_v13` so `<OBS>` matches runtime 100% bit-for-bit!"""
    res = run_python_sandbox_v13(py_code)
    assert res.ok and res.output, f"TIR generator produced failing sandbox snippet: {py_code} -> {res.error}"
    obs = res.output
    final_ans = answer_fn(obs)
    response = f"<THINK> {think} </THINK> <PYTHON> {py_code} </PYTHON> <OBS> {obs} </OBS> {final_ans}"
    return {"prompt": prompt, "response": response, "answerable": True, "source": "tir_python"}


def sample_tir_math_sft_v13(rng: random.Random) -> dict[str, Any]:
    """Sample a Tool-Integrated Reasoning example verified LIVE in `run_python_sandbox_v13`."""
    kind = rng.choices(
        [
            "arith_exact", "eq_linear", "eq_quad", "eq_cubic", "eq_system",
            "ineq", "radical", "calculus", "matrix",
            "word_problem", "physics_chem", "count_symbols", "spatial_3d",
        ],
        weights=[12, 9, 10, 7, 6, 9, 7, 9, 5, 11, 7, 4, 4],
    )[0]

    if kind == "arith_exact":
        sub = rng.choice(["add_big", "mul_big", "expr_prec", "frac_exact"])
        if sub == "add_big":
            a, b = rng.randint(100, 9999), rng.randint(100, 9999)
            op = rng.choice(["+", "-"])
            prompt = rng.choice([f"{a}{op}{b}", f"Quanto fa {a} {op} {b}?", f"Calcola {a}{op}{b}"])
            return _tir_row(prompt, "Calcolo aritmetico esatto: delego a Python.", f"{a} {op} {b}", lambda o: f"Il risultato esatto è {o}.")
        if sub == "mul_big":
            a, b = rng.randint(12, 999), rng.randint(12, 999)
            prompt = rng.choice([f"quanto fa {a}*{b}?", f"Calcola {a} * {b}"])
            return _tir_row(prompt, "Moltiplicazione a più cifre: uso Python per zero errori.", f"{a} * {b}", lambda o: f"Il prodotto esatto è {o}.")
        if sub == "expr_prec":
            a, b, c, d = rng.randint(2, 25), rng.randint(2, 20), rng.randint(2, 40), rng.randint(1, 30)
            prompt = f"Quanto fa {a}+{b}*{c}-{d}?"
            return _tir_row(prompt, "Rispetto la precedenza della moltiplicazione usando Python.", f"{a} + {b} * {c} - {d}", lambda o: f"Rispettando la precedenza degli operatori, il risultato è {o}.")
        n1, d1, n2, d2 = rng.randint(1, 9), rng.randint(2, 12), rng.randint(1, 9), rng.randint(2, 12)
        prompt = f"Somma le frazioni {n1}/{d1} + {n2}/{d2} in forma ridotta."
        return _tir_row(prompt, "Uso Fraction in Python per il risultato frazionario esatto.", f"Fraction({n1}, {d1}) + Fraction({n2}, {d2})", lambda o: f"La somma ridotta ai minimi termini è {o}.")

    if kind == "eq_linear":
        a = rng.randint(2, 12)
        b = rng.randint(-20, 20)
        c = rng.randint(-30, 30)
        expr_str = f"{a}*x + {b} = {c}" if b >= 0 else f"{a}*x - {abs(b)} = {c}"
        prompt = rng.choice([f"Risolvi {expr_str}", f"Trova x in {expr_str.replace(' ', '')}"])
        return _tir_row(prompt, f"Equazione lineare in x: imposto Eq({a}*x + {b}, {c}) in SymPy.", f"solve(Eq({a}*x + {b}, {c}), x)", lambda o: f"La soluzione dell'equazione è x = {o.strip('[]')}.")

    if kind == "eq_quad":
        sub = rng.choice(["pure", "general", "no_real"])
        if sub == "pure":
            r = rng.randint(1, 15)
            prompt = rng.choice([f"x^2-{r*r}=0", f"Risolvi x^2 - {r*r} = 0"])
            return _tir_row(prompt, f"Equazione quadratica pura x^2 - {r*r} = 0: uso solve in SymPy.", f"solve(Eq(x**2 - {r*r}, 0), x)", lambda o: f"Le soluzioni reali sono {o}.")
        if sub == "general":
            r1, r2 = rng.randint(-9, 9), rng.randint(-9, 9)
            b = -(r1 + r2)
            c = r1 * r2
            prompt = f"Risolvi l'equazione di secondo grado x^2 + ({b})*x + ({c}) = 0"
            return _tir_row(prompt, "Equazione di secondo grado: calcolo le radici reali con SymPy.", f"solve(Eq(x**2 + ({b})*x + ({c}), 0), x)", lambda o: f"Le soluzioni sono x in {o}.")
        c = rng.randint(1, 20)
        prompt = f"Trova le soluzioni reali di x^2 + {c} = 0"
        return _tir_row(prompt, f"x^2 = -{c} < 0: verifico le soluzioni reali con solveset su Reals.", f"solveset(Eq(x**2 + {c}, 0), x, domain=Reals)", lambda o: f"Non esistono soluzioni reali (insieme delle soluzioni reali: {o}).")

    if kind == "eq_cubic":
        a = rng.choice([1, 2, 3])
        b = rng.randint(1, 20)
        c = b + rng.randint(2, 30)
        prompt = f"Risolvi nei reali {a}*x^3 + {b} = {c}" if a > 1 else f"Risolvi nei reali x^3 + {b} = {c}"
        code = f"sol = solve(Eq({a}*x**3 + {b}, {c}), x); print(sol[0], '~', round(float(N(sol[0])), 4))"
        return _tir_row(prompt, f"Isolo x^3 = ({c}-{b})/{a} ed estraggo la radice cubica reale con SymPy.", code, lambda o: f"La soluzione reale è x = {o}.")

    if kind == "eq_system":
        x0, y0 = rng.randint(-6, 8), rng.randint(-6, 8)
        a1, b1 = rng.randint(1, 5), rng.randint(1, 5)
        a2, b2 = rng.randint(1, 5), -rng.randint(1, 5)
        c1 = a1 * x0 + b1 * y0
        c2 = a2 * x0 + b2 * y0
        prompt = f"Risolvi il sistema: {a1}x + {b1}y = {c1} e {a2}x + ({b2})y = {c2}"
        code = f"solve([Eq({a1}*x + {b1}*y, {c1}), Eq({a2}*x + ({b2})*y, {c2})], (x, y))"
        return _tir_row(prompt, "Sistema lineare 2x2: uso solve di SymPy per trovare (x, y).", code, lambda o: f"La soluzione del sistema è {o}.")

    if kind == "ineq":
        sub = rng.choice(["quad_gt", "quad_lt", "lin_neg"])
        if sub == "quad_gt":
            r = rng.randint(2, 12)
            prompt = rng.choice([f"risolvi la x^2>{r*r}", f"Risolvi la disequazione x^2 > {r*r}"])
            return _tir_row(prompt, f"Disequazione di secondo grado x^2 > {r*r}: uso reduce_inequalities in SymPy.", f"reduce_inequalities(x**2 > {r*r}, x)", lambda o: f"L'insieme delle soluzioni è {o}.")
        if sub == "quad_lt":
            r = rng.randint(2, 12)
            prompt = f"Risolvi la disequazione x^2 < {r*r}"
            return _tir_row(prompt, f"Disequazione quadratica x^2 < {r*r}: calcolo l'intervallo con SymPy.", f"reduce_inequalities(x**2 < {r*r}, x)", lambda o: f"L'intervallo soluzione è {o}.")
        a = -rng.randint(2, 9)
        b = rng.randint(-15, 15)
        c = rng.randint(-15, 15)
        prompt = f"Risolvi la disequazione {a}*x + ({b}) > {c}"
        return _tir_row(prompt, "Coefficiente negativo su x (il verso si inverte): verifico con reduce_inequalities.", f"reduce_inequalities({a}*x + ({b}) > {c}, x)", lambda o: f"La soluzione della disequazione è {o}.")

    if kind == "radical":
        k = rng.randint(2, 7)
        sf = rng.choice([2, 3, 5, 6, 7])
        rad = k * k * sf
        prompt = rng.choice([f"Semplifica la radice quadrata di {rad}", f"Quanto vale sqrt({rad}) in forma esatta?"])
        return _tir_row(prompt, f"Scompongo {rad} per estrarre i fattori quadrati perfetti con SymPy.", f"simplify(sqrt({rad}))", lambda o: f"In forma semplificata esatta vale {o}.")

    if kind == "calculus":
        sub = rng.choice(["d_ln", "d_sin", "d_poly", "int_poly", "lim"])
        k = rng.randint(1, 6)
        if sub == "d_ln":
            prompt = rng.choice(["derivata di log(x)", f"Calcola la derivata di {k}*ln(x)"])
            expr = "ln(x)" if "log(x)" in prompt else f"{k}*ln(x)"
            return _tir_row(prompt, f"Calcolo la derivata prima di {expr} rispetto a x con SymPy.", f"diff({expr}, x)", lambda o: f"La derivata è {o}.")
        if sub == "d_sin":
            fn = rng.choice(["sin", "cos", "exp"])
            prompt = f"Calcola la derivata di {fn}({k}*x)"
            return _tir_row(prompt, f"Applico la regola della catena su {fn}({k}*x) via SymPy.", f"diff({fn}({k}*x), x)", lambda o: f"La derivata è {o}.")
        if sub == "d_poly":
            a, b, p = rng.randint(2, 7), rng.randint(1, 9), rng.randint(2, 5)
            prompt = f"Calcola la derivata di {a}*x^{p} + {b}*x"
            return _tir_row(prompt, "Derivata di polinomio: uso diff in SymPy.", f"diff({a}*x**{p} + {b}*x, x)", lambda o: f"La derivata è {o}.")
        if sub == "int_poly":
            a, p = rng.randint(1, 6), rng.randint(1, 4)
            coef = a * (p + 1)
            prompt = f"Calcola l'integrale indefinito di {coef}*x^{p} dx"
            return _tir_row(prompt, "Integro il monomio con SymPy e aggiungo la costante + C.", f"integrate({coef}*x**{p}, x)", lambda o: f"L'integrale indefinito è {o} + C.")
        a = rng.randint(2, 8)
        prompt = f"Calcola il limite per x -> 0 di sin({a}*x) / x"
        return _tir_row(prompt, "Limite notevole di sin(ax)/x per x->0: verifico con limit in SymPy.", f"limit(sin({a}*x)/x, x, 0)", lambda o: f"Il limite vale esattamente {o}.")

    if kind == "matrix":
        a, b, c, d = [rng.randint(-8, 9) for _ in range(4)]
        prompt = f"Calcola il determinante della matrice [[{a}, {b}], [{c}, {d}]]"
        return _tir_row(prompt, "Determinante 2x2 (a*d - b*c): calcolo esatto con Matrix.det().", f"Matrix([[{a}, {b}], [{c}, {d}]]).det()", lambda o: f"Il determinante della matrice è {o}.")

    if kind == "word_problem":
        sub = rng.choice(["train", "shop", "rect", "percent"])
        if sub == "train":
            v = rng.choice([60, 80, 90, 110, 120, 150])
            t_h = rng.choice([1.5, 2, 2.5, 3, 3.5, 4])
            prompt = f"Un treno viaggia a velocità costante di {v} km/h per {t_h} ore. Quanti chilometri percorre?"
            return _tir_row(prompt, f"Moto rettilineo uniforme: distanza s = v * t = {v} * {t_h}.", f"{v} * {t_h}", lambda o: f"Il treno percorre {o} km.")
        if sub == "shop":
            q, p = rng.randint(2, 9), rng.randint(3, 19)
            paid = q * p + rng.randint(3, 35)
            prompt = f"Compri {q} quaderni da {p} euro ciascuno e paghi con {paid} euro. Quanto resto ricevi?"
            return _tir_row(prompt, f"Spesa = {q} * {p}; resto = {paid} - spesa.", f"{paid} - {q} * {p}", lambda o: f"Ricevi {o} euro di resto.")
        if sub == "rect":
            h = rng.randint(3, 15)
            k = rng.choice([2, 3])
            perim = 2 * (h + k * h)
            prompt = f"Un rettangolo ha la base pari a {k} volte l'altezza e perimetro {perim} cm. Qual è la sua area?"
            code = f"h = solve(Eq(2*(x + {k}*x), {perim}), x)[0]; print(f'h={{h}}, b={{{k}*h}}, area={{h*{k}*h}}')"
            return _tir_row(prompt, f"Imposto 2*(h + {k}*h) = {perim}, trovo h e poi calcolo area = b * h.", code, lambda o: f"Risolvendo per l'altezza e la base otteniamo: {o} cm².")
        price = rng.choice([40, 60, 80, 120, 150, 200, 250])
        disc = rng.choice([10, 15, 20, 25, 30])
        prompt = f"Un articolo costa {price} euro ed è scontato del {disc}%. Quanto costa dopo lo sconto?"
        return _tir_row(prompt, f"Applico lo sconto del {disc}%: prezzo_finale = {price} * (1 - {disc}/100).", f"round({price} * (1 - {disc}/100), 2)", lambda o: f"Il prezzo finale scontato è {o} euro.")

    if kind == "physics_chem":
        sub = rng.choice(["ke", "ohm", "moles", "dilution"])
        if sub == "ke":
            m, v = rng.choice([2, 4, 6, 10, 12, 20]), rng.randint(2, 18)
            prompt = f"Un corpo di massa {m} kg si muove a {v} m/s. Qual è la sua energia cinetica?"
            return _tir_row(prompt, "Energia cinetica Ec = 0.5 * m * v^2 in joule.", f"Rational(1, 2) * {m} * {v}**2", lambda o: f"L'energia cinetica è {o} J.")
        if sub == "ohm":
            r, i = rng.randint(4, 50), rng.randint(2, 15)
            prompt = f"In un resistore da {r} ohm passa una corrente di {i} A. Qual è la tensione?"
            return _tir_row(prompt, "Legge di Ohm: V = R * I.", f"{r} * {i}", lambda o: f"La tensione ai capi del resistore è {o} V.")
        if sub == "moles":
            comp, mm = rng.choice([("H2O", 18), ("CO2", 44), ("NaCl", 58), ("CH4", 16)])
            n_m = rng.randint(1, 10)
            mass = n_m * mm
            prompt = f"Quante moli ci sono in {mass} g di {comp} (massa molare {mm} g/mol)?"
            return _tir_row(prompt, f"Moli n = massa / massa_molare = {mass} / {mm}.", f"Fraction({mass}, {mm})", lambda o: f"Ci sono esattamente {o} moli di {comp}.")
        c1, v1 = rng.randint(2, 8), rng.randint(1, 5)
        v2 = v1 * rng.choice([2, 4, 5])
        prompt = f"Diluisco {v1} L di una soluzione {c1} M fino a un volume finale di {v2} L. Qual è la nuova molarità?"
        return _tir_row(prompt, "Conservazione delle moli: C1 * V1 = C2 * V2 -> C2 = C1 * V1 / V2.", f"Fraction({c1} * {v1}, {v2})", lambda o: f"La nuova molarità è {o} M.")

    if kind == "count_symbols":
        sym = rng.choice(["+", ".", "*", "-", "?"])
        cnt = rng.randint(4, 28)
        s = sym * cnt
        prompt = rng.choice([f"conta i simboli: {s}", f"Quanti caratteri ci sono in {s}?"])
        return _tir_row(prompt, "Per contare caratteri ripetuti senza errori uso len() in Python.", f"len({s!r})", lambda o: f"Ci sono esattamente {o} simboli '{sym}'.")

    # spatial_3d box-fit packing!
    b = [rng.randint(2, 12) for _ in range(3)]
    c = [rng.randint(3, 14) for _ in range(3)]
    prompt = f"Una scatola di dimensioni {b[0]}x{b[1]}x{b[2]} cm entra dentro un contenitore {c[0]}x{c[1]}x{c[2]} cm (potendola ruotare liberamente)?"
    code = f"all(x <= y for x, y in zip(sorted({b}), sorted({c})))"
    return _tir_row(
        prompt,
        "Un parallelepipedo ruotato entra in un altro se e solo se le sue dimensioni ordinate sono tutte <= di quelle ordinate del contenitore.",
        code,
        lambda o: ("Sì, ruotandola opportunamente la scatola entra nel contenitore." if o == "True" else "No, anche ruotandola la scatola non entra nel contenitore."),
    )


# ---------------------------------------------------------------------------
# 3. Python-Tool Protected DPO Pairs (`>= 50%` `<PYTHON>` pairs!)
# ---------------------------------------------------------------------------

def build_dpo_pairs_v13(count: int = 1000, seed: int = 130) -> list[dict[str, str]]:
    """Build DPO pairs protecting `<PYTHON>` tool use, exact math, anti-unwanted-tool, Italian quality & Python coding."""
    from neurosleep.v12.python_code_v12 import sample_python_dpo_pair_v12

    rng = random.Random(seed)
    pairs: list[dict[str, str]] = []
    static_non_tool = [
        ("dimmi un numero qualsiasi da 1 a 10", "Scelgo il 7.", "<PYTHON> 10 - 1 </PYTHON> <OBS> 9 </OBS> Il risultato è 9."),
        ("non risolvere 3+3", "Nessun problema, lascio da parte 3+3 senza calcolarlo.", "<PYTHON> 3 + 3 </PYTHON> <OBS> 6 </OBS> Il risultato è 6."),
        ("mi parli della bibbia?", "La Bibbia è la raccolta di testi sacri dell'ebraismo e del cristianesimo, divisa per i cristiani in Antico e Nuovo Testamento.", "La bibbia è un'opera teatrale in tre atti di Giuseppe Verdi."),
        ("dove si trova l'italia?", "L'Italia è una penisola dell'Europa meridionale nel Mar Mediterraneo, a sud dell'Austria e a nord della Libia, con capitale Roma.", "L'unità è un'unità di misura della potenza."),
        ("in che anno è avvenuta l'unità d'italia?", "L'Unità d'Italia è avvenuta il 17 marzo 1861.", "15 anni."),
    ]

    for i in range(count):
        if i % 2 == 0:
            kind = rng.choice(["big_arith", "quad_ineq", "quad_eq", "deriv_ln", "count_sym"])
            if kind == "big_arith":
                a, b = rng.randint(120, 999), rng.randint(120, 999)
                ans = a * b
                pairs.append({
                    "prompt": f"quanto fa {a}*{b}?",
                    "chosen": f"<THINK> Moltiplicazione grande: uso Python. </THINK> <PYTHON> {a} * {b} </PYTHON> <OBS> {ans} </OBS> Il risultato esatto è {ans}.",
                    "rejected": f"Il risultato è {ans + rng.choice([-13, 17, 100])}.",
                })
            elif kind == "quad_ineq":
                r = rng.randint(2, 9)
                pairs.append({
                    "prompt": f"risolvi la x^2>{r*r}",
                    "chosen": f"<THINK> Disequazione quadratica: uso reduce_inequalities. </THINK> <PYTHON> reduce_inequalities(x**2 > {r*r}, x) </PYTHON> <OBS> (-oo < x) & (x < -{r}) | (({r} < x) & (x < oo)) </OBS> Le soluzioni sono x < -{r} oppure x > {r}.",
                    "rejected": f"<PYTHON> diff(x**2, x) </PYTHON> <OBS> 2*x </OBS> La derivata è 2.",
                })
            elif kind == "quad_eq":
                r = rng.randint(1, 9)
                pairs.append({
                    "prompt": f"x^2-{r*r}=0",
                    "chosen": f"<THINK> Equazione di secondo grado: uso solve. </THINK> <PYTHON> solve(Eq(x**2 - {r*r}, 0), x) </PYTHON> <OBS> [-{r}, {r}] </OBS> Le soluzioni sono -{r} e {r}.",
                    "rejected": f"Le soluzioni sono x = {r} e x = {r}.",
                })
            elif kind == "deriv_ln":
                pairs.append({
                    "prompt": "derivata di log(x)",
                    "chosen": "<THINK> Calcolo la derivata del logaritmo naturale con SymPy. </THINK> <PYTHON> diff(ln(x), x) </PYTHON> <OBS> 1/x </OBS> La derivata di ln(x) è 1/x.",
                    "rejected": "Il logaritmo è un tipo di log che studia il log in questione.",
                })
            else:
                cnt = rng.randint(7, 18)
                s = "+" * cnt
                pairs.append({
                    "prompt": f"conta i simboli: {s}",
                    "chosen": f"<THINK> Uso len() in Python per contare esattamente. </THINK> <PYTHON> len({s!r}) </PYTHON> <OBS> {cnt} </OBS> Ci sono esattamente {cnt} simboli '+'.",
                    "rejected": f"Ci sono {cnt - 2} simboli.",
                })
        else:
            if rng.random() < 0.30:
                pairs.append(sample_python_dpo_pair_v12(rng))
            else:
                p, c, rj = rng.choice(static_non_tool)
                pairs.append({"prompt": p, "chosen": c, "rejected": rj})
    return pairs
