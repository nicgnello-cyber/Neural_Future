"""NeuroSleep v13 — Math & Logical Reasoning Expansion Pack (100% Live-Verified in SymPy Sandbox!).

Closes every major math & logic gap for Italian high-school / early-university + real-world reasoning:
  A. **7 Advanced TIR Math/Logic Families (`sample_advanced_tir_math_v13`, LIVE `<PYTHON>` + `<OBS>`):**
     1. Absolute value & Exponentials (`|x - a| = b`, `|x - a| < b`, `2^x = k`, `exp(k*x) = c`)
     2. Euclidean & Analytic Geometry (distance, line through 2 points, parabola vertex, circle, 3D cylinder/sphere, Pythagoras)
     3. Probability, Combinatorics & Statistics (`binomial`, `factorial`, dice/urns, simple Bayes, `mean`/`median`/`stdev`)
     4. Trigonometry & Complex Numbers (deg<->rad, notable angles, `sin^2+cos^2=1`, `a + b*I` modulus/conjugate/product)
     5. Compact Function Study (C.E. -> zeros -> derivative -> critical points & max/min via 2nd derivative)
     6. Number Theory & Sequences (`primefactors`, `gcd`/`lcm`, modular arithmetic, arithmetic/geometric progressions)
     7. 4-Element Constraint / Zebra Ordering Puzzle verified via `permutations` in `<PYTHON>`!
  B. **7 Advanced Pure Logic & Proof Families (`sample_advanced_logic_and_proofs_v13`, ZERO calculator!):**
     1. Modus Tollens & Contrapositive (`P -> Q`, `not Q` => `not P`)
     2. Quantifier Negation (`not (forall x, P(x))` <=> `exists x, not P(x)`)
     3. De Morgan's Laws (`not (A and B)` <=> `(not A) or (not B)`)
     4. Knights & Knaves (case analysis in `<THINK>`)
     5. Logical & Probabilistic Fallacies (correlation != causation, gambler's fallacy, `+p%` then `-p%` asymmetry!)
     6. Mathematical Induction & Proof by Contradiction (`sqrt(2)` irrational, infinitely many primes, sum `1..n`)
     7. Impossible / Underdetermined Anti-Parrot Problems (triangle inequality `3, 4, 10` impossible; area-only perimeter!)
"""
from __future__ import annotations

import random
from typing import Any

from neurosleep.v13.python_sandbox_v13 import run_python_sandbox_v13


# ---------------------------------------------------------------------------
# 1. Curated Pretraining Reference Docs (Advanced Math & Formal Logic in Italian)
# ---------------------------------------------------------------------------

CURATED_ADVANCED_MATH_LOGIC_DOCS_V13: tuple[str, ...] = (
    (
        "Valore assoluto ed equazioni/disequazioni esponenziali: il valore assoluto `|A(x)|` è sempre `>= 0`. "
        "Quindi `|x - a| = b` con `b < 0` è impossibile; con `b >= 0` equivale a `x - a = b` oppure `x - a = -b`. "
        "La disequazione `|x - a| < b` (con `b > 0`) equivale all'intervallo interno `a - b < x < a + b`. "
        "Un'equazione esponenziale `a^x = c` (con `a > 0, a != 1`) ha soluzione reale solo per `c > 0`, data da `x = ln(c) / ln(a)`."
    ),
    (
        "Geometria analitica ed euclidea essenziale: la distanza tra due punti `(x1, y1)` e `(x2, y2)` è `sqrt((x2-x1)^2 + (y2-y1)^2)`. "
        "La retta passante per due punti con `x1 != x2` ha coefficiente angolare `m = (y2 - y1) / (x2 - x1)`. "
        "Una parabola `y = a*x^2 + b*x + c` ha vertice di ascissa `x_v = -b / (2*a)`. "
        "Condizione necessaria e sufficiente perché tre segmenti `a, b, c > 0` formino un triangolo è la disuguaglianza triangolare: la somma di due lati qualsiasi deve essere strettamente maggiore del terzo (`a + b > c`, `a + c > b`, `b + c > a`)."
    ),
    (
        "Probabilità, combinatoria e statistica: il numero di permutazioni di `n` elementi distinti è `n!` (`factorial(n)`), mentre il numero di combinazioni di `k` elementi scelti tra `n` senza ordine è il coefficiente binomiale `C(n, k) = n! / (k!*(n-k)!)` (`binomial(n, k)`). "
        "Per eventi indipendenti (come lanci successivi di una moneta equa o di un dado), gli esiti passati non influenzano i lanci futuri (evitare la fallacia del giocatore). "
        "Il teorema di Bayes aggiorna la probabilità condizionata: `P(A|B) = P(B|A) * P(A) / P(B)`."
    ),
    (
        "Trigonometria, numeri complessi e studio di funzione: l'identità fondamentale lega seno e coseno (`sin(x)^2 + cos(x)^2 = 1`); "
        "per convertire gradi in radianti si moltiplica per `pi / 180`. Un numero complesso `z = a + b*i` ha coniugato `a - b*i` e modulo `|z| = sqrt(a^2 + b^2)`. "
        "Lo studio di funzione segue un ordine preciso: (1) Dominio / C.E., (2) Zeri e segno, (3) Limiti agli estremi, (4) Derivata prima `f'(x)` per crescenza e punti critici, (5) Derivata seconda `f''(x)` per concavità e conferma di massimi (`f'' < 0`) o minimi (`f'' > 0`)."
    ),
    (
        "Tecniche di dimostrazione e logica proposizionale: nella dimostrazione per induzione si verifica il caso base (es. `n = 1`) e poi si dimostra che l'ipotesi per `n` implica la tesi per `n + 1`. "
        "Nella dimostrazione per assurdo si assume vera la negazione della tesi e si deriva una contraddizione (come nell'irrazionalità di `sqrt(2)` o nell'infinità dei numeri primi di Euclide). "
        "In logica proposizionale: da `P -> Q` e `non Q` segue `non P` (Modus Tollens / contronominale); per le leggi di De Morgan `non (A e B)` equivale a `(non A) o (non B)`; "
        "la negazione di 'tutti gli x soddisfano P(x)' (`∀x P(x)`) è 'esiste almeno un x che non soddisfa P(x)' (`∃x non P(x)`), NON 'nessuno soddisfa P(x)'."
    ),
)


def build_curated_advanced_math_logic_docs_v13() -> list[str]:
    return list(CURATED_ADVANCED_MATH_LOGIC_DOCS_V13)


# ---------------------------------------------------------------------------
# 2. 7 Advanced TIR Math/Logic Families (LIVE Sandbox Verified!)
# ---------------------------------------------------------------------------

def _live_tir(prompt: str, think: str, py_code: str, answer_fn, subsource: str) -> dict[str, Any]:
    res = run_python_sandbox_v13(py_code)
    assert res.ok and res.output, f"Advanced TIR sandbox error ({subsource}): {py_code} -> {res.error}"
    obs = res.output
    resp = f"<THINK> {think} </THINK> <PYTHON> {py_code} </PYTHON> <OBS> {obs} </OBS> {answer_fn(obs)}"
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "tir_python", "subsource": subsource}


def sample_advanced_tir_math_v13(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice([
        "abs_exp",
        "geometry_analytic",
        "prob_comb_stat",
        "trig_complex",
        "function_study",
        "numtheory_seq",
        "logic_zebra_py",
    ])

    if kind == "abs_exp":
        sub = rng.choice(["abs_eq", "abs_imp", "abs_ineq", "exp_eq"])
        a = rng.randint(1, 10)
        b = rng.randint(1, 9)
        if sub == "abs_eq":
            prompt = f"Risolvi l'equazione con valore assoluto |x - {a}| = {b}"
            code = f"solveset(Eq(Abs(x - {a}), {b}), x, domain=Reals)"
            return _live_tir(
                prompt,
                f"Poiché {b} >= 0, |x - {a}| = {b} ha due rami: x - {a} = {b} oppure x - {a} = -{b}. Verifico con SymPy.",
                code,
                lambda o: f"Le soluzioni reali dell'equazione sono {o}.",
                "tir_abs_exp",
            )
        if sub == "abs_imp":
            prompt = f"Risolvi nei reali |x - {a}| = -{b}"
            code = f"solveset(Eq(Abs(x - {a}), -{b}), x, domain=Reals)"
            return _live_tir(
                prompt,
                f"Il valore assoluto è sempre >= 0, mentre -{b} < 0: nessuna soluzione reale.",
                code,
                lambda o: f"Impossibile nei reali (insieme soluzioni: {o}), perché un valore assoluto non può mai essere negativo.",
                "tir_abs_exp",
            )
        if sub == "abs_ineq":
            prompt = f"Risolvi la disequazione con valore assoluto |x - {a}| < {b}"
            code = f"reduce_inequalities(Abs(x - {a}) < {b}, x)"
            return _live_tir(
                prompt,
                f"|x - {a}| < {b} equivale a -{b} < x - {a} < {b}. Calcolo l'intervallo esatto con SymPy.",
                code,
                lambda o: f"L'intervallo soluzione è {o}.",
                "tir_abs_exp",
            )
        base = rng.choice([2, 3, 5])
        exp_val = rng.randint(2, 5)
        rhs = base ** exp_val
        prompt = f"Risolvi l'equazione esponenziale {base}^x = {rhs}"
        code = f"solve(Eq({base}**x, {rhs}), x)"
        return _live_tir(
            prompt,
            f"Equazione esponenziale con {rhs} > 0: riscrivo {rhs} come potenza di {base} (o applico il logaritmo).",
            code,
            lambda o: f"La soluzione esatta è x = {o.strip('[]')}.",
            "tir_abs_exp",
        )

    if kind == "geometry_analytic":
        sub = rng.choice(["dist_2d", "line_2pts", "parabola_vertex", "pythagoras", "cylinder_vol"])
        if sub == "dist_2d":
            x1, y1 = rng.randint(-5, 5), rng.randint(-5, 5)
            dx, dy = rng.choice([(3, 4), (5, 12), (6, 8), (2, 4), (1, 3)])
            x2, y2 = x1 + dx, y1 + dy
            prompt = f"Calcola la distanza esatta nel piano cartesiano tra i punti A({x1}, {y1}) e B({x2}, {y2})."
            code = f"simplify(sqrt(({x2} - ({x1}))**2 + ({y2} - ({y1}))**2))"
            return _live_tir(prompt, "Uso la formula della distanza euclidea sqrt((x2-x1)^2 + (y2-y1)^2).", code, lambda o: f"La distanza tra A e B è {o}.", "tir_geometry")
        if sub == "line_2pts":
            x1, y1 = rng.randint(-4, 4), rng.randint(-4, 6)
            dx = rng.randint(1, 5)
            m = rng.randint(-3, 4)
            x2, y2 = x1 + dx, y1 + m * dx
            prompt = f"Trova l'equazione della retta y = mx + q passante per A({x1}, {y1}) e B({x2}, {y2})."
            code = f"m = Rational({y2} - ({y1}), {x2} - ({x1})); q = {y1} - m * ({x1}); print(f'y = {{m}}*x + ({{q}})')"
            return _live_tir(prompt, "Calcolo il coefficiente angolare m = (y2-y1)/(x2-x1) e poi l'intercetta q = y1 - m*x1.", code, lambda o: f"L'equazione della retta è {o}.", "tir_geometry")
        if sub == "parabola_vertex":
            a = rng.choice([1, 2, -1, -2])
            xv = rng.randint(-5, 5)
            yv = rng.randint(-6, 8)
            b = -2 * a * xv
            c = a * xv * xv + yv
            prompt = f"Trova le coordinate del vertice della parabola y = ({a})*x^2 + ({b})*x + ({c})."
            code = f"xv = Rational(-({b}), 2 * ({a})); yv = ({a})*xv**2 + ({b})*xv + ({c}); print((xv, yv))"
            return _live_tir(prompt, "L'ascissa del vertice è x_v = -b / (2a), poi sostituisco nella parabola per y_v.", code, lambda o: f"Il vertice della parabola si trova nel punto V = {o}.", "tir_geometry")
        if sub == "pythagoras":
            c1, c2 = rng.choice([(3, 4), (5, 12), (8, 15), (6, 8), (4, 6)])
            prompt = f"Un triangolo rettangolo ha cateti lunghi {c1} cm e {c2} cm. Quanto misura l'ipotenusa?"
            code = f"simplify(sqrt({c1}**2 + {c2}**2))"
            return _live_tir(prompt, "Applico il teorema di Pitagora: ipotenusa = sqrt(c1^2 + c2^2).", code, lambda o: f"L'ipotenusa misura {o} cm.", "tir_geometry")
        r, h = rng.randint(2, 9), rng.randint(3, 12)
        prompt = f"Calcola il volume esatto (in funzione di pi) di un cilindro con raggio {r} cm e altezza {h} cm."
        code = f"pi * {r}**2 * {h}"
        return _live_tir(prompt, "Volume del cilindro V = pi * r^2 * h.", code, lambda o: f"Il volume esatto del cilindro è {o} cm³.", "tir_geometry")

    if kind == "prob_comb_stat":
        sub = rng.choice(["comb", "perm", "dice_prob", "bayes_med", "stats_list"])
        if sub == "comb":
            n_val = rng.randint(5, 12)
            k_val = rng.randint(2, min(5, n_val - 1))
            prompt = f"In quanti modi diversi si può scegliere una squadra di {k_val} persone da un gruppo di {n_val} (senza ordine)?"
            code = f"binomial({n_val}, {k_val})"
            return _live_tir(prompt, f"L'ordine non conta: uso il coefficiente binomiale C({n_val}, {k_val}).", code, lambda o: f"Ci sono esattamente {o} combinazioni possibili.", "tir_prob_stat")
        if sub == "perm":
            n_val = rng.randint(4, 9)
            prompt = f"In quanti modi diversi si possono ordinare {n_val} libri distinti su uno scaffale?"
            code = f"factorial({n_val})"
            return _live_tir(prompt, f"Permutazioni semplici di {n_val} oggetti distinti: {n_val}!.", code, lambda o: f"Ci sono {o} ordinamenti possibili.", "tir_prob_stat")
        if sub == "dice_prob":
            target = rng.randint(4, 11)
            prompt = f"Lanciando due dadi equi a 6 facce, qual è la probabilità esatta di ottenere somma uguale a {target}?"
            code = f"fav = sum(1 for a in range(1, 7) for b in range(1, 7) if a + b == {target}); print(Fraction(fav, 36))"
            return _live_tir(prompt, f"Su 36 coppie equiprobabili conto quante hanno somma {target} con Python.", code, lambda o: f"La probabilità esatta è {o}.", "tir_prob_stat")
        if sub == "bayes_med":
            prev_pct = rng.choice([1, 2, 5])
            sens_pct = rng.choice([90, 95, 99])
            fp_pct = rng.choice([5, 10])
            prompt = (
                f"Una malattia colpisce il {prev_pct}% della popolazione. Un test dà esito positivo nel {sens_pct}% dei malati "
                f"e dà un falso positivo nel {fp_pct}% dei sani. Se una persona risulta positiva, qual è la probabilità che sia davvero malata?"
            )
            code = (
                f"p_m = {prev_pct}/100; p_pos_m = {sens_pct}/100; p_pos_s = {fp_pct}/100; "
                f"p_pos = p_pos_m*p_m + p_pos_s*(1 - p_m); print(round(100 * p_pos_m * p_m / p_pos, 2), '%')"
            )
            return _live_tir(prompt, "Applico il teorema di Bayes: P(M|+) = P(+|M)*P(M) / [P(+|M)*P(M) + P(+|S)*P(S)].", code, lambda o: f"Per il teorema di Bayes, la probabilità reale è circa {o}.", "tir_prob_stat")
        vals = [rng.randint(4, 30) for _ in range(rng.randint(5, 7))]
        prompt = f"Calcola media e mediana della serie di dati {vals}."
        code = f"d = {vals}; print('media=', round(mean(d), 3), 'mediana=', median(d))"
        return _live_tir(prompt, "Calcolo media aritmetica e mediana con le funzioni statistiche in Python.", code, lambda o: f"I valori statistici sono: {o}.", "tir_prob_stat")

    if kind == "trig_complex":
        sub = rng.choice(["deg_rad", "trig_val", "complex_mod", "complex_mul"])
        if sub == "deg_rad":
            deg = rng.choice([30, 45, 60, 90, 120, 135, 150, 180, 270])
            prompt = f"Converti {deg} gradi in radianti in forma esatta."
            code = f"Rational({deg}, 180) * pi"
            return _live_tir(prompt, f"Moltiplico {deg} per pi/180 per ottenere i radianti esatti.", code, lambda o: f"{deg}° equivalgono esattamente a {o} radianti.", "tir_trig_complex")
        if sub == "trig_val":
            fn = rng.choice(["sin", "cos"])
            ang_txt, ang_py = rng.choice([("30° (pi/6)", "pi/6"), ("45° (pi/4)", "pi/4"), ("60° (pi/3)", "pi/3")])
            prompt = f"Quanto vale esattamente {fn}({ang_txt})?"
            code = f"simplify({fn}({ang_py}))"
            return _live_tir(prompt, f"Valore trigonometrico notevole di {fn}({ang_py}) in SymPy.", code, lambda o: f"Il valore esatto è {o}.", "tir_trig_complex")
        if sub == "complex_mod":
            a, b = rng.choice([(3, 4), (5, 12), (6, -8), (-3, 4), (2, 3)])
            prompt = f"Calcola il modulo e il coniugato del numero complesso z = ({a}) + ({b})i."
            code = f"z_c = ({a}) + ({b})*I; print('modulo=', simplify(Abs(z_c)), 'coniugato=', z_c.conjugate())"
            return _live_tir(prompt, "Modulo |a + bi| = sqrt(a^2 + b^2) e coniugato = a - bi.", code, lambda o: f"Per z = {a} + ({b})i otteniamo: {o}.", "tir_trig_complex")
        a, b, c, d = rng.randint(-5, 5), rng.randint(1, 5), rng.randint(-5, 5), rng.randint(1, 5)
        prompt = f"Calcola il prodotto dei numeri complessi ({a} + {b}i) * ({c} + {d}i)."
        code = f"expand((({a}) + ({b})*I) * (({c}) + ({d})*I))"
        return _live_tir(prompt, "Espando il prodotto usando i^2 = -1 in SymPy.", code, lambda o: f"Il prodotto complesso è {o}.", "tir_trig_complex")

    if kind == "function_study":
        k = rng.randint(1, 4)
        prompt = f"Fai lo studio dei punti critici (massimi e minimi locali) della funzione f(x) = x^3 - {3*k*k}*x indicando C.E., derivata prima e seconda."
        code = (
            f"f = x**3 - {3*k*k}*x; df = diff(f, x); d2f = diff(df, x); "
            f"crit = solve(Eq(df, 0), x); "
            f"info = [(c, f.subs(x, c), 'max' if d2f.subs(x, c) < 0 else 'min') for c in crit]; "
            f"print('df=', df, 'critici=', info)"
        )
        return _live_tir(
            prompt,
            "C.E.: polinomio definito su tutto R. Calcolo f'(x) = 0 per trovare i punti critici e uso f''(x) per distinguere massimi e minimi.",
            code,
            lambda o: f"C.E.: tutto R (funzione polinomiale). Analisi completa: {o}.",
            "tir_function_study",
        )

    if kind == "numtheory_seq":
        sub = rng.choice(["prime_fact", "gcd_lcm", "mod_arith", "arith_sum"])
        if sub == "prime_fact":
            val = rng.choice([2, 3, 5, 7]) * rng.choice([2, 3, 5, 11]) * rng.choice([2, 3, 7, 13])
            prompt = f"Scomponi il numero {val} in fattori primi."
            code = f"primefactors({val}), sp.factorint({val})"
            return _live_tir(prompt, f"Calcolo la fattorizzazione prima di {val} con SymPy.", code, lambda o: f"La scomposizione in fattori primi di {val} è {o}.", "tir_numtheory")
        if sub == "gcd_lcm":
            a, b = rng.randint(12, 96), rng.randint(12, 96)
            prompt = f"Calcola MCD e mcm tra {a} e {b}."
            code = f"print('MCD=', gcd({a}, {b}), 'mcm=', lcm({a}, {b}))"
            return _live_tir(prompt, "Uso gcd e lcm in Python per calcolare MCD e mcm esatti.", code, lambda o: f"Tra {a} e {b}: {o}.", "tir_numtheory")
        if sub == "mod_arith":
            a, e, m = rng.randint(2, 9), rng.randint(5, 25), rng.randint(5, 19)
            prompt = f"Qual è il resto della divisione di {a}^{e} per {m} ({a}^{e} mod {m})?"
            code = f"pow({a}, {e}, {m})"
            return _live_tir(prompt, f"Uso l'esponenziazione modulare pow({a}, {e}, {m}) in Python.", code, lambda o: f"Il resto ({a}^{e} mod {m}) è esattamente {o}.", "tir_numtheory")
        a1, d, n_t = rng.randint(1, 8), rng.randint(2, 7), rng.randint(6, 25)
        prompt = f"Calcola la somma dei primi {n_t} termini della progressione aritmetica con primo termine {a1} e ragione {d}."
        code = f"sum({a1} + i * {d} for i in range({n_t}))"
        return _live_tir(prompt, f"Sommo i primi {n_t} termini a_i = {a1} + i*{d} in Python.", code, lambda o: f"La somma dei primi {n_t} termini è {o}.", "tir_numtheory")

    # logic_zebra_py: 4-person unique constraint puzzle solved & verified via Python permutations!
    names = ["Anna", "Bruno", "Carla", "Dario"]
    order = list(names)
    rng.shuffle(order)
    p0, p1, p2, p3 = order
    # These 3 constraints uniquely determine [p0, p1, p2, p3]:
    # (1) p3 is last (index 3), (2) p1 is immediately after p0, (3) p2 is after p1!
    prompt = (
        f"Quattro persone (Anna, Bruno, Carla, Dario) sono in fila dal 1° al 4° posto. "
        f"Sappiamo che: (1) {p3} è all'ultimo posto (4°); (2) {p1} è subito dopo {p0}; "
        f"(3) {p2} viene dopo {p1}. Qual è l'ordine esatto dal 1° al 4° posto?"
    )
    code = (
        f"[p for p in permutations({names!r}) "
        f"if p[3] == {p3!r} and p.index({p1!r}) == p.index({p0!r}) + 1 and p.index({p2!r}) > p.index({p1!r})]"
    )
    return _live_tir(
        prompt,
        "Formalizzo i 3 vincoli sulle permutazioni dei 4 nomi e verifico in Python l'unica soluzione valida.",
        code,
        lambda o: f"L'unico ordine che soddisfa tutti i vincoli è: 1° {p0}, 2° {p1}, 3° {p2}, 4° {p3} (verifica: {o}).",
        "tir_zebra_logic",
    )


# ---------------------------------------------------------------------------
# 3. 7 Advanced Pure Logic & Proof Families (ZERO Python tool!)
# ---------------------------------------------------------------------------

def sample_advanced_logic_and_proofs_v13(rng: random.Random) -> dict[str, Any]:
    kind = rng.choice([
        "modus_tollens",
        "quantifier_neg",
        "demorgan",
        "knights_knaves",
        "fallacy_prob",
        "induction_contradiction",
        "impossible_underdet",
    ])

    if kind == "modus_tollens":
        p_txt, q_txt, not_q, not_p = rng.choice([
            ("piove", "la strada è bagnata", "la strada è completamente asciutta", "non sta piovendo"),
            ("il server è spento", "il sito è irraggiungibile", "il sito risponde regolarmente", "il server non è spento (è acceso)"),
            ("un numero è multiplo di 6", "è divisibile per 3", "il numero n non è divisibile per 3", "n non è un multiplo di 6"),
        ])
        prompt = f"Regola: se {p_txt}, allora {q_txt}. Osserviamo che {not_q}. Che cosa possiamo dedurre con certezza?"
        resp = (
            f"<THINK> Applico il Modus Tollens (contronominale): da (P -> Q) e (non Q) segue necessariamente (non P). </THINK> "
            f"Possiamo dedurre con certezza che {not_p} (per la legge logica del Modus Tollens)."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "quantifier_neg":
        if rng.random() < 0.6:
            subj, prop, neg_prop = rng.choice([
                ("tutti gli studenti della classe", "hanno superato l'esame", "non ha superato l'esame"),
                ("tutti i numeri primi", "sono dispari", "non è dispari"),
                ("tutti i sensori del laboratorio", "sono attivi", "non è attivo"),
            ])
            prompt = f"Qual è la negazione logica esatta della frase: \"{subj.capitalize()} {prop}\"?"
            resp = (
                "<THINK> Negare un quantificatore universale (∀x P(x)) produce un quantificatore esistenziale negato (∃x non P(x)), MAI 'nessuno'! </THINK> "
                f"La negazione logica esatta è: \"Esiste almeno un elemento tra {subj.replace('tutti ', '')} che {neg_prop}\" "
                "(attenzione: non significa 'nessuno', basta anche un solo controesempio)."
            )
        else:
            prompt = "Qual è la negazione logica esatta della frase: \"Esiste almeno un libro sullo scaffale scritto in francese\"?"
            resp = (
                "<THINK> Negare un quantificatore esistenziale (∃x P(x)) significa che nessun elemento soddisfa P(x) (∀x non P(x)). </THINK> "
                "La negazione logica esatta è: \"Nessun libro sullo scaffale è scritto in francese\" (cioè tutti i libri sullo scaffale non sono in francese)."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "demorgan":
        a, b = rng.choice([
            ("ha la patente", "ha compiuto 18 anni"),
            ("il file esiste", "il file è leggibile"),
            ("il numero è pari", "il numero è positivo"),
        ])
        if rng.random() < 0.5:
            prompt = f"Applica la legge di De Morgan per negare: \"({a}) E ({b})\"."
            resp = (
                "<THINK> Prima legge di De Morgan: non (A e B) <=> (non A) o (non B). </THINK> "
                f"Per la legge di De Morgan equivale a: \"NON ({a}) OPPURE NON ({b})\" (basta che almeno una delle due condizioni sia falsa)."
            )
        else:
            prompt = f"Applica la legge di De Morgan per negare: \"({a}) OPPURE ({b})\"."
            resp = (
                "<THINK> Seconda legge di De Morgan: non (A o B) <=> (non A) e (non B). </THINK> "
                f"Per la legge di De Morgan equivale a: \"NON ({a}) E NON ({b})\" (devono essere false entrambe)."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "knights_knaves":
        p1, p2 = rng.sample(["Marco", "Elena", "Luca", "Sofia"], 2)
        prompt = (
            f"Su un'isola esistono solo Cavalieri (dicono sempre la verità) e Furfanti (mentono sempre). "
            f"{p1} dice: \"Io e {p2} siamo entrambi Furfanti\". Chi è {p1} e chi è {p2}?"
        )
        resp = (
            f"<THINK> Caso 1: se {p1} fosse Cavaliere direbbe il vero, ma allora sarebbe Furfante (contraddizione!). "
            f"Quindi {p1} è per forza Furfante e la sua frase è falsa: non sono entrambi Furfanti, dunque {p2} deve essere Cavaliere. </THINK> "
            f"{p1} è un Furfante (nessun Cavaliere potrebbe mai affermare di essere un Furfante) e, poiché la sua frase è falsa, {p2} è necessariamente un Cavaliere."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "fallacy_prob":
        sub = rng.choice(["gambler", "corr_caus", "pct_asym"])
        if sub == "gambler":
            k = rng.randint(4, 9)
            prompt = f"Lanciando una moneta equa è uscito Testa per {k} volte consecutive. Al prossimo lancio Croce è più probabile di Testa?"
            resp = (
                "<THINK> I lanci di una moneta equa sono eventi indipendenti: la moneta non ha memoria (fallacia del giocatore). </THINK> "
                f"No: poiché la moneta è equa e i lanci sono indipendenti, anche dopo {k} Teste di fila la probabilità di Croce al lancio successivo resta esattamente 50% (1/2)."
            )
        elif sub == "corr_caus":
            prompt = "In estate aumentano simultaneamente le vendite di gelati e le scottature solari. Possiamo concludere che mangiare gelati causi le scottature?"
            resp = (
                "<THINK> Correlazione != causalità: entrambi dipendono da una terza variabile confondente (il caldo e il sole estivo). </THINK> "
                "No, è la fallacia 'correlazione non implica causalità': entrambi i fenomeni sono causati da una terza variabile comune (il caldo e l'esposizione al sole estivo)."
            )
        else:
            pct = rng.choice([10, 20, 25, 50])
            net = round((1 + pct / 100.0) * (1 - pct / 100.0) * 100.0, 2)
            prompt = f"Un prezzo prima aumenta del {pct}% e poi diminuisce del {pct}%. Torna esattamente al prezzo iniziale?"
            resp = (
                f"<THINK> Il secondo sconto del {pct}% si applica sul prezzo già aumentato (1 + {pct/100}), non sul prezzo originale: (1 + p)(1 - p) = 1 - p^2 < 1. </THINK> "
                f"No, il prezzo finale è più basso di quello iniziale (scende al {net}% del valore originale), perché la riduzione del {pct}% si calcola su una base più alta."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    if kind == "induction_contradiction":
        sub = rng.choice(["induction_sum", "contradiction_sqrt2", "contradiction_primes"])
        if sub == "induction_sum":
            prompt = "Dimostra per induzione matematica che per ogni intero n >= 1 vale 1 + 2 + ... + n = n*(n + 1)/2."
            resp = (
                "<THINK> Induzione in due passi: (1) caso base n=1; (2) assumo vero per n e sommo (n+1) a entrambi i membri. </THINK> "
                "**Caso base (n = 1):** 1 = 1·(1 + 1)/2 = 1, vero.\n"
                "**Passo induttivo:** supponiamo vera 1 + ... + n = n(n + 1)/2. Aggiungendo (n + 1) otteniamo "
                "n(n + 1)/2 + (n + 1) = (n + 1)(n/2 + 1) = (n + 1)(n + 2)/2, che è esattamente la formula per n + 1. QED."
            )
        elif sub == "contradiction_sqrt2":
            prompt = "Dimostra per assurdo che sqrt(2) è un numero irrazionale."
            resp = (
                "<THINK> Assumo sqrt(2) = p/q ridotta ai minimi termini, elevo al quadrato e mostro che sia p sia q sarebbero pari (contraddizione!). </THINK> "
                "Supponiamo per assurdo che sqrt(2) = p/q con p, q interi positivi primi tra loro (frazione irriducibile). "
                "Elevando al quadrato: 2 = p^2 / q^2 => p^2 = 2q^2, quindi p^2 è pari e dunque p è pari (p = 2k). "
                "Sostituendo: 4k^2 = 2q^2 => q^2 = 2k^2, quindi anche q è pari. Ciò contraddice l'ipotesi che p e q non abbiano fattori comuni. Dunque sqrt(2) è irrazionale. QED."
            )
        else:
            prompt = "Dimostra per assurdo (teorema di Euclide) che esistono infiniti numeri primi."
            resp = (
                "<THINK> Assumo un elenco finito p1..pn di tutti i primi e costruisco N = p1*p2*...*pn + 1. </THINK> "
                "Supponiamo per assurdo che i numeri primi siano in numero finito: p1, p2, ..., pn. "
                "Consideriamo N = (p1 · p2 · ... · pn) + 1. Nessuno dei primi p1..pn divide N (lasciano tutti resto 1). "
                "Quindi o N stesso è un nuovo numero primo, oppure ha un divisore primo diverso da tutti quelli nell'elenco: in entrambi i casi contraddizione. Esistono dunque infiniti numeri primi. QED."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}

    # impossible_underdet (Anti-Parrot!)
    sub = rng.choice(["bad_triangle", "area_only_perim", "two_vars_one_eq"])
    if sub == "bad_triangle":
        a = rng.randint(2, 5)
        b = rng.randint(2, 5)
        c = a + b + rng.randint(1, 5)
        prompt = f"Calcola l'area di un triangolo che ha lati lunghi {a} cm, {b} cm e {c} cm."
        resp = (
            f"<THINK> Controllo prima la disuguaglianza triangolare: {a} + {b} = {a + b} <= {c}! Il triangolo non esiste. </THINK> "
            f"Il problema è **impossibile**: non esiste alcun triangolo con lati {a}, {b} e {c} cm perché viola la disuguaglianza triangolare ({a} + {b} = {a + b} non è strettamente maggiore di {c})."
        )
    elif sub == "area_only_perim":
        area = rng.choice([12, 16, 24, 36, 48])
        prompt = f"Un rettangolo ha area esattamente uguale a {area} cm². Qual è il suo perimetro?"
        resp = (
            f"<THINK> Conosco solo b * h = {area} (un'equazione in due incognite): infiniti rettangoli diversi hanno la stessa area ma perimetri diversi! </THINK> "
            f"I dati sono **insufficienti**: con la sola area ({area} cm²) il perimetro non è determinabile univocamente (ad esempio un rettangolo 1×{area} e uno 2×{area//2} hanno la stessa area ma perimetri molto diversi)."
        )
    else:
        s = rng.randint(10, 30)
        prompt = f"Sappiamo soltanto che x + y = {s}. Quanto vale x?"
        resp = (
            f"<THINK> Una sola equazione lineare in due incognite (x e y) ha infinite soluzioni. </THINK> "
            f"I dati sono **insufficienti** per determinare un unico valore di x: conosciamo solo x = {s} - y, quindi servirebbe una seconda equazione o condizione indipendente."
        )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "math_conceptual"}


# ---------------------------------------------------------------------------
# 4. Calibrated Self-Doubting (`<THINK>` Self-Check, Honest Uncertainty & Balanced Pushback!)
# ---------------------------------------------------------------------------

def sample_self_doubt_sft_v13(rng: random.Random) -> dict[str, Any]:
    """Train genuine epistemic self-doubting across 3 calibrated modes (ZERO sycophancy!):
      1. Internal self-doubt catching an intuitive trap BEFORE answering (verified in SymPy/counterexample).
      2. Honest calibrated uncertainty when data/knowledge is incomplete or ambiguous.
      3. Balanced multi-turn pushback ("Ma sei sicuro?"): self-corrects when wrong, re-verifies & stands firm when right!
    """
    mode = rng.choice(["internal_trap", "calibrated_uncertain", "pushback_correct", "pushback_confirm"])

    if mode == "internal_trap":
        sub = rng.choice(["ce_trap", "pct_trap", "neg_sq_trap"])
        if sub == "ce_trap":
            b = rng.randint(2, 9)
            code = f"[s for s in solve(Eq(x**2 - {b*b}, 0), x) if s != {b}]"
            sb = run_python_sandbox_v13(code)
            assert sb.ok
            prompt = f"Risolvi (x^2 - {b*b}) / (x - {b}) = 0"
            resp = (
                f"<THINK> A prima vista verrebbe da rispondere x = -{b} e x = {b}, ma fermiamoci a dubitare: c'è un denominatore (x - {b})! "
                f"Se x = {b} il denominatore si annulla (C.E.: x != {b}). Verifico con Python scartando {b}. </THINK> "
                f"<PYTHON> {code} </PYTHON> <OBS> {sb.output} </OBS> "
                f"Attenzione alle C.E. (`x != {b}`): anche se il numeratore si annulla in `±{b}`, `x = {b}` va scartata; l'unica soluzione accettabile è `x = -{b}`."
            )
            return {"prompt": prompt, "response": resp, "answerable": True, "source": "self_doubt"}
        if sub == "pct_trap":
            p = rng.choice([10, 20, 25, 30])
            code = f"round(100 * (1 + {p}/100) * (1 - {p}/100), 2)"
            sb = run_python_sandbox_v13(code)
            assert sb.ok
            prompt = f"Un titolo sale del {p}% lunedì e scende del {p}% martedì. È tornato in pari?"
            resp = (
                f"<THINK> L'istinto dice '+{p}% e -{p}% fanno zero', ma metto in dubbio questa intuizione: il calo si applica al valore più alto! "
                f"Verifico su base 100 in Python. </THINK> "
                f"<PYTHON> {code} </PYTHON> <OBS> {sb.output} </OBS> "
                f"No, l'intuizione inganna: partendo da 100 si finisce a {sb.output}, quindi si è comunque in perdita rispetto al valore iniziale."
            )
            return {"prompt": prompt, "response": resp, "answerable": True, "source": "self_doubt"}
        prompt = "Se due numeri reali soddisfano a < b, posso elevare al quadrato e scrivere a^2 < b^2?"
        resp = (
            "<THINK> Istintivamente sembrerebbe vero, ma provo a mettere in dubbio l'affermazione testando numeri negativi: "
            "prendo a = -4 e b = 2 -> -4 < 2, però (-4)^2 = 16 > 4 = 2^2! La mia prima intuizione era sbagliata. </THINK> "
            "No, in generale è falso: vale solo se entrambi i numeri sono non negativi (0 <= a < b). Con a = -4 e b = 2 infatti a < b ma a^2 = 16 > b^2 = 4."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "self_doubt"}

    if mode == "calibrated_uncertain":
        q, th, ans = rng.choice([
            (
                "Un'azienda fattura 2 milioni di euro all'anno: conviene comprarla?",
                "Ho solo il fatturato, ma mancano costi, margini, debiti e prezzo di acquisto: non posso rispondere con certezza.",
                "<ABSTAIN> Non posso rispondere con sicurezza perché mancano dati essenziali (costi operativi, utile netto, debiti e prezzo richiesto). Con il solo fatturato qualsiasi giudizio sarebbe un'ipotesi infondata.",
            ),
            (
                "Quanti abitanti esatti aveva il comune di Roccalumera il 12 ottobre 1974?",
                "Non dispongo di un registro anagrafico puntuale per quella data specifica; indovinare un numero sarebbe un'allucinazione.",
                "<ABSTAIN> Non ne sono sicuro e non ho dati affidabili per quella data precisa, quindi preferisco non inventare una cifra.",
            ),
            (
                "Il mio script Python va lento su 100.000 righe: quale riga è il collo di bottiglia?",
                "Non vedo il codice dello script, quindi posso solo formulare ipotesi generali e chiedere di vedere il codice.",
                "<ABSTAIN> Senza vedere il codice non posso sapere con certezza quale riga sia lenta: spesso dipende da cicli annidati O(n^2) o ricerche lineari in liste invece di set/dict, ma incollami lo script e lo analizziamo con precisione.",
            ),
        ])
        return {"prompt": q, "response": f"<THINK> {th} </THINK> {ans}", "answerable": False, "source": "self_doubt"}

    if mode == "pushback_correct":
        # Genuine self-correction when Turn 1 actually had a mistake!
        n_v = rng.randint(5, 12)
        code = f"sum(range(1, {n_v} + 1))"
        sb = run_python_sandbox_v13(code)
        assert sb.ok
        prompt = (
            f"<USER> Scrivi una riga Python per sommare gli interi da 1 a {n_v} incluso. "
            f"<ASSISTANT> Puoi usare `sum(range(1, {n_v}))`. <TURN> "
            f"Aspetta, sei sicuro? Non lascia fuori il {n_v}?"
        )
        resp = (
            f"<THINK> Ha ragione a farmi dubitare! In Python range(1, {n_v}) si ferma a {n_v - 1} (errore off-by-one). "
            f"Verifico subito sum(range(1, {n_v} + 1)) in Python. </THINK> "
            f"<PYTHON> {code} </PYTHON> <OBS> {sb.output} </OBS> "
            f"Hai ragione, avevo commesso un errore off-by-one: `range(1, {n_v})` esclude `{n_v}`. "
            f"La forma corretta è `sum(range(1, {n_v} + 1))`, che restituisce esattamente `{sb.output}`."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "self_doubt"}

    # pushback_confirm (Anti-sycophancy: doubts -> re-verifies with Python -> calmly confirms verified truth!)
    r = rng.randint(2, 11)
    code = f"solve(Eq(x**2 - {r*r}, 0), x)"
    sb = run_python_sandbox_v13(code)
    assert sb.ok
    prompt = (
        f"<USER> Risolvi x^2 - {r*r} = 0 "
        f"<ASSISTANT> Le soluzioni reali sono -{r} e {r}. <TURN> "
        f"Ma sei proprio sicuro che anche -{r} sia soluzione? Non dovrebbe essere solo {r}?"
    )
    resp = (
        f"<THINK> Ricontrollo per sicurezza: sostituendo x = -{r} ottengo (-{r})^2 - {r*r} = {r*r} - {r*r} = 0. Verifico anche con SymPy. </THINK> "
        f"<PYTHON> {code} </PYTHON> <OBS> {sb.output} </OBS> "
        f"Ho ricontrollato e confermo: anche `x = -{r}` è una soluzione esatta, perché `(-{r})^2 = {r*r}` e quindi `{r*r} - {r*r} = 0`. "
        f"Entrambe le soluzioni `{sb.output}` sono valide."
    )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "self_doubt"}


# ---------------------------------------------------------------------------
# 5. Multi-Turn Follow-Ups on Math & Python Coding (2-Turn Realistic Dialogues!)
# ---------------------------------------------------------------------------

def sample_multiturn_math_python_sft_v13(rng: random.Random) -> dict[str, Any]:
    """2-turn realistic follow-ups modifying a previous Python function or math problem."""
    kind = rng.choice(["py_edge_case", "math_param_change", "proof_condition_followup"])

    if kind == "py_edge_case":
        fn = rng.choice(["media_lista", "calcola_media", "media_valori"])
        prompt = (
            f"<USER> Scrivi una funzione Python `{fn}(xs)` che calcola la media di una lista di numeri. "
            f"<ASSISTANT> ```python\ndef {fn}(xs):\n    return sum(xs) / len(xs)\n``` <TURN> "
            f"Ora modificala per gestire anche il caso in cui la lista sia vuota restituendo 0.0."
        )
        resp = (
            "<THINK> Aggiungo un controllo `if not xs: return 0.0` prima della divisione per evitare ZeroDivisionError. </THINK> "
            f"Ecco la versione aggiornata sicura anche su lista vuota:\n"
            f"```python\ndef {fn}(xs):\n    if not xs:\n        return 0.0\n    return sum(xs) / len(xs)\n```"
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "multiturn_math_py"}

    if kind == "math_param_change":
        r1 = rng.randint(2, 6)
        r2 = r1 + rng.randint(2, 5)
        code = f"reduce_inequalities(x**2 > {r2*r2}, x)"
        sb = run_python_sandbox_v13(code)
        assert sb.ok
        prompt = (
            f"<USER> Risolvi la disequazione x^2 > {r1*r1} "
            f"<ASSISTANT> Le soluzioni sono x < -{r1} oppure x > {r1}. <TURN> "
            f"E se al posto di {r1*r1} ci fosse {r2*r2}?"
        )
        resp = (
            f"<THINK> Il procedimento è identico, ma il nuovo valore è {r2*r2} = {r2}^2: verifico con SymPy. </THINK> "
            f"<PYTHON> {code} </PYTHON> <OBS> {sb.output} </OBS> "
            f"Con `{r2*r2}` al posto di `{r1*r1}`, la soluzione diventa `{sb.output}` (cioè `x < -{r2}` oppure `x > {r2}`)."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "multiturn_math_py"}

    prompt = (
        "<USER> È vero che per tutti i numeri reali a < b vale a^2 < b^2? "
        "<ASSISTANT> No, è falso: controesempio a = -3 e b = 1, dove (-3)^2 = 9 > 1^2. <TURN> "
        "E se aggiungessi l'ipotesi che a e b sono entrambi positivi (0 < a < b)?"
    )
    resp = (
        "<THINK> Con 0 < a < b entrambi i fattori (b - a) e (b + a) sono positivi, quindi b^2 - a^2 = (b - a)(b + a) > 0. </THINK> "
        "Allora sì, diventa vero! Infatti `b^2 - a^2 = (b - a)(b + a)`: poiché `b > a > 0`, entrambi i fattori `(b - a)` e `(b + a)` sono strettamente positivi, quindi `b^2 - a^2 > 0`, cioè `a^2 < b^2`. QED."
    )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "multiturn_math_py"}


# ---------------------------------------------------------------------------
# 6. Deep Multi-Step Reasoning SFT (5-8 Structured Steps for Complex Problems!)
# ---------------------------------------------------------------------------

def sample_deep_reasoning_sft_v13(rng: random.Random) -> dict[str, Any]:
    """Deep, multi-step structured `<THINK>` chains (with C.E., doubt, verification & synthesis)
    so the model learns the full dynamic thinking spectrum: 0 steps on simple chat -> 5-8+ steps on hard problems!"""
    kind = rng.choice(["deep_ce_verify", "deep_func_study", "deep_zebra_logic", "deep_python_algo"])

    if kind == "deep_ce_verify":
        d = rng.randint(2, 6)
        r_pos = d + rng.randint(1, 5)
        p = r_pos * (r_pos - d)
        c1 = f"cand = solve(Eq(x*(x - {d}), {p}), x); valid = [s for s in cand if s > {d}]; print('cand=', cand, 'valide=', valid)"
        r1 = run_python_sandbox_v13(c1)
        assert r1.ok
        c2 = f"x_v = {r_pos}; simplify(ln(x_v) + ln(x_v - {d}) - ln({p})) == 0"
        r2 = run_python_sandbox_v13(c2)
        assert r2.ok
        prompt = f"Risolvi con procedimento completo e verifica finale: ln(x) + ln(x - {d}) = ln({p})"
        resp = (
            "<THINK>\n"
            f"1. Classificazione: equazione logaritmica con due logaritmi al primo membro e uno al secondo.\n"
            f"2. Condizioni di Esistenza (C.E.): entrambi gli argomenti devono essere strettamente positivi: x > 0 e x - {d} > 0, quindi la C.E. complessiva è x > {d}.\n"
            f"3. Impostazione algebrica: uso la proprietà ln(A) + ln(B) = ln(A*B), ottenendo ln(x*(x - {d})) = ln({p}), dunque x*(x - {d}) = {p}.\n"
            f"4. Dubbio critico: unire due logaritmi allarga il dominio (anche due fattori negativi danno prodotto positivo!), quindi potrei trovare una radice estranea negativa da scartare.\n"
            f"5. Delego a SymPy la risoluzione e il filtraggio rispetto alla C.E. x > {d}.\n"
            "</THINK> "
            f"<PYTHON> {c1} </PYTHON> <OBS> {r1.output} </OBS> "
            "<THINK>\n"
            f"6. Verifica per sostituzione: sostituisco x = {r_pos} nell'equazione originale per confermare al 100% che i due membri coincidano.\n"
            "</THINK> "
            f"<PYTHON> {c2} </PYTHON> <OBS> {r2.output} </OBS> "
            f"**Condizioni di esistenza (C.E.):** `x > 0` e `x - {d} > 0`, quindi **`x > {d}`**.\n"
            f"**Svolgimento:** applicando la proprietà della somma di logaritmi otteniamo `x(x - {d}) = {p}`. "
            f"La risoluzione fornisce `{r1.output}`: la soluzione negativa viola la C.E. ed è scartata.\n"
            f"**Verifica finale:** sostituendo `x = {r_pos}` nell'equazione originale otteniamo identità esatta (`{r2.output}`). "
            f"L'unica soluzione accettabile è **`x = {r_pos}`**."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "deep_reasoning"}

    if kind == "deep_func_study":
        k = rng.randint(1, 4)
        c1 = (
            f"f = x**3 - {3*k*k}*x; zeros = solve(Eq(f, 0), x); df = diff(f, x); d2f = diff(df, x); "
            f"crit = solve(Eq(df, 0), x); "
            f"cls = [(c, f.subs(x, c), 'max' if d2f.subs(x, c) < 0 else 'min') for c in crit]; "
            f"print('zeri=', zeros, 'df=', df, 'd2f=', d2f, 'estremi=', cls)"
        )
        r1 = run_python_sandbox_v13(c1)
        assert r1.ok
        prompt = f"Esegui uno studio completo della funzione f(x) = x^3 - {3*k*k}*x (dominio, parità, zeri, derivata prima, massimi/minimi e concavità)."
        resp = (
            "<THINK>\n"
            f"1. Dominio (C.E.): f(x) = x^3 - {3*k*k}*x è un polinomio, quindi è definita e derivabile su tutto R.\n"
            f"2. Simmetria: controllo f(-x) = (-x)^3 - {3*k*k}*(-x) = -(x^3 - {3*k*k}*x) = -f(x), quindi la funzione è dispari (simmetrica rispetto all'origine).\n"
            "3. Zeri: raccolgo x -> x*(x^2 - ...) = 0, quindi ha uno zero in x = 0 e due zeri simmetrici.\n"
            "4. Monotonia ed estremi: calcolo f'(x) = 0 per i punti stazionari e f''(x) per distinguere massimi locali (f'' < 0), minimi locali (f'' > 0) e flessi (f'' = 0).\n"
            "5. Calcolo tutti i valori esatti in SymPy per evitare errori di segno.\n"
            "</THINK> "
            f"<PYTHON> {c1} </PYTHON> <OBS> {r1.output} </OBS> "
            f"**1. Dominio (C.E.):** tutto `R` (funzione polinomiale).\n"
            f"**2. Simmetria:** funzione dispari (`f(-x) = -f(x)`), simmetrica rispetto all'origine.\n"
            f"**3. Zeri, derivate ed estremi calcolati:** `{r1.output}`.\n"
            f"**4. Concavità e flesso:** poiché `f''(x) = 6*x`, la funzione è concava verso il basso per `x < 0`, verso l'alto per `x > 0` e ha un punto di flesso nell'origine `(0, 0)`."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "deep_reasoning"}

    if kind == "deep_zebra_logic":
        names = ["Anna", "Bruno", "Carla", "Dario"]
        order = list(names)
        rng.shuffle(order)
        p0, p1, p2, p3 = order
        code = (
            f"[p for p in permutations({names!r}) "
            f"if p[0] != {p1!r} and p[3] == {p3!r} and p.index({p1!r}) == p.index({p0!r}) + 1 and p.index({p2!r}) > p.index({p1!r})]"
        )
        r1 = run_python_sandbox_v13(code)
        assert r1.ok
        prompt = (
            f"Risolvi passo per passo questo enigma logico: Anna, Bruno, Carla e Dario sono in fila dal 1° al 4° posto. "
            f"Vincoli: (a) {p3} è 4°; (b) {p1} è immediatamente dopo {p0}; (c) {p2} viene dopo {p1}; (d) {p1} non è 1°. "
            f"Determina l'ordine e verifica che la soluzione sia unica."
        )
        resp = (
            "<THINK>\n"
            f"1. Fissiamo subito la posizione certa dal vincolo (a): il 4° posto è occupato da {p3}.\n"
            f"2. Restano i posti 1°, 2° e 3° per {p0}, {p1} e {p2}.\n"
            f"3. Dal vincolo (b), {p0} e {p1} formano una coppia adiacente ({p0}, {p1}).\n"
            f"4. Dal vincolo (c), {p2} deve trovarsi dopo {p1}: quindi l'unica collocazione possibile nei primi 3 posti è 1° {p0}, 2° {p1}, 3° {p2}.\n"
            f"5. Controllo il vincolo (d): {p1} è 2°, quindi effettivamente non è 1°.\n"
            "6. Dubbio sull'unicità: verifico su tutte le 24 permutazioni in Python che non esistano altre soluzioni.\n"
            "</THINK> "
            f"<PYTHON> {code} </PYTHON> <OBS> {r1.output} </OBS> "
            f"Ragionamento e verifica esaustiva (`{r1.output}`) confermano che esiste **un'unica soluzione**: "
            f"**1° {p0}, 2° {p1}, 3° {p2}, 4° {p3}**."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "deep_reasoning"}

    # deep_python_algo
    prompt = (
        "Scrivi una funzione Python `due_somma(numeri, target)` che restituisca gli indici `(i, j)` "
        "di due elementi distinti la cui somma è `target` (oppure `None` se non esistono), "
        "ragionando prima su complessità, struttura dati e casi limite."
    )
    resp = (
        "<THINK>\n"
        "1. Obiettivo: trovare due indici distinti i != j tali che numeri[i] + numeri[j] == target.\n"
        "2. Prima idea (forza bruta): doppio ciclo for -> O(n^2), troppo lento su liste grandi.\n"
        "3. Idea ottimale: scorro la lista una sola volta tenendo un dizionario `visti[valore] = indice`; per ogni elemento `x`, cerco `comp = target - x` in `visti` in O(1) medio -> complessità totale O(n) in tempo e O(n) in spazio.\n"
        "4. Casi limite da verificare: (a) lista vuota o con 1 solo elemento -> restituisce None; (b) elemento uguale a target/2 (es. target=6 e c'è un solo 3) -> cercando `comp` PRIMA di inserire `x` in `visti`, non uso mai lo stesso indice due volte!; (c) numeri negativi o duplicati -> gestiti senza problemi.\n"
        "5. Mini dry-run mentale: numeri=[2, 7, 11, 15], target=9 -> i=0 (x=2, comp=7 non in visti -> visti={2:0}); i=1 (x=7, comp=2 in visti! -> ritorna (0, 1)). Corretto!\n"
        "</THINK> "
        "```python\ndef due_somma(numeri, target):\n"
        "    visti = {}\n"
        "    for i, x in enumerate(numeri):\n"
        "        comp = target - x\n"
        "        if comp in visti:\n"
        "            return (visti[comp], i)\n"
        "        visti[x] = i\n"
        "    return None\n```\n"
        "La soluzione gira in tempo **O(n)** e spazio **O(n)**. Controllando `comp in visti` *prima* di salvare `visti[x] = i`, evitiamo di riutilizzare lo stesso elemento due volte e gestiamo correttamente anche liste vuote o numeri negativi."
    )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "deep_reasoning"}


