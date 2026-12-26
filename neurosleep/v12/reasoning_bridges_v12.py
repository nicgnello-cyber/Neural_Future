"""NeuroSleep v12 — Cross-Domain Conceptual Bridges (`<REL>`), Compact `<THINK>`, Word Problems -> `<TOOL>`,
Everyday Logic / Common Sense, and Faithful In-Context Reading Comprehension (RAG + Grounded `<ABSTAIN>`).

Directly trains the Token-Free Concept Core + Pointer-Copy + DeltaNet on:
  1. **Interdisciplinary Bridges (`build_cross_domain_bridges_v12`):** links concepts across ALL 9 pillars
     (`Fisica <-> Matematica <-> Codice`, `Biologia <-> Matematica <-> Codice`, `Geografia <-> Spaziale <-> Storia`, etc.).
  2. **Italian Word Problems -> Unified `<TOOL>` (`sample_word_problem_tool_sft_v12`):** translates natural Italian
     scenarios into exact `MathNetV12` commands (`risolvi`, `disequazione`, `calcola`, `fisica`, `chimica`, `spaziale`)
     preceded by a concise `<THINK>...</THINK>` setup!
  3. **Everyday Logic, Object-State Tracking & Anti-Parrot Common Sense (`sample_everyday_logic_sft_v12`):**
     randomized names, containers, syllogisms, converse traps, double negations, and equal vs unequal trick contrasts!
  4. **In-Context Reading Comprehension & Abstention (`sample_in_context_rag_sft_v12`):**
     unseen randomized Italian passages forcing true Pointer-Copy/DeltaNet reading + `<ABSTAIN>` when a detail is absent!
"""
from __future__ import annotations

from fractions import Fraction
import random
from typing import Any


# ---------------------------------------------------------------------------
# 1. Cross-Domain Interdisciplinary Bridges (`<REL>` across ALL 9 Pillars!)
# ---------------------------------------------------------------------------

CROSS_DOMAIN_BRIDGES_V12: tuple[str, ...] = (
    (
        "[Fisica] La seconda legge di Newton afferma che la forza risultante è il prodotto tra massa e accelerazione: F = m * a (in newton). "
        "<REL> [Matematica] Poiché l'accelerazione è la derivata seconda della posizione x(t) rispetto al tempo, conoscere F e m equivale a risolvere un'equazione lineare per a = F / m e poi integrare due volte. "
        "<REL> [Codice]\ndef passo_eulero(x, v, forza, massa, dt):\n    a = forza / massa\n    v_nuova = v + a * dt\n    x_nuova = x + v_nuova * dt\n    return x_nuova, v_nuova"
    ),
    (
        "[Biologia] Le leggi di Mendel descrivono la trasmissione degli alleli dominanti e recessivi nelle generazioni successive; incrociando due eterozigoti Aa x Aa, la probabilità del fenotipo recessivo aa è 1/4 (25%). "
        "<REL> [Matematica] Il quadrato di Punnett è il prodotto cartesiano {A, a} x {A, a} con probabilità binomiale P(aa) = (1/2) * (1/2) = 1/4 e rapporto fenotipico 3 : 1. "
        "<REL> [Codice]\ndef incrocio_mendel(g1, g2):\n    esiti = [''.join(sorted(a + b)) for a in g1 for b in g2]\n    return {k: esiti.count(k) / len(esiti) for k in set(esiti)}"
    ),
    (
        "[Chimica] La molarità M = n / V esprime le moli di soluto per litro di soluzione, mentre nella diluizione il numero di moli resta costante: C1 * V1 = C2 * V2. "
        "<REL> [Matematica] La legge di diluizione C1 * V1 = C2 * V2 è una proporzionalità inversa tra concentrazione e volume: se il volume raddoppia, la concentrazione si dimezza. "
        "<REL> [Fisica] La stessa conservazione di una quantità estensiva appare in fisica nella conservazione della massa e della portata nei fluidi incomprimibili (A1 * v1 = A2 * v2)."
    ),
    (
        "[Geografia] L'Italia è una penisola dell'Europa meridionale delimitata a nord dalle Alpi (al confine con Austria e Svizzera) e affacciata a sud sul Mar Mediterraneo verso la Libia e la Tunisia. "
        "<REL> [Matematica] Sul piano cartesiano geografico (latitudine e longitudine), la relazione 'a nord di' è transitiva e antisimmetrica: se l'Austria ha latitudine maggiore dell'Italia e l'Italia maggiore della Libia, allora l'Austria è necessariamente a nord della Libia. "
        "<REL> [Storia] Questa posizione centrale nel Mediterraneo spiega sia l'espansione commerciale dell'Impero Romano sia il ruolo delle repubbliche marinare nel Medioevo."
    ),
    (
        "[Filosofia] Aristotele formalizzò il sillogismo deduttivo (se tutti gli A sono B e tutti i B sono C, allora tutti gli A sono C) distinguendo le inferenze valide dalle fallacie logiche come l'affermazione del conseguente. "
        "<REL> [Grammatica] Nell'analisi del periodo, una proposizione condizionale ('se P, allora Q') esprime l'implicazione logica P -> Q, dove la protasi è la premessa e l'apodosi è la conseguenza. "
        "<REL> [Matematica] Nella logica matematica, da P -> Q e Q non segue P: per invalidare una congettura falsa basta esibire un singolo controesempio."
    ),
    (
        "[Fisica] L'energia cinetica di un corpo di massa m e velocità v vale Ec = (1/2) * m * v^2, misurata in joule (kg * m^2 / s^2). "
        "<REL> [Matematica] Essendo una funzione quadratica della velocità, raddoppiare v quadruplica l'energia cinetica; invertire la formula per trovare v richiede estrarre una radice quadrata: v = rad2(2 * Ec / m). "
        "<REL> [Codice]\nimport math\ndef velocita_da_energia(ec, massa):\n    if massa <= 0 or ec < 0:\n        raise ValueError('Dati non validi')\n    return math.sqrt(2 * ec / massa)"
    ),
    (
        "[Chimica] Il pH misura l'acidità di una soluzione acquosa tramite il logaritmo decimale negativo della concentrazione di ioni idrogeno: pH = -log10([H+]). "
        "<REL> [Matematica] Poiché il logaritmo trasforma potenze di 10 in numeri lineari, una diminuzione di 1 punto di pH corrisponde a una concentrazione [H+] dieci volte maggiore. "
        "<REL> [Biologia] Gli enzimi cellulari lavorano entro intervalli ristretti di pH: per esempio la pepsina nello stomaco agisce in ambiente fortemente acido (pH circa 2), mentre il sangue umano è tamponato attorno a pH 7,4."
    ),
    (
        "[Storia] La Rivoluzione Industriale iniziata in Gran Bretagna nel XVIII secolo introdusse la macchina a vapore, trasformando energia termica in lavoro meccanico e accelerando trasporti e produzione. "
        "<REL> [Fisica] Lo studio dell'efficienza delle macchine a vapore diede origine alla termodinamica e al secondo principio, che lega il rendimento massimo al rapporto tra le temperature delle sorgenti e introduce l'entropia. "
        "<REL> [Chimica] La combustione del carbone (carbonio + ossigeno -> anidride carbonica, C + O2 -> CO2) libera energia chimica ma aumenta la concentrazione di CO2 atmosferica."
    ),
    (
        "[Grammatica] In italiano l'analisi logica distingue soggetto, predicato e complementi, permettendo di identificare chi compie l'azione e su quale oggetto ricade. "
        "<REL> [Codice] Anche un linguaggio di programmazione come Python possiede una grammatica formale priva di ambiguità: il parser costruisce un albero sintattico astratto (AST) che separa funzioni, condizioni, cicli e variabili. "
        "<REL> [Filosofia] Nel Novecento la filosofia analitica del linguaggio ha studiato proprio il rapporto tra struttura sintattica delle frasi, significato semantico e condizioni di verità."
    ),
    (
        "[Fisica] La legge di Ohm collega differenza di potenziale V, resistenza R e corrente I nella relazione V = R * I. "
        "<REL> [Matematica] Fissata la resistenza R, V è una funzione lineare diretta di I con pendenza R; fissata V, la corrente I = V / R è inversamente proporzionale alla resistenza. "
        "<REL> [Codice]\ndef corrente_ohm(volt, ohm):\n    if ohm <= 0:\n        raise ValueError('Resistenza deve essere positiva')\n    return volt / ohm"
    ),
)


def build_cross_domain_bridges_v12() -> list[str]:
    """Return `<REL>`-linked interdisciplinary bridge documents connecting ALL 9 v12 pillars."""
    return list(CROSS_DOMAIN_BRIDGES_V12)


# ---------------------------------------------------------------------------
# 2. Italian Word Problems -> Unified `<TOOL>` (with Compact `<THINK>`)
# ---------------------------------------------------------------------------

_PEOPLE = ("Marco", "Giulia", "Elena", "Luca", "Sofia", "Matteo", "Chiara", "Davide")


def sample_word_problem_tool_sft_v12(rng: random.Random) -> dict[str, Any]:
    """Translate realistic Italian word problems into `<THINK>...</THINK> <TOOL>...</TOOL> <OBS>...</OBS> answer`!
    Every emitted `<TOOL>` command uses exact native `MathNetV12` syntax AND passes `check_v12_grounding`!
    """
    kind = rng.choice(["arith_shop", "eq_linear", "ineq_plan", "phys_force", "phys_ke", "phys_ohm", "chem_moles", "spatial_geo"])

    if kind == "arith_shop":
        p = rng.choice(_PEOPLE)
        qty = rng.randint(2, 9)
        price = rng.randint(3, 18)
        paid = qty * price + rng.randint(2, 40)
        rem = paid - qty * price
        item = rng.choice(["quaderni", "libri", "penne", "biglietti", "magliette"])
        prompt = f"{p} compra {qty} {item} da {price} euro ciascuno e paga con {paid} euro. Quanto resto riceve?"
        cmd = f"calcola {paid} - {qty} * {price}"
        resp = (
            f"<THINK> Spesa totale = {qty} * {price}; resto = {paid} - {qty} * {price}. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {rem} </OBS> "
            f"{p} riceve {rem} euro di resto."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "eq_linear":
        a = rng.randint(2, 6)
        x_val = rng.randint(2, 18)
        b = rng.randint(3, 25)
        c = a * x_val + b
        if rng.random() < 0.5:
            prompt = f"Se moltiplichi un numero x per {a} e aggiungi {b}, ottieni {c}. Qual è il numero x?"
            think = f"Traduco in equazione lineare: {a} * x + {b} = {c}."
            tail = f"Il numero cercato è x = {x_val}."
        else:
            p = rng.choice(_PEOPLE)
            prompt = f"{p} paga {b} euro di ingresso fisso più {a} euro per ogni ora di noleggio, spendendo in totale {c} euro. Quante ore ha noleggiato?"
            think = f"Chiamo x le ore: {a} * x + {b} = {c}."
            tail = f"{p} ha noleggiato per {x_val} ore."
        cmd = f"risolvi {a} * x + {b} = {c}"
        resp = f"<THINK> {think} </THINK> <TOOL> {cmd} </TOOL> <OBS> {x_val} </OBS> {tail}"
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "ineq_plan":
        a = rng.randint(2, 10)
        b = rng.randint(5, 30)
        x_lim = rng.randint(3, 15)
        c = a * x_lim + b
        prompt = f"Un abbonamento costa {a} euro al mese più {b} euro di attivazione. Per quanti mesi x la spesa totale resta strettamente minore di {c} euro?"
        cmd = f"disequazione {a} * x + {b} < {c}"
        ans = f"x < {x_lim}"
        resp = (
            f"<THINK> Imposto la disequazione sulla spesa: {a} * x + {b} < {c}. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> "
            f"La spesa resta inferiore a {c} euro per {ans} mesi."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "phys_force":
        m = rng.randint(2, 30)
        a = rng.randint(2, 12)
        f_val = m * a
        prompt = f"Un oggetto di massa {m} kg accelera a {a} m/s^2. Qual è la forza risultante in newton?"
        cmd = f"fisica forza {m} , {a}"
        resp = (
            f"<THINK> Applico la seconda legge di Newton F = m * a con m={m} kg e a={a} m/s^2. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {f_val} N_unit </OBS> "
            f"La forza risultante è di {f_val} N."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "phys_ke":
        m = rng.choice([2, 4, 6, 8, 10, 12, 16, 20])
        v = rng.randint(2, 14)
        ek = (m * v * v) // 2
        prompt = f"Un corpo di massa {m} kg si muove alla velocità di {v} m/s. Quanta energia cinetica possiede?"
        cmd = f"fisica energia {m} , {v}"
        resp = (
            f"<THINK> Energia cinetica Ec = 1/2 * m * v^2 con m={m} kg e v={v} m/s. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {ek} J </OBS> "
            f"L'energia cinetica del corpo è {ek} J."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "phys_ohm":
        r = rng.randint(3, 40)
        i = rng.randint(2, 15)
        v = r * i
        prompt = f"In un resistore da {r} ohm scorre una corrente di {i} ampere. Qual è la tensione ai suoi capi?"
        cmd = f"fisica ohm {r} , {i}"
        resp = (
            f"<THINK> Uso la legge di Ohm V = R * I con R={r} ohm e I={i} A. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {v} V_unit </OBS> "
            f"La differenza di potenziale ai capi del resistore è {v} V."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    if kind == "chem_moles":
        comp, mm, nome = rng.choice([
            ("H2O", 18, "acqua (H2O)"),
            ("CO2", 44, "anidride carbonica (CO2)"),
            ("NaCl", 58, "cloruro di sodio (NaCl)"),
            ("CH4", 16, "metano (CH4)"),
            ("O2", 32, "ossigeno molecolare (O2)"),
        ])
        n_mol = rng.randint(1, 10)
        mass = n_mol * mm
        prompt = f"Quante moli ci sono in {mass} g di {nome}?"
        cmd = f"chimica moli {comp} , {mass} g"
        resp = (
            f"<THINK> Calcolo le moli n = massa / massa molare per {comp} con {mass} g. </THINK> "
            f"<TOOL> {cmd} </TOOL> <OBS> {n_mol} mol </OBS> "
            f"In {mass} g di {comp} ci sono esattamente {n_mol} moli."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}

    # spatial_geo word problem
    d1, d2, comp = rng.choice([
        ("nord", "est", "nord_est"),
        ("nord", "ovest", "nord_ovest"),
        ("sud", "est", "sud_est"),
        ("sud", "ovest", "sud_ovest"),
    ])
    c1, c2, c3 = rng.sample(["Alfa", "Beta", "Gamma", "Delta", "Torre", "Porto"], 3)
    prompt = f"Su una mappa, {c1} si trova esattamente a {d1} di {c2}, e {c2} si trova esattamente a {d2} di {c3}. In che direzione si trova {c1} rispetto a {c3}?"
    cmd = f"spaziale a {d1} b ; b {d2} c |- GOAL a ? c"
    nice = comp.replace("_", "-")
    resp = (
        f"<THINK> Compongo gli spostamenti cardinali: {c1} {d1} di {c2}, {c2} {d2} di {c3}. </THINK> "
        f"<TOOL> {cmd} </TOOL> <OBS> {comp} </OBS> "
        f"{c1} si trova a {nice} rispetto a {c3}."
    )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool", "subsource": "word_problem_tool"}


# ---------------------------------------------------------------------------
# 3. Everyday Logic, Object-State Tracking & Anti-Parrot Common Sense
# ---------------------------------------------------------------------------

def sample_everyday_logic_sft_v12(rng: random.Random) -> dict[str, Any]:
    """Randomized everyday Italian logic with compact `<THINK>...</THINK>` (anti-parrot contrasts included!)."""
    kind = rng.choice(["object_container", "syllogism_valid", "syllogism_converse_trap", "transitivity", "trick_weight", "double_negation"])

    if kind == "object_container":
        person = rng.choice(_PEOPLE)
        obj1, obj2 = rng.sample(["le chiavi", "l'orologio", "il quaderno", "gli occhiali", "il caricabatterie", "la mela"], 2)
        container = rng.choice(["lo zaino", "la scatola rossa", "la borsa", "il cestino"])
        room1, room2 = rng.sample(["camera", "cucina", "salotto", "studio", "ingresso"], 2)
        if rng.random() < 0.55:
            prompt = (
                f"{person} mette {obj1} dentro {container} in {room1} e appoggia {obj2} sul tavolo. "
                f"Poi porta {container} chiuso in {room2}. Dove si trovano adesso {obj1}?"
            )
            resp = (
                f"<THINK> {obj1} sono dentro {container}; spostando {container} da {room1} a {room2}, anche il contenuto si sposta. </THINK> "
                f"Adesso {obj1} si trovano in {room2}, dentro {container}."
            )
        else:
            prompt = (
                f"{person} mette {obj1} dentro {container} in {room1} e lascia {obj2} sul tavolo della {room1}. "
                f"Poi sposta {container} in {room2}. Dove si trova adesso {obj2}?"
            )
            resp = (
                f"<THINK> Solo {container} (con {obj1}) viene spostato in {room2}; {obj2} era sul tavolo della {room1} e non è stato toccato. </THINK> "
                f"{obj2.capitalize()} si trova ancora in {room1}, sul tavolo."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}

    if kind == "syllogism_valid":
        a, b, c = rng.choice([
            ("i gatti", "mammiferi", "vertebrati"),
            ("i quadrati", "rettangoli", "poligoni"),
            ("i pini", "conifere", "piante"),
            ("i violini", "strumenti ad arco", "strumenti musicali"),
        ])
        prompt = f"Premesse: tutti {a} sono {b}, e tutti i {b} sono {c}. Segue necessariamente che tutti {a} sono {c}?"
        resp = (
            f"<THINK> È un sillogismo transitivo valido: A ⊂ B e B ⊂ C implica A ⊂ C. </THINK> "
            f"Sì, segue necessariamente per transitività che tutti {a} sono {c}."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}

    if kind == "syllogism_converse_trap":
        a, b, ex_item = rng.choice([
            ("i cani", "animali a quattro zampe", "un tavolo o un gatto"),
            ("i quadrati", "rettangoli", "un rettangolo non quadrato (es. 2x5)"),
            ("i medici", "laureati", "un ingegnere laureato"),
            ("i numeri multipli di 4", "numeri pari", "il numero 6"),
        ])
        subj = rng.choice(["X", "K", "un elemento Z"])
        prompt = f"Se tutti {a} sono {b}, e sappiamo che {subj} è tra i {b}, possiamo concludere con certezza che {subj} rientra tra {a}?"
        resp = (
            f"<THINK> Fallacia dell'affermazione del conseguente: A ⊂ B non implica B ⊂ A. </THINK> "
            f"No, non possiamo concluderlo con certezza: l'insieme dei {b} può essere più ampio (ad esempio {ex_item})."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}

    if kind == "transitivity":
        p1, p2, p3 = rng.sample(_PEOPLE, 3)
        adj, super_hi, super_lo = rng.choice([
            ("più alto", "il più alto", "il più basso"),
            ("più veloce", "il più veloce", "il più lento"),
            ("più giovane", "il più giovane", "il meno giovane"),
        ])
        ask_hi = rng.random() < 0.5
        q_target = super_hi if ask_hi else super_lo
        ans_person = p1 if ask_hi else p3
        # Randomize premise presentation order!
        premises = [f"{p1} è {adj} di {p2}", f"{p2} è {adj} di {p3}"]
        rng.shuffle(premises)
        prompt = f"Sappiamo che {premises[0]} e {premises[1]}. Chi è {q_target} tra i tre?"
        resp = (
            f"<THINK> Ordine completo dal maggiore al minore: {p1} > {p2} > {p3}. </THINK> "
            f"Tra i tre, {q_target} è {ans_person}."
        )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}

    if kind == "trick_weight":
        # Anti-parrot contrast: 50% equal masses ("pesano uguale"), 50% UNEQUAL masses (catches memorized reflex!)
        m1, m2 = rng.choice([("ferro", "piume"), ("piombo", "cotone"), ("oro", "carta"), ("mattoni", "lana")])
        if rng.random() < 0.5:
            kg = rng.choice([1, 2, 5])
            prompt = f"Pesa di più {kg} kg di {m1} o {kg} kg di {m2}?"
            resp = (
                f"<THINK> Entrambe le quantità hanno massa esattamente pari a {kg} kg; cambia solo il volume, non il peso. </THINK> "
                f"Pesano esattamente uguale: entrambi pesano {kg} kg (cambia solo il volume occupato)."
            )
        else:
            kg_lo = rng.randint(1, 3)
            kg_hi = kg_lo + rng.randint(1, 4)
            prompt = f"Pesa di più {kg_hi} kg di {m2} o {kg_lo} kg di {m1}?"
            resp = (
                f"<THINK> Confronto diretto delle masse: {kg_hi} kg > {kg_lo} kg, indipendentemente dal materiale. </THINK> "
                f"Pesano di più {kg_hi} kg di {m2}, perché {kg_hi} kg è una massa maggiore di {kg_lo} kg."
            )
        return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}

    # double_negation
    stmt_pos, stmt_neg = rng.choice([
        ("la biblioteca è aperta", "la biblioteca sia chiusa"),
        ("il treno è in orario", "il treno non sia in orario"),
        ("il sensore funziona", "il sensore non funzioni"),
    ])
    prompt = f"Se qualcuno dice 'Non è vero che {stmt_neg}', che cosa significa in pratica?"
    resp = (
        f"<THINK> Una doppia negazione si annulla: negare '{stmt_neg}' afferma il contrario. </THINK> "
        f"Significa che {stmt_pos}."
    )
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "everyday_logic"}


# ---------------------------------------------------------------------------
# 4. Faithful In-Context Reading Comprehension & Grounded `<ABSTAIN>` (RAG)
# ---------------------------------------------------------------------------

def sample_in_context_rag_sft_v12(rng: random.Random) -> dict[str, Any]:
    """Generate an UNSEEN randomized Italian short passage + strictly grounded Q&A (70% answerable, 30% `<ABSTAIN>`!).
    Directly trains Pointer-Copy + DeltaNet to read the user's text faithfully without hallucinating outside facts.
    """
    proj_names = ("Progetto Helios", "Missione Boreale", "Piano Vespera", "Iniziativa Solis", "Archivio Nordia", "Rete Orione")
    cities = ("Verona", "Trieste", "Parma", "Cagliari", "Perugia", "Brescia", "Salerno", "Trento")
    leads = ("Dott.ssa Elena Conti", "Ing. Matteo Ferri", "Prof. Luca Serra", "Arch. Chiara Bellini", "Dott. Davide Moretti")
    months = ("gennaio", "marzo", "maggio", "luglio", "settembre", "novembre")

    proj = rng.choice(proj_names)
    city = rng.choice(cities)
    lead = rng.choice(leads)
    month = rng.choice(months)
    year = rng.randint(2024, 2029)
    budget = rng.randint(120, 950)
    sensors = rng.randint(14, 88)

    passage = (
        f"Il {proj} è stato avviato a {city} nel mese di {month} {year} sotto il coordinamento di {lead}. "
        f"L'iniziativa dispone di un budget approvato di {budget} mila euro e prevede l'installazione di {sensors} sensori ambientali."
    )

    if rng.random() < 0.70:
        q_kind = rng.choice(["who", "where_when", "budget", "sensors", "summary"])
        if q_kind == "who":
            q = f"Chi coordina il {proj} secondo il testo?"
            ans = f"Secondo il testo, il {proj} è coordinato da {lead}."
        elif q_kind == "where_when":
            q = f"Dove e quando è stato avviato il {proj}?"
            ans = f"Secondo il testo, è stato avviato a {city} nel mese di {month} {year}."
        elif q_kind == "budget":
            q = f"Qual è il budget approvato indicato nel brano?"
            ans = f"Il brano indica un budget approvato di {budget} mila euro."
        elif q_kind == "sensors":
            q = f"Quanti sensori ambientali prevede il progetto?"
            ans = f"Il progetto prevede l'installazione di {sensors} sensori ambientali."
        else:
            q = "Riassumi in una sola frase i dati principali del testo."
            ans = f"Il {proj}, coordinato da {lead} a {city} dal {month} {year}, ha un budget di {budget} mila euro per installare {sensors} sensori ambientali."
        prompt = f"Leggi attentamente il testo seguente e rispondi SOLO in base a ciò che è scritto:\n\"{passage}\"\nDomanda: {q}"
        return {"prompt": prompt, "response": ans, "answerable": True, "source": "in_context_rag"}

    # 30% Unanswerable from the given passage -> MUST `<ABSTAIN>` honestly without hallucinating!
    missing_q, missing_item = rng.choice([
        (f"Qual è la data di chiusura prevista per il {proj}?", "la data di chiusura prevista"),
        (f"Quale azienda privata fornisce i sensori del {proj}?", "il nome dell'azienda fornitrice dei sensori"),
        (f"Quanti dipendenti lavorano a tempo pieno al {proj}?", "il numero di dipendenti"),
        (f"Qual è l'indirizzo email di contatto di {lead}?", "l'indirizzo email di contatto"),
    ])
    prompt = f"Leggi attentamente il testo seguente e rispondi SOLO in base a ciò che è scritto (se manca il dato, dillo):\n\"{passage}\"\nDomanda: {missing_q}"
    ans = f"<ABSTAIN> Il testo fornito non indica {missing_item}, quindi non posso rispondere senza inventare."
    return {"prompt": prompt, "response": ans, "answerable": False, "source": "in_context_rag_abstain"}
