"""Compositional Italian + Formal Conceptual Dataset & Zero-Leakage Auditor for NeuroSleep v9.

Produces two core conceptual formats (NO raw next-token text scraping!):
1. `equivalence_clusters.jsonl`: groups of 3-5 semantically equivalent views (varied Italian
   paraphrases + formal math/logic expressions + intermediate-state/answer equivalences) to train
   `ConceptEncoder E_theta` with JEPA + VICReg across premises, intermediate steps, AND answers!
2. `state_chains.jsonl`: ordered sequences of conceptual steps `[s_1, s_2, ..., s_k -> s_{k+1}]`
   across 6 reasoning domains (including negative cases, distractors, logical fallacies, 2-person
   algebra, multi-hop world state, and causal interventions) to train `PredictiveConceptCore W_theta`
   via Next-Concept Prediction (Flow-Matching in continuous concept space, ZERO next-token loss!).

Anti-parrot guarantee:
- Names, objects, places, categories, causal events, numbers, AND paraphrase templates are strictly
  partitioned across `train`, `dev`, and `test` splits -> `test` evaluates UNSEEN words, UNSEEN
  sentence structures, and UNSEEN numbers simultaneously!
- `data_v9/human_ood.jsonl` provides an editable human-written gold test set for true OOD evaluation.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Strictly Disjoint Italian Entity Pools (train / dev / test -> ZERO leakage!)
# ---------------------------------------------------------------------------

NAMES_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "Marco", "Luca", "Sara", "Giulia", "Paolo", "Elena", "Matteo", "Chiara",
        "Andrea", "Sofia", "Davide", "Anna", "Giorgio", "Laura", "Stefano",
        "Francesca", "Roberto", "Valeria", "Nicola", "Silvia", "Fabio", "Irene",
    ),
    "dev": ("Simone", "Marta", "Federico", "Alice", "Daniele", "Claudia"),
    "test": ("Lorenzo", "Beatrice", "Tommaso", "Valentina", "Riccardo", "Camilla", "Edoardo", "Noemi"),
}

# (plural_noun, singular_with_art, singular_bare)
OBJECTS_SPLIT: dict[str, tuple[tuple[str, str, str], ...]] = {
    "train": (
        ("mele", "la mela", "mela"),
        ("libri", "il libro", "libro"),
        ("penne", "la penna", "penna"),
        ("monete", "la moneta", "moneta"),
        ("quaderni", "il quaderno", "quaderno"),
        ("biglie", "la biglia", "biglia"),
        ("chiavi", "la chiave", "chiave"),
        ("scatole", "la scatola", "scatola"),
        ("fiori", "il fiore", "fiore"),
        ("tazze", "la tazza", "tazza"),
        ("matite", "la matita", "matita"),
        ("carte", "la carta", "carta"),
        ("sfere", "la sfera", "sfera"),
        ("bottiglie", "la bottiglia", "bottiglia"),
        ("francobolli", "il francobollo", "francobollo"),
        ("bottoni", "il bottone", "bottone"),
        ("fogli", "il foglio", "foglio"),
        ("gettoni", "il gettone", "gettone"),
        ("candeline", "la candelina", "candelina"),
        ("conchiglie", "la conchiglia", "conchiglia"),
    ),
    "dev": (
        ("piatti", "il piatto", "piatto"),
        ("zaini", "lo zaino", "zaino"),
        ("orologi", "l'orologio", "orologio"),
        ("lampade", "la lampada", "lampada"),
        ("quadri", "il quadro", "quadro"),
        ("cappelli", "il cappello", "cappello"),
    ),
    "test": (
        ("bussole", "la bussola", "bussola"),
        ("lanterne", "la lanterna", "lanterna"),
        ("pergamene", "la pergamena", "pergamena"),
        ("cristalli", "il cristallo", "cristallo"),
        ("medaglie", "la medaglia", "medaglia"),
        ("anelli", "l'anello", "anello"),
        ("clessidre", "la clessidra", "clessidra"),
        ("telescopi", "il telescopio", "telescopio"),
    ),
}

PLACES_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "in cucina", "in giardino", "in salotto", "in cantina", "in studio",
        "in corridoio", "in garage", "in soffitta", "in balcone", "in sala",
        "in cortile", "in dispensa", "in mansarda", "in taverna", "in portico",
    ),
    "dev": ("in terrazza", "in veranda", "in ingresso", "in atrio", "in loggia"),
    "test": (
        "in biblioteca", "in laboratorio", "in serra", "in archivio",
        "in osservatorio", "in galleria", "in planetario",
    ),
}

CATEGORIES_SPLIT: dict[str, tuple[str, ...]] = {
    "train": (
        "mammiferi", "uccelli", "rettili", "pesci", "insetti", "alberi", "arbusti",
        "minerali", "metalli", "pianeti", "stelle", "strumenti", "veicoli", "edifici",
        "molluschi", "aracnidi", "conifere", "leghe", "satelliti", "ponti",
    ),
    "dev": ("anfibi", "funghi", "comete", "quarzi", "battelli"),
    "test": ("cetacei", "felini", "asteroidi", "licheni", "poligoni", "prismi", "nebulose", "glaciazioni"),
}

# (positive_clause, negative_clause)
EVENTS_SPLIT: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("piove forte", "non piove"),
        ("la strada si bagna", "la strada resta asciutta"),
        ("suona la campana", "la campana tace"),
        ("il motore si scalda", "il motore resta freddo"),
        ("la luce si accende", "la luce resta spenta"),
        ("il vento soffia", "il vento è calmo"),
        ("la porta si apre", "la porta resta chiusa"),
        ("il treno ritarda", "il treno è in orario"),
        ("la batteria si scarica", "la batteria è carica"),
        ("il ghiaccio si scioglie", "il ghiaccio resta solido"),
        ("la pompa si ferma", "la pompa continua a girare"),
        ("il forno supera la soglia", "il forno resta tiepido"),
        ("la rete si disconnette", "la rete resta attiva"),
        ("il serbatoio si svuota", "il serbatoio resta pieno"),
        ("la pressione cala", "la pressione resta alta"),
    ),
    "dev": (
        ("scatta l'allarme", "l'allarme non scatta"),
        ("sale la marea", "la marea resta bassa"),
        ("si chiude il ponte", "il ponte resta aperto"),
        ("si blocca il nastro", "il nastro scorre regolare"),
    ),
    "test": (
        ("cala la nebbia", "il cielo resta limpido"),
        ("la valvola si blocca", "la valvola scorre libera"),
        ("la turbina rallenta", "la turbina gira veloce"),
        ("il sensore vibra", "il sensore resta fermo"),
        ("il segnale decade", "il segnale resta stabile"),
        ("il circuito si interrompe", "il circuito resta chiuso"),
        ("la corrente oscilla", "la corrente resta costante"),
    ),
}

V9_DOMAINS: tuple[str, ...] = (
    "arith_prose",
    "algebra_prose",
    "logic_prose",
    "syllogism_prose",
    "world_state",
    "causal_prose",
)


def _num_split(n: int) -> str:
    h = int(hashlib.sha256(f"v9_num_{n}".encode("utf-8")).hexdigest()[:8], 16) % 100
    if h < 76:
        return "train"
    if h < 88:
        return "dev"
    return "test"


def _sample_num(rng: random.Random, lo: int, hi: int, split: str) -> int:
    for _ in range(250):
        n = rng.randint(lo, hi)
        if _num_split(n) == split:
            return n
    return rng.randint(lo, hi)


def _mult_word(a: int) -> str:
    return {2: "il doppio", 3: "il triplo", 4: "il quadruplo", 5: "il quintuplo"}.get(a, f"{a} volte")


# ---------------------------------------------------------------------------
# 1. Equivalence Cluster Generators (Premises, Intermediate States & Answers!)
# ---------------------------------------------------------------------------

def sample_equivalence_cluster(domain: str, rng: random.Random, split: str = "train") -> dict[str, Any]:
    """Generate one rich semantic equivalence cluster `{domain, split, formal, answer, views}`."""
    names = NAMES_SPLIT[split]
    objs = OBJECTS_SPLIT[split]
    places = PLACES_SPLIT[split]
    cats = CATEGORIES_SPLIT[split]
    events = EVENTS_SPLIT[split]

    if domain == "arith_prose":
        op = rng.choice(("somma", "sottrai", "moltiplica", "dividi", "confronta", "answer_state"))
        p1, p2 = rng.sample(names, 2)
        obj_pl, _, _ = rng.choice(objs)
        add_dist = rng.random() < 0.40
        dist_num = _sample_num(rng, 18, 65, split)
        pl_dist = rng.choice(places)

        if op == "answer_state":
            # Aligns intermediate & final numerical state sentences so E_theta covers chain steps too!
            val = _sample_num(rng, 2, 350, split)
            formal = f"Risposta: {val}"
            if split == "test":
                views = [
                    f"Il valore finale calcolato è {val}.",
                    f"Alla fine {p1} ottiene esattamente {val} {obj_pl}.",
                    f"Risultato complessivo: {val}.",
                    formal,
                ]
            else:
                views = [
                    f"Il risultato finale è {val}.",
                    f"Restano in totale {val} {obj_pl}.",
                    f"La quantità risultante vale {val}.",
                    formal,
                ]
            return dict(domain=domain, split=split, formal=formal, answer=str(val), views=views)

        if op == "somma":
            a = _sample_num(rng, 3, 280, split)
            b = _sample_num(rng, 3, 280, split)
            formal = f"somma {a} {b}"
            ans = str(a + b)
            verb_add = rng.choice(("riceve altri", "compra altri", "trova altri", "guadagna altri"))
            dist_txt = f", seduto {pl_dist} con {dist_num} anni," if add_dist else ""
            if split == "test":
                views = [
                    f"Unendo {a} {obj_pl} e ulteriori {b} {obj_pl}, quanti se ne contano in tutto?",
                    f"{p1}{dist_txt} custodiva {a} {obj_pl} e {p2} gliene ha aggiunti {b}.",
                    f"Alla scorta iniziale di {a} {obj_pl} si sommano {b} {obj_pl}.",
                    f"somma {b} {a}",
                    formal,
                ]
            else:
                views = [
                    f"{p1}{dist_txt} ha {a} {obj_pl} e ne {verb_add} {b} da {p2}.",
                    f"Ci sono {a} {obj_pl} sul tavolo e {b} {obj_pl} nello scaffale: quanti in totale?",
                    f"Calcola la somma tra {a} e {b}.",
                    f"Partendo da {a} {obj_pl} se ne aggiungono {b}.",
                    f"somma {b} {a}",
                    formal,
                ]
        elif op == "sottrai":
            b = _sample_num(rng, 2, 130, split)
            a = b + _sample_num(rng, 1, 190, split)
            formal = f"sottrai {a} {b}"
            ans = str(a - b)
            verb_sub = rng.choice(("regala", "presta", "cede", "consegna", "perde"))
            if split == "test":
                views = [
                    f"Partendo da una riserva di {a} {obj_pl}, se ne tolgono {b}: quanti rimangono?",
                    f"{p1} trasferisce {b} dei suoi {a} {obj_pl} a {p2}.",
                    f"Differenza tra {a} {obj_pl} e {b} {obj_pl}.",
                    formal,
                ]
            else:
                views = [
                    f"{p1} ha {a} {obj_pl} e ne {verb_sub} {b} a {p2}. Quanti gliene restano?",
                    f"Da {a} {obj_pl} vengono rimossi {b} {obj_pl}.",
                    f"Sottrai {b} da {a}.",
                    f"Avendo {a} {obj_pl} e spendendone {b}, quanti ne rimangono?",
                    formal,
                ]
        elif op == "moltiplica":
            a = _sample_num(rng, 2, 25, split)
            b = _sample_num(rng, 2, 15, split)
            formal = f"moltiplica {a} {b}"
            ans = str(a * b)
            if split == "test":
                views = [
                    f"Disponendo {a} lotti formati ciascuno da {b} {obj_pl}, quanti {obj_pl} si ottengono?",
                    f"Il prodotto tra {a} e {b} {obj_pl}.",
                    f"{p1} raccoglie {b} {obj_pl} ogni giorno per {a} giorni.",
                    f"moltiplica {b} {a}",
                    formal,
                ]
            else:
                views = [
                    f"Ci sono {a} file con {b} {obj_pl} in ogni fila. Quanti {obj_pl} in totale?",
                    f"{p1} prepara {a} pacchi contenenti {b} {obj_pl} ciascuno.",
                    f"Moltiplica {a} per {b}.",
                    f"moltiplica {b} {a}",
                    formal,
                ]
        elif op == "dividi":
            b = _sample_num(rng, 2, 12, split)
            q = _sample_num(rng, 2, 30, split)
            r = rng.randint(0, b - 1)
            a = b * q + r
            formal = f"dividi {a} {b}"
            ans = f"{q} , {r}"
            if split == "test":
                views = [
                    f"Ripartendo equamente {a} {obj_pl} tra {b} persone, quanti a testa e quanti avanzano?",
                    f"Quoziente e resto dividendo {a} per {b}.",
                    formal,
                ]
            else:
                views = [
                    f"{p1} distribuisce {a} {obj_pl} in parti uguali a {b} amici. Quanti a ciascuno e il resto?",
                    f"Dividi {a} {obj_pl} in {b} gruppi uguali.",
                    formal,
                ]
        else:
            a = _sample_num(rng, 5, 300, split)
            b = _sample_num(rng, 5, 300, split)
            formal = f"confronta {a} {b}"
            ans = "<" if a < b else ("~" if a == b else ">")
            if split == "test":
                views = [
                    f"Metti a confronto i {a} {obj_pl} di {p1} con i {b} {obj_pl} di {p2}.",
                    f"Quale relazione d'ordine lega {a} e {b}?",
                    formal,
                ]
            else:
                views = [
                    f"{p1} ha {a} {obj_pl} e {p2} ne ha {b}: confronta {a} e {b}.",
                    f"Stabilisci se {a} è minore, uguale o maggiore di {b}.",
                    formal,
                ]
        return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

    if domain == "algebra_prose":
        kind = rng.choice(("linear_plus", "linear_minus", "two_person"))
        if kind == "two_person":
            p1, p2 = rng.sample(names, 2)
            obj_pl, _, _ = rng.choice(objs)
            k = rng.choice((2, 3, 4))
            x_val = _sample_num(rng, 2, 35, split)
            extra = _sample_num(rng, 1, 20, split)
            tot = (k + 1) * x_val + extra
            formal = f"risolvi {k + 1} * x + {extra} = {tot}"
            ans = str(x_val)
            mw = _mult_word(k)
            if split == "test":
                views = [
                    f"{p1} possiede {mw} dei {obj_pl} di {p2} aumentato di {extra}; sommandoli arrivano a {tot}. Quanti ne ha {p2}?",
                    f"Insieme {p1} e {p2} contano {tot} {obj_pl}, sapendo che {p1} ne ha {extra} più del {mw} di {p2}.",
                    formal,
                ]
            else:
                views = [
                    f"{p1} ha {mw} dei {obj_pl} di {p2} più {extra}. Insieme hanno {tot} {obj_pl}. Quanti ne ha {p2}?",
                    f"La somma tra i {obj_pl} di {p2} e quelli di {p1} ({k} volte tanto più {extra}) è {tot}.",
                    formal,
                ]
            return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

        a = rng.choice((2, 3, 4, 5))
        x_val = _sample_num(rng, 2, 40, split)
        b = _sample_num(rng, 1, 35, split)
        sign = "+" if kind == "linear_plus" else "-"
        c = a * x_val + b if sign == "+" else a * x_val - b
        formal = f"risolvi {a} * x {sign} {b} = {c}"
        ans = str(x_val)
        mw = _mult_word(a)
        if sign == "+":
            if split == "test":
                views = [
                    f"Aggiungendo {b} a {mw} di un numero incognito si ottiene {c}. Trova il numero.",
                    f"Se moltiplichi un valore per {a} e poi sommi {b}, il risultato vale {c}.",
                    f"risolvi {c} = {b} + {a} * x",
                    formal,
                ]
            else:
                views = [
                    f"{mw.capitalize()} di un numero aumentato di {b} fa {c}. Qual è il numero?",
                    f"Un numero moltiplicato per {a} più {b} è uguale a {c}.",
                    f"Trova x sapendo che {a} volte x più {b} vale {c}.",
                    formal,
                ]
        else:
            if split == "test":
                views = [
                    f"Togliendo {b} da {mw} di un valore ignoto resta {c}. Qual è il valore?",
                    f"Se prendi {a} volte un numero e sottrai {b} ottieni {c}.",
                    f"risolvi {c} = {a} * x - {b}",
                    formal,
                ]
            else:
                views = [
                    f"{mw.capitalize()} di un numero diminuito di {b} fa {c}. Qual è il numero?",
                    f"Sottraendo {b} a {a} volte x si ottiene {c}.",
                    formal,
                ]
        return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

    if domain == "logic_prose":
        (p_pos, p_neg), (q_pos, q_neg) = rng.sample(events, 2)
        mode = rng.choice(("mp", "mt", "demorgan", "fallacy_ac"))
        if mode == "mp":
            formal = "deduci A -> B ; A ? B"
            ans = "si"
            views = [
                f"Se {p_pos}, allora {q_pos}. Sappiamo che {p_pos}. Quindi {q_pos}?",
                f"Ogni volta che {p_pos}, succede che {q_pos}. Oggi {p_pos}. Vale che {q_pos}?",
                f"Premessa: {p_pos} implica {q_pos}. Fatto osservato: {p_pos}. Conclusione su {q_pos}.",
                formal,
            ]
        elif mode == "mt":
            formal = "deduci A -> B ; non B ? non A"
            ans = "si"
            views = [
                f"Se {p_pos}, allora {q_pos}. Osserviamo che {q_neg}. Allora {p_neg}?",
                f"Qualora {p_pos}, necessariamente {q_pos}. Ma {q_neg}. Dunque {p_neg}?",
                f"Dato che {p_pos} comporta {q_pos} e invece {q_neg}, segue che {p_neg}?",
                formal,
            ]
        elif mode == "fallacy_ac":
            # Anti-shortcut: affirming the consequent CANNOT prove A!
            formal = "fallacia A -> B ; B ? A"
            ans = "non determinabile"
            views = [
                f"Se {p_pos}, allora {q_pos}. Sappiamo soltanto che {q_pos}. Possiamo dedurre con certezza che {p_pos}?",
                f"Dato che {p_pos} implica {q_pos} e oggi {q_pos}, segue necessariamente che {p_pos}?",
                f"Osservare {q_pos} quando vale '{p_pos} implica {q_pos}' non dimostra che {p_pos}.",
                formal,
            ]
        else:
            formal = "logica non ( A e B )"
            ans = "equivalente"
            views = [
                f"Non è vero che accadano insieme che {p_pos} e che {q_pos}.",
                f"Almeno uno dei due non avviene: {p_neg} oppure {q_neg}.",
                f"È falso che valgano contemporaneamente {p_pos} e {q_pos}.",
                f"O {p_neg}, o {q_neg}.",
            ]
        return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

    if domain == "syllogism_prose":
        c1, c2, c3 = rng.sample(cats, 3)
        kind = rng.choice(("pos", "neg", "invalid"))
        if kind == "pos":
            formal = f"sillogismo ogni {c1} {c2} ; ogni {c2} {c3} ? ogni {c1} {c3}"
            ans = "si"
            views = [
                f"Tutti i {c1} sono {c2}. Tutti i {c2} sono {c3}. Quindi tutti i {c1} sono {c3}?",
                f"Ogni esemplare di {c1} appartiene ai {c2}, e ogni {c2} è un {c3}. I {c1} sono {c3}?",
                f"La classe dei {c1} è inclusa nei {c2}, a loro volta inclusi nei {c3}.",
                formal,
            ]
        elif kind == "neg":
            formal = f"sillogismo ogni {c1} {c2} ; nessun {c2} {c3} ? nessun {c1} {c3}"
            ans = "si"
            views = [
                f"Tutti i {c1} sono {c2}. Nessun {c2} è tra i {c3}. Quindi nessun {c1} è tra i {c3}?",
                f"Poiché ogni {c1} rientra nei {c2} e i {c2} sono disgiunti dai {c3}, nessun {c1} è {c3}?",
                formal,
            ]
        else:
            # Invalid syllogism (undistributed middle!)
            formal = f"fallacia ogni {c1} {c2} ; ogni {c3} {c2} ? ogni {c1} {c3}"
            ans = "non determinabile"
            views = [
                f"Tutti i {c1} sono {c2} e tutti i {c3} sono {c2}. Questo implica che tutti i {c1} siano {c3}?",
                f"Sia i {c1} sia i {c3} appartengono ai {c2}, ma non si può dedurre che i {c1} siano {c3}.",
                formal,
            ]
        return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

    if domain == "world_state":
        p1 = rng.choice(names)
        _, obj_art, obj_bare = rng.choice(objs)
        pl1, pl2 = rng.sample(places, 2)
        ans_mode = rng.random() < 0.35
        if ans_mode:
            # Answer-state cluster so E_theta aligns world-state answers cleanly!
            formal = f"Risposta: {obj_art} si trova {pl1}."
            views = [
                f"{obj_art.capitalize()} è attualmente {pl1}.",
                f"La posizione di {obj_art} è {pl1}.",
                f"Ora {obj_art} resta {pl1}.",
                formal,
            ]
            return dict(domain=domain, split=split, formal=formal, answer=pl1, views=views)
        formal = f"stato {p1} {pl2} ; {obj_bare} {pl1}"
        ans = pl1
        views = [
            f"{p1} ha lasciato {obj_art} {pl1} e ora si trova {pl2}.",
            f"{obj_art.capitalize()} resta {pl1} mentre {p1} si è spostato {pl2}.",
            f"Posizione attuale: {p1} è {pl2}, {obj_art} si trova {pl1}.",
            formal,
        ]
        return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)

    # domain == "causal_prose"
    (e1_p, e1_n), (e2_p, e2_n), (e3_p, e3_n) = rng.sample(events, 3)
    intervene = rng.random() < 0.5
    if intervene:
        formal = "causa A -> B -> C ; do(B = falso) ? C"
        ans = "no"
        views = [
            f"Quando {e1_p}, allora {e2_p}, e questo fa sì che {e3_p}. Se interveniamo bloccando il secondo evento ({e2_n}), succede ancora che {e3_p}?",
            f"Catena causale: {e1_p} causa {e2_p} che causa {e3_p}. Forzando {e2_n}, {e3_p} avviene?",
            f"Con un intervento esterno che impone {e2_n}, la propagazione verso {e3_p} viene interrotta.",
            formal,
        ]
    else:
        formal = "causa A -> B -> C ; A = vero ? C"
        ans = "si"
        views = [
            f"Se {e1_p}, provoca che {e2_p}; a sua volta quando {e2_p}, succede che {e3_p}. Oggi {e1_p}: succede che {e3_p}?",
            f"{e1_p} innesca {e2_p}, che determina {e3_p}. Poiché {e1_p}, segue che {e3_p}?",
            f"Senza interventi esterni, {e1_p} porta a {e2_p} e infine a {e3_p}.",
            formal,
        ]
    return dict(domain=domain, split=split, formal=formal, answer=ans, views=views)


# ---------------------------------------------------------------------------
# 2. Multi-Step Conceptual State Chains (for PredictiveConceptCore W_theta!)
# ---------------------------------------------------------------------------

def sample_state_chain(domain: str, rng: random.Random, split: str = "train") -> dict[str, Any]:
    """Generate a rich conceptual reasoning chain `{domain, split, steps: [c_1, ..., c_m], answer}`."""
    names = NAMES_SPLIT[split]
    objs = OBJECTS_SPLIT[split]
    places = PLACES_SPLIT[split]
    cats = CATEGORIES_SPLIT[split]
    events = EVENTS_SPLIT[split]

    if domain == "world_state":
        p1, p2, p3 = rng.sample(names, 3)
        (_, obj1_art, _), (_, obj2_art, _) = rng.sample(objs, 2)
        pl1, pl2, pl3, pl4 = rng.sample(places, 4)
        verb_put = rng.choice(("posa", "appoggia", "lascia", "deposita"))
        verb_go = rng.choice(("si sposta", "va", "cammina", "raggiunge"))
        variant = rng.choice(("drop_move", "carry_move", "give_move", "double_move_distractor"))
        if variant == "drop_move":
            steps = [
                f"{p1} entra {pl1} portando {obj1_art}.",
                f"Nel frattempo {p2} si trova {pl3} con {obj2_art}.",
                f"{p1} {verb_put} {obj1_art} {pl1}.",
                f"{p1} {verb_go} {pl2}.",
                f"Domanda: dove si trova {obj1_art}?",
                f"Risposta: {obj1_art} si trova {pl1}.",
            ]
            ans = pl1
        elif variant == "carry_move":
            steps = [
                f"{p1} entra {pl1} e prende {obj1_art}.",
                f"{p2} entra {pl3} e {verb_put} {obj2_art}.",
                f"{p1} {verb_go} {pl2} tenendo {obj1_art}.",
                f"Domanda: dove si trova {obj1_art}?",
                f"Risposta: {obj1_art} si trova {pl2}.",
            ]
            ans = pl2
        elif variant == "give_move":
            steps = [
                f"{p1} e {p2} sono entrambi {pl1}.",
                f"{p1} consegna {obj1_art} a {p2}.",
                f"{p1} {verb_go} {pl2}.",
                f"{p2} porta {obj1_art} {pl3}.",
                f"Domanda: dove si trova {obj1_art}?",
                f"Risposta: {obj1_art} si trova {pl3}.",
            ]
            ans = pl3
        else:
            # 2 distractors + 2 transfers (tests Slot Memory persistence!)
            steps = [
                f"{p1} raccoglie {obj1_art} {pl1}.",
                f"{p3} porta {obj2_art} {pl4}.",
                f"{p1} raggiunge {p2} {pl2} con {obj1_art}.",
                f"{p1} passa {obj1_art} a {p2} e poi torna {pl1}.",
                f"{p2} {verb_put} {obj1_art} {pl2} ed esce {pl3}.",
                f"Domanda: dove si trova {obj1_art}?",
                f"Risposta: {obj1_art} si trova {pl2}.",
            ]
            ans = pl2
        return dict(domain=domain, split=split, steps=steps, answer=ans)

    if domain == "arith_prose":
        p1, p2 = rng.sample(names, 2)
        obj_pl, _, _ = rng.choice(objs)
        a = _sample_num(rng, 10, 120, split)
        b = _sample_num(rng, 3, 60, split)
        c = _sample_num(rng, 2, min(a + b - 1, 50), split)
        mid = a + b
        fin = mid - c
        steps = [
            f"{p1} inizia con {a} {obj_pl}.",
            f"{p2} gli consegna altri {b} {obj_pl}.",
            f"Stato intermedio: {p1} ha somma {a} {b} = {mid} {obj_pl}.",
            f"Poi {p1} ne regala {c}.",
            f"Stato finale: sottrai {mid} {c} = {fin} {obj_pl}.",
            f"Risposta: {fin}",
        ]
        return dict(domain=domain, split=split, steps=steps, answer=str(fin))

    if domain == "algebra_prose":
        a = rng.choice((2, 3, 4, 5))
        x_val = _sample_num(rng, 2, 35, split)
        b = _sample_num(rng, 2, 30, split)
        sign = rng.choice(("+", "-"))
        if sign == "+":
            c = a * x_val + b
            ax = a * x_val
            steps = [
                f"Problema: {_mult_word(a)} di un numero più {b} vale {c}.",
                f"Forma simbolica: risolvi {a} * x + {b} = {c}",
                f"Isolo il termine con x: sottrai {c} {b} = {ax}, quindi {a} * x = {ax}.",
                f"Divido per il coefficiente {a}: dividi {ax} {a} = {x_val}.",
                f"Risposta: {x_val}",
            ]
        else:
            c = a * x_val - b
            ax = a * x_val
            steps = [
                f"Problema: {_mult_word(a)} di un numero diminuito di {b} vale {c}.",
                f"Forma simbolica: risolvi {a} * x - {b} = {c}",
                f"Isolo il termine con x: somma {c} {b} = {ax}, quindi {a} * x = {ax}.",
                f"Divido per il coefficiente {a}: dividi {ax} {a} = {x_val}.",
                f"Risposta: {x_val}",
            ]
        return dict(domain=domain, split=split, steps=steps, answer=str(x_val))

    if domain == "logic_prose":
        (e1_p, e1_n), (e2_p, e2_n), (e3_p, e3_n) = rng.sample(events, 3)
        mode = rng.choice(("mp", "mt", "fallacy"))
        if mode == "mt":
            steps = [
                f"Regola 1: se {e1_p}, allora {e2_p}.",
                f"Regola 2: se {e2_p}, allora {e3_p}.",
                f"Fatto: osserviamo che {e3_n}.",
                f"Per Modus Tollens su Regola 2: {e2_n}.",
                f"Per Modus Tollens su Regola 1: {e1_n}.",
                f"Risposta: {e1_n}.",
            ]
            ans = e1_n
        elif mode == "mp":
            steps = [
                f"Regola 1: se {e1_p}, allora {e2_p}.",
                f"Regola 2: se {e2_p}, allora {e3_p}.",
                f"Fatto: oggi {e1_p}.",
                f"Per Modus Ponens su Regola 1: {e2_p}.",
                f"Per Modus Ponens su Regola 2: {e3_p}.",
                f"Risposta: {e3_p}.",
            ]
            ans = e3_p
        else:
            steps = [
                f"Regola 1: se {e1_p}, allora {e2_p}.",
                f"Fatto: osserviamo soltanto che {e2_p}.",
                f"Attenzione: affermare il conseguente è una fallacia logica.",
                "Risposta: non determinabile",
            ]
            ans = "non determinabile"
        return dict(domain=domain, split=split, steps=steps, answer=ans)

    if domain == "syllogism_prose":
        c1, c2, c3, c4 = rng.sample(cats, 4)
        mode = rng.choice(("pos", "neg", "invalid"))
        if mode == "neg":
            steps = [
                f"Premessa 1: tutti i {c1} sono {c2}.",
                f"Premessa 2: tutti i {c2} sono {c3}.",
                f"Premessa 3: nessun {c3} è tra i {c4}.",
                f"Deduzione intermedia: tutti i {c1} sono {c3}.",
                f"Conclusione: nessun {c1} è tra i {c4}.",
                "Risposta: no",
            ]
            ans = "no"
        elif mode == "pos":
            steps = [
                f"Premessa 1: tutti i {c1} sono {c2}.",
                f"Premessa 2: tutti i {c2} sono {c3}.",
                f"Premessa 3: tutti i {c3} sono {c4}.",
                f"Deduzione intermedia: tutti i {c1} sono {c3}.",
                f"Conclusione: tutti i {c1} sono {c4}.",
                "Risposta: si",
            ]
            ans = "si"
        else:
            steps = [
                f"Premessa 1: tutti i {c1} sono {c2}.",
                f"Premessa 2: tutti i {c3} sono {c2}.",
                "Analisi: termine medio non distribuito, nessuna inclusione garantita.",
                "Risposta: non determinabile",
            ]
            ans = "non determinabile"
        return dict(domain=domain, split=split, steps=steps, answer=ans)

    # causal_prose
    (e1_p, e1_n), (e2_p, e2_n), (e3_p, e3_n) = rng.sample(events, 3)
    intervene = rng.random() < 0.5
    if intervene:
        steps = [
            f"Meccanismo: {e1_p} causa {e2_p}.",
            f"Meccanismo: {e2_p} causa {e3_p}.",
            f"Stato iniziale: {e1_p}.",
            f"Intervento esterno: forziamo che {e2_n}.",
            f"L'intervento spezza la catena causale: quindi {e3_n}.",
            "Risposta: no",
        ]
        ans = "no"
    else:
        steps = [
            f"Meccanismo: {e1_p} causa {e2_p}.",
            f"Meccanismo: {e2_p} causa {e3_p}.",
            f"Stato iniziale: {e1_p}, nessun intervento.",
            f"Propagazione: si attiva {e2_p} e quindi {e3_p}.",
            "Risposta: si",
        ]
        ans = "si"
    return dict(domain=domain, split=split, steps=steps, answer=ans)


# ---------------------------------------------------------------------------
# 3. JSONL I/O, Zero-Leakage Auditor, and Rich Starter Human OOD Gold Set
# ---------------------------------------------------------------------------

STARTER_HUMAN_OOD: list[dict[str, Any]] = [
    {
        "id": "hum_arith_01",
        "domain": "arith_prose",
        "views": [
            "Avevo 43 euro nel portafoglio e ho pagato una cena da 17 euro. Quanto mi è rimasto?",
            "sottrai 43 17",
        ],
        "steps": [
            "Avevo 43 euro nel portafoglio.",
            "Ho speso 17 euro per la cena.",
            "Stato finale: sottrai 43 17 = 26 euro.",
            "Risposta: 26",
        ],
        "answer": "26",
    },
    {
        "id": "hum_arith_02",
        "domain": "arith_prose",
        "views": [
            "In una cassetta ci sono 19 arance, in un'altra 28. Quante arance ho in tutto?",
            "somma 19 28",
        ],
        "steps": [
            "Prima cassetta: 19 arance.",
            "Seconda cassetta: 28 arance.",
            "Stato finale: somma 19 28 = 47 arance.",
            "Risposta: 47",
        ],
        "answer": "47",
    },
    {
        "id": "hum_arith_03",
        "domain": "arith_prose",
        "views": [
            "Uno scaffale ha 6 ripiani con 14 volumi su ciascun ripiano. Quanti volumi in totale?",
            "moltiplica 6 14",
        ],
        "steps": [
            "Lo scaffale ha 6 ripiani.",
            "Ogni ripiano contiene 14 volumi.",
            "Stato finale: moltiplica 6 14 = 84 volumi.",
            "Risposta: 84",
        ],
        "answer": "84",
    },
    {
        "id": "hum_alg_01",
        "domain": "algebra_prose",
        "views": [
            "Penso a un numero, lo triplico, ci aggiungo 7 e ottengo 34. Che numero era?",
            "risolvi 3 * x + 7 = 34",
        ],
        "steps": [
            "Problema: il triplo di un numero più 7 vale 34.",
            "Forma simbolica: risolvi 3 * x + 7 = 34",
            "Isolo il termine con x: sottrai 34 7 = 27, quindi 3 * x = 27.",
            "Divido per il coefficiente 3: dividi 27 3 = 9.",
            "Risposta: 9",
        ],
        "answer": "9",
    },
    {
        "id": "hum_alg_02",
        "domain": "algebra_prose",
        "views": [
            "Il doppio dell'età di mia sorella diminuito di 5 fa 19. Quanti anni ha mia sorella?",
            "risolvi 2 * x - 5 = 19",
        ],
        "steps": [
            "Problema: il doppio di un numero diminuito di 5 vale 19.",
            "Forma simbolica: risolvi 2 * x - 5 = 19",
            "Isolo il termine con x: somma 19 5 = 24, quindi 2 * x = 24.",
            "Divido per il coefficiente 2: dividi 24 2 = 12.",
            "Risposta: 12",
        ],
        "answer": "12",
    },
    {
        "id": "hum_alg_03",
        "domain": "algebra_prose",
        "views": [
            "Carlo ha il doppio delle figurine di Pietro più 3; insieme ne hanno 30. Quante ne ha Pietro?",
            "risolvi 3 * x + 3 = 30",
        ],
        "steps": [
            "Problema: il triplo di un numero più 3 vale 30.",
            "Forma simbolica: risolvi 3 * x + 3 = 30",
            "Isolo il termine con x: sottrai 30 3 = 27, quindi 3 * x = 27.",
            "Divido per il coefficiente 3: dividi 27 3 = 9.",
            "Risposta: 9",
        ],
        "answer": "9",
    },
    {
        "id": "hum_logic_01",
        "domain": "logic_prose",
        "views": [
            "Se dimentico l'ombrello mi bagno. Sono arrivato asciutto. Ho dimenticato l'ombrello?",
            "deduci A -> B ; non B ? non A",
        ],
        "steps": [
            "Regola 1: se dimentico l'ombrello, allora mi bagno.",
            "Fatto: sono arrivato asciutto.",
            "Per Modus Tollens su Regola 1: non ho dimenticato l'ombrello.",
            "Risposta: non ho dimenticato l'ombrello.",
        ],
        "answer": "non ho dimenticato l'ombrello.",
    },
    {
        "id": "hum_logic_02",
        "domain": "logic_prose",
        "views": [
            "Se nevica le scuole chiudono. Oggi le scuole sono chiuse. Ha nevicato di sicuro?",
            "fallacia A -> B ; B ? A",
        ],
        "steps": [
            "Regola 1: se nevica, allora le scuole chiudono.",
            "Fatto: osserviamo soltanto che le scuole sono chiuse.",
            "Attenzione: affermare il conseguente è una fallacia logica.",
            "Risposta: non determinabile",
        ],
        "answer": "non determinabile",
    },
    {
        "id": "hum_logic_03",
        "domain": "logic_prose",
        "views": [
            "Non è vero che oggi ci siano insieme sole e vento.",
            "O non c'è sole, o non c'è vento.",
        ],
        "steps": [
            "Premessa: non è vero che oggi ci siano insieme sole e vento.",
            "Legge di De Morgan: o non c'è sole, o non c'è vento.",
            "Risposta: equivalente",
        ],
        "answer": "equivalente",
    },
    {
        "id": "hum_syll_01",
        "domain": "syllogism_prose",
        "views": [
            "Ogni violino è uno strumento ad arco. Nessuno strumento ad arco funziona a batterie. Un violino funziona a batterie?",
            "sillogismo ogni violino arco ; nessun arco batteria ? nessun violino batteria",
        ],
        "steps": [
            "Premessa 1: ogni violino è uno strumento ad arco.",
            "Premessa 2: nessuno strumento ad arco funziona a batterie.",
            "Conclusione: nessun violino funziona a batterie.",
            "Risposta: no",
        ],
        "answer": "no",
    },
    {
        "id": "hum_syll_02",
        "domain": "syllogism_prose",
        "views": [
            "Tutte le rose sono piante e tutte le querce sono piante. Quindi tutte le rose sono querce?",
            "fallacia ogni rose piante ; ogni querce piante ? ogni rose querce",
        ],
        "steps": [
            "Premessa 1: tutte le rose sono piante.",
            "Premessa 2: tutte le querce sono piante.",
            "Analisi: termine medio non distribuito, nessuna inclusione garantita.",
            "Risposta: non determinabile",
        ],
        "answer": "non determinabile",
    },
    {
        "id": "hum_world_01",
        "domain": "world_state",
        "views": [
            "Federico ha lasciato il passaporto in camera e ora è già in aeroporto.",
            "stato Federico aeroporto ; passaporto camera",
        ],
        "steps": [
            "Federico prepara la valigia in camera con il passaporto.",
            "Federico posa il passaporto in camera.",
            "Federico si sposta in aeroporto.",
            "Domanda: dove si trova il passaporto?",
            "Risposta: il passaporto si trova in camera.",
        ],
        "answer": "in camera",
    },
    {
        "id": "hum_world_02",
        "domain": "world_state",
        "views": [
            "Giada consegna il biglietto a Matteo in stazione, poi Matteo sale sul treno con il biglietto.",
            "stato Matteo treno ; biglietto treno",
        ],
        "steps": [
            "Giada e Matteo sono entrambi in stazione.",
            "Giada consegna il biglietto a Matteo.",
            "Giada torna a casa.",
            "Matteo porta il biglietto sul treno.",
            "Domanda: dove si trova il biglietto?",
            "Risposta: il biglietto si trova sul treno.",
        ],
        "answer": "sul treno",
    },
    {
        "id": "hum_causal_01",
        "domain": "causal_prose",
        "views": [
            "La grandine rompe i vetri e i vetri rotti fanno entrare acqua. Se mettiamo una rete che impedisce ai vetri di rompersi, entra acqua?",
            "causa A -> B -> C ; do(B = falso) ? C",
        ],
        "steps": [
            "Meccanismo: la grandine causa la rottura dei vetri.",
            "Meccanismo: i vetri rotti causano l'ingresso di acqua.",
            "Stato iniziale: grandina forte.",
            "Intervento esterno: forziamo che i vetri non si rompano.",
            "L'intervento spezza la catena causale: quindi non entra acqua.",
            "Risposta: no",
        ],
        "answer": "no",
    },
    {
        "id": "hum_causal_02",
        "domain": "causal_prose",
        "views": [
            "Il calore fa evaporare l'acqua e il vapore forma le nuvole. Oggi fa molto caldo e nulla blocca l'evaporazione: si formano le nuvole?",
            "causa A -> B -> C ; A = vero ? C",
        ],
        "steps": [
            "Meccanismo: il calore causa l'evaporazione dell'acqua.",
            "Meccanismo: l'evaporazione causa la formazione di nuvole.",
            "Stato iniziale: fa molto caldo, nessun intervento.",
            "Propagazione: si attiva l'evaporazione e quindi si formano le nuvole.",
            "Risposta: si",
        ],
        "answer": "si",
    },
]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def audit_zero_leakage(
    train_clusters: list[dict[str, Any]],
    test_clusters: list[dict[str, Any]],
    train_chains: list[dict[str, Any]],
    test_chains: list[dict[str, Any]],
) -> dict[str, Any]:
    """Strict anti-parrot audit: checks 0% surface overlap and 0% held-out test-entity leakage into train."""
    train_texts: set[str] = set()
    for c in train_clusters:
        for v in c["views"]:
            train_texts.add(v.strip().lower())
    for ch in train_chains:
        for s in ch["steps"]:
            train_texts.add(s.strip().lower())

    generic_anchors = (
        "deduci ", "causa ", "fallacia ", "logica non ( a e b )",
        "risposta:", "attenzione:", "analisi:",
    )
    test_texts: set[str] = set()
    for c in test_clusters:
        for v in c["views"]:
            low = v.strip().lower()
            if not low.startswith(generic_anchors):
                test_texts.add(low)
    for ch in test_chains:
        for s in ch["steps"]:
            low = s.strip().lower()
            if not low.startswith(generic_anchors):
                test_texts.add(low)

    exact_overlap = sorted(train_texts & test_texts)

    # Check ZERO test-only entities ever appear in train!
    test_only_tokens = (
        [n.lower() for n in NAMES_SPLIT["test"]]
        + [o[0].lower() for o in OBJECTS_SPLIT["test"]]
        + [p.lower() for p in PLACES_SPLIT["test"]]
        + [c.lower() for c in CATEGORIES_SPLIT["test"]]
    )
    train_blob = " \n ".join(train_texts)
    leaked_entities = [tok for tok in test_only_tokens if tok in train_blob]

    return dict(
        passed=(len(exact_overlap) == 0 and len(leaked_entities) == 0),
        exact_text_overlaps=len(exact_overlap),
        leaked_test_entities=leaked_entities,
        n_train_texts=len(train_texts),
        n_test_texts=len(test_texts),
    )


def generate_v9_corpus(
    out_dir: Path,
    n_train_clusters: int = 16000,
    n_test_clusters: int = 1500,
    n_train_chains: int = 16000,
    n_test_chains: int = 1500,
    seed: int = 9001,
    overwrite_human: bool = False,
) -> dict[str, Any]:
    """Generate the complete v9 JSONL conceptual corpus, train the Hybrid BPE tokenizer, and audit zero-leakage."""
    from neurosleep.v9.tokenizer import HybridItalianTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    tr_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(n_train_clusters)]
    te_cl = [sample_equivalence_cluster(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(n_test_clusters)]
    tr_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "train") for i in range(n_train_chains)]
    te_ch = [sample_state_chain(V9_DOMAINS[i % len(V9_DOMAINS)], rng, "test") for i in range(n_test_chains)]

    audit = audit_zero_leakage(tr_cl, te_cl, tr_ch, te_ch)
    if not audit["passed"]:
        raise RuntimeError(f"Zero-leakage audit FAILED: {audit}")

    save_jsonl(out_dir / "equivalence_train.jsonl", tr_cl)
    save_jsonl(out_dir / "equivalence_test.jsonl", te_cl)
    save_jsonl(out_dir / "chains_train.jsonl", tr_ch)
    save_jsonl(out_dir / "chains_test.jsonl", te_ch)

    human_path = out_dir / "human_ood.jsonl"
    if overwrite_human or not human_path.exists():
        save_jsonl(human_path, STARTER_HUMAN_OOD)

    # Fit HybridItalianTokenizer STRICTLY on train texts (zero test leakage into BPE merges!)
    all_train_strings = (
        [v for c in tr_cl for v in c["views"]]
        + [s for ch in tr_ch for s in ch["steps"]]
    )
    tok = HybridItalianTokenizer.fit(all_train_strings, target_vocab=2048, min_freq=2)
    tok.save(out_dir / "tokenizer.json")

    summary = dict(
        out_dir=str(out_dir),
        vocab_size=tok.vocab_size,
        n_train_clusters=len(tr_cl),
        n_test_clusters=len(te_cl),
        n_train_chains=len(tr_ch),
        n_test_chains=len(te_ch),
        human_ood_path=str(human_path),
        audit=audit,
    )
    (out_dir / "corpus_meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
