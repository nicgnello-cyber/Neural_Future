"""NeuroSleep v12 — Multidisciplinary Corpus, Botta-e-Risposta Multi-Turn SFT & Tool-Protected DPO Builder.

Directly implements ALL Roadmap v12 data breakthroughs:
  1. **5 Curated Knowledge & Language Pillars** (balanced for ~480M — ZERO Wikipedia stub soup!):
       - Grammatica, Ortografia, Stile & 3 Analisi (grammaticale, logica, del periodo) + Paired Text <-> `<PARSE>`!
       - Macro-Storia Essenziale (causal `<REL>` chains: Impero Romano, Rinascimento, 1789, Unità d'Italia 1861, Costituzione 1948, ecc.)
       - Geografia Essenziale (Stati, Capitali, Regioni italiane, Continenti — Francia/Parigi, Italia/Roma, Malta/La Valletta)
       - Chimica di Base (Tavola periodica, legami, reazioni, acidi/basi/pH, gas perfetti — linked to MathNet `chimica`!)
       - Filosofia (Presocratici, Platone, Aristotele, Cartesio, Hume, Kant, Hegel, Nietzsche, Popper — dialectical `<REL>`!)
  2. **Natural Italian "Botta e Risposta" Dialogues** (single-turn + 2..6 multi-turn!):
       - Spontaneous human conversation (banter, greetings, informal questions — NO Wikipedia voice!)
       - Multi-turn Topic Switches (ignore old turns when topic changes!)
       - Multi-turn Epistemic Revision / Self-Correction (`"ma sei sicuro?"`, `"no, hai sbagliato"`)
       - General Negative Conversational Constraints (`"smettila di dire X"`, `"non usare la parola Y"`, `"non risolvere 3+3"`)
  3. **Inverted Stratified SFT Ratio (`65-70%` Real/Conversational/Encyclopedic vs `30-35%` Formal/Tool)**!
  4. **Tool-Protected DPO Preference Pairs (`>= 40%` `<TOOL>...</TOOL><OBS>...</OBS>` pairs)** preventing digit corruption
     (`774->777`), wrong verbs (`deriva2` on `x^2>4`), and unwanted tool calls (`dimmi un numero da 1 a 10`).
"""
from __future__ import annotations

import json
from pathlib import Path
import random
from typing import Any

from neurosleep.v12.algebra_engine_v12 import sample_v12_math_item
from neurosleep.v12.linguistic_parser_v12 import ItalianLinguisticAnalyzerV12
from neurosleep.v12.python_code_v12 import (
    build_curated_python_pretrain_docs_v12,
    sample_python_dpo_pair_v12,
    sample_python_sft_v12,
)
from neurosleep.v12.reasoning_bridges_v12 import (
    build_cross_domain_bridges_v12,
    sample_everyday_logic_sft_v12,
    sample_in_context_rag_sft_v12,
    sample_word_problem_tool_sft_v12,
)


# ---------------------------------------------------------------------------
# 1. Curated High-Signal Knowledge Clusters (`<REL>` causal / dialectical links!)
# ---------------------------------------------------------------------------

MACRO_HISTORY_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "L'Impero Romano d'Occidente cadde nel 476 d.C. con la deposizione di Romolo Augusto da parte di Odoacre, segnando convenzionalmente la fine dell'età antica e l'inizio del Medioevo.",
        "Dopo la caduta del 476 d.C., l'Europa occidentale si frammentò nei regni romano-barbarici, mentre l'Impero Romano d'Oriente (Impero Bizantino) sopravvisse con capitale Costantinopoli fino al 1453.",
        "In che anno cadde l'Impero Romano d'Occidente? Nel 476 d.C., evento che segna il passaggio dall'età antica al Medioevo.",
    ),
    (
        "La Rivoluzione Francese scoppiò nel 1789 con la presa della Bastiglia il 14 luglio, abbattendo l'assolutismo monarchico e proclamando la Dichiarazione dei diritti dell'uomo e del cittadino.",
        "Le idee di libertà, uguaglianza e sovranità popolare della Rivoluzione Francese si diffusero in tutta Europa durante l'età napoleonica, preparando il terreno ai moti risorgimentali dell'Ottocento.",
        "Quando scoppiò la Rivoluzione Francese? Nel 1789, con la presa della Bastiglia il 14 luglio.",
    ),
    (
        "Il Risorgimento fu il movimento politico e culturale ottocentesco che portò all'unificazione della penisola italiana, guidato da figure come Giuseppe Mazzini, Camillo Benso di Cavour, Giuseppe Garibaldi e Vittorio Emanuele II.",
        "L'Unità d'Italia avvenne ufficialmente il 17 marzo 1861 con la proclamazione del Regno d'Italia a Torino; Roma divenne capitale nel 1871 dopo la breccia di Porta Pia del 1870.",
        "In che anno è avvenuta l'Unità d'Italia? Nel 1861 (il 17 marzo 1861 fu proclamato il Regno d'Italia).",
    ),
    (
        "La Seconda Guerra Mondiale (1939-1945) si concluse con la sconfitta delle potenze dell'Asse e portò in Italia alla caduta del fascismo e alla nascita della Repubblica Italiana tramite il referendum del 2 giugno 1946.",
        "La Costituzione della Repubblica Italiana fu approvata dall'Assemblea Costituente nel dicembre 1947 ed entrò in vigore il 1° gennaio 1948, stabilendo i diritti fondamentali e la separazione dei poteri.",
        "Quando entrò in vigore la Costituzione Italiana? Il 1° gennaio 1948, dopo il referendum istituzionale del 2 giugno 1946 che sancì la Repubblica.",
    ),
    (
        "Il Rinascimento fiorì in Italia tra Quattrocento e Cinquecento, riscoprendo la cultura classica e mettendo l'essere umano e la ragione al centro con artisti e scienziati come Leonardo da Vinci, Michelangelo e Galileo Galilei.",
        "Il metodo sperimentale di Galileo Galilei nel Seicento fondò la scienza moderna, basando la fisica sull'osservazione controllata e sul linguaggio matematico.",
        "Che cosa caratterizza il Rinascimento italiano? La rinascita culturale, artistica e scientifica tra Quattrocento e Cinquecento che pose l'uomo, l'osservazione e la ragione al centro.",
    ),
)

ESSENTIAL_GEOGRAPHY_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "L'Italia è una repubblica parlamentare situata nell'Europa meridionale, su una penisola affacciata sul Mar Mediterraneo. La sua capitale è Roma, nel Lazio; confina a nord con Francia, Svizzera, Austria e Slovenia.",
        "L'Italia è divisa in 20 regioni; le catene montuose principali sono le Alpi a nord e gli Appennini lungo la penisola, mentre il fiume più lungo è il Po che scorre nella Pianura Padana fino al Mare Adriatico.",
        "Dove si trova l'Italia e qual è la sua capitale? L'Italia si trova nell'Europa meridionale, nel Mar Mediterraneo, e la sua capitale è Roma.",
    ),
    (
        "La Francia è uno Stato dell'Europa occidentale, bagnato dall'Oceano Atlantico, dal Canale della Manica e dal Mar Mediterraneo. La sua capitale è Parigi, attraversata dal fiume Senna.",
        "La Francia confina a est con l'Italia, la Svizzera e la Germania, a nord-est con il Belgio e il Lussemburgo, e a sud-ovest con la Spagna lungo i Pirenei.",
        "Dove si trova la Francia e qual è la sua capitale? La Francia si trova nell'Europa occidentale e la sua capitale è Parigi.",
    ),
    (
        "Malta è una repubblica insulare situata nel cuore del Mar Mediterraneo, a sud della Sicilia. La sua capitale è La Valletta ed è membro dell'Unione Europea.",
        "L'Ordine di Malta (Sovrano Militare Ordine di Malta) è un antico ordine cavalleresco ospedaliero nato a Gerusalemme nell'XI secolo, noto per la sua storica sede sull'isola di Malta dal 1530 al 1798.",
        "Dove si trova Malta? Malta è uno Stato insulare nel Mar Mediterraneo, a sud della Sicilia, con capitale La Valletta.",
    ),
    (
        "La Germania si trova nell'Europa centrale con capitale Berlino; la Spagna si trova nella Penisola Iberica (Europa sud-occidentale) con capitale Madrid; il Regno Unito è uno Stato insulare dell'Europa nord-occidentale con capitale Londra.",
        "I continenti della Terra sono Europa, Asia, Africa, America, Oceania e Antartide; gli oceani principali sono Pacifico, Atlantico, Indiano, Artico e Antartico.",
        "Quali sono le capitali di Francia, Germania e Spagna? Parigi per la Francia, Berlino per la Germania e Madrid per la Spagna.",
    ),
)

# Coordinate-grounded 2D Geographic Mental Map: `(name, lat, lon, kind, capital_or_note)`
# Enables mathematically exact, contradiction-free geo-spatial relations (`Italia a sud dell'Austria e a nord della Libia`)!
GEO_MAP_COORDS_IT: tuple[tuple[str, float, float, str, str], ...] = (
    ("l'Italia", 42.5, 12.5, "stato", "capitale Roma"),
    ("l'Austria", 47.5, 14.5, "stato", "capitale Vienna"),
    ("la Svizzera", 46.8, 8.2, "stato", "capitale Berna"),
    ("la Francia", 46.6, 2.2, "stato", "capitale Parigi"),
    ("la Germania", 51.2, 10.4, "stato", "capitale Berlino"),
    ("la Spagna", 40.4, -3.7, "stato", "capitale Madrid"),
    ("il Portogallo", 39.4, -8.2, "stato", "capitale Lisbona"),
    ("il Regno Unito", 54.5, -2.5, "stato", "capitale Londra"),
    ("la Polonia", 52.0, 19.1, "stato", "capitale Varsavia"),
    ("la Grecia", 39.1, 21.8, "stato", "capitale Atene"),
    ("la Croazia", 45.1, 15.5, "stato", "capitale Zagabria"),
    ("Malta", 35.9, 14.4, "stato", "capitale La Valletta"),
    ("la Libia", 27.0, 17.0, "stato", "capitale Tripoli"),
    ("la Tunisia", 34.0, 9.5, "stato", "capitale Tunisi"),
    ("l'Egitto", 26.8, 30.8, "stato", "capitale Il Cairo"),
    ("il Marocco", 31.8, -7.1, "stato", "capitale Rabat"),
    ("la Svezia", 60.1, 18.6, "stato", "capitale Stoccolma"),
    ("la Lombardia", 45.6, 9.8, "regione", "capoluogo Milano"),
    ("il Piemonte", 45.1, 7.9, "regione", "capoluogo Torino"),
    ("il Veneto", 45.5, 11.9, "regione", "capoluogo Venezia"),
    ("la Toscana", 43.4, 11.2, "regione", "capoluogo Firenze"),
    ("il Lazio", 41.9, 12.7, "regione", "capoluogo Roma"),
    ("la Campania", 40.8, 14.8, "regione", "capoluogo Napoli"),
    ("la Puglia", 41.0, 16.6, "regione", "capoluogo Bari"),
    ("la Sicilia", 37.6, 14.0, "regione", "capoluogo Palermo"),
    ("la Sardegna", 40.1, 9.0, "regione", "capoluogo Cagliari"),
)


def _cardinal_rel_geo(lat_a: float, lon_a: float, lat_b: float, lon_b: float) -> str:
    """Compute exact 8-way Italian cardinal direction of place A relative to place B (`A sta a <dir> di B`)."""
    dlat = lat_a - lat_b
    dlon = lon_a - lon_b
    # Scale lon by cos(mean_lat) for realistic 2D Euclidean aspect ratio
    import math as _m
    dlon_s = dlon * _m.cos(_m.radians(0.5 * (lat_a + lat_b)))
    ns = "nord" if dlat > 1.8 else ("sud" if dlat < -1.8 else "")
    ew = "est" if dlon_s > 1.8 else ("ovest" if dlon_s < -1.8 else "")
    if ns and ew:
        # If one axis strongly dominates (>2.4x), prefer pure cardinal (`Italia a sud dell'Austria`, `Italia a nord della Libia`)!
        if abs(dlat) > 2.4 * abs(dlon_s):
            return ns
        if abs(dlon_s) > 2.4 * abs(dlat):
            return ew
        return f"{ns}-{ew}"
    if ns:
        return ns
    if ew:
        return ew
    return "nord" if abs(dlat) >= abs(dlon_s) and dlat >= 0 else ("sud" if abs(dlat) >= abs(dlon_s) else ("est" if dlon_s >= 0 else "ovest"))


def _di_prep(place: str) -> str:
    """Natural Italian articulated preposition `di + luogo` (`l'Austria -> dell'Austria`, `la Libia -> della Libia`)."""
    if place.startswith("l'"):
        return "dell'" + place[2:]
    if place.startswith("la "):
        return "della " + place[3:]
    if place.startswith("il "):
        return "del " + place[3:]
    return "di " + place


def _a_prep(place: str) -> str:
    """Natural Italian articulated preposition `a + luogo` (`l'Austria -> all'Austria`, `la Libia -> alla Libia`, `il Lazio -> al Lazio`)."""
    if place.startswith("l'"):
        return "all'" + place[2:]
    if place.startswith("la "):
        return "alla " + place[3:]
    if place.startswith("il "):
        return "al " + place[3:]
    return "a " + place


def build_geospatial_pretrain_docs_v12() -> list[str]:
    """Generate exact `<REL>`-linked Geo-Spatial mental map docs grounded in real coordinates!"""
    curated_triples = [
        ("l'Italia", "l'Austria", "la Libia"),
        ("l'Italia", "la Francia", "la Grecia"),
        ("l'Italia", "la Svizzera", "Malta"),
        ("la Francia", "il Regno Unito", "la Spagna"),
        ("la Germania", "la Svezia", "l'Italia"),
        ("la Spagna", "la Francia", "il Marocco"),
        ("il Lazio", "la Lombardia", "la Sicilia"),
        ("la Toscana", "il Veneto", "la Campania"),
        ("la Sardegna", "il Piemonte", "la Tunisia"),
    ]
    by_name = {row[0]: row for row in GEO_MAP_COORDS_IT}
    docs: list[str] = []
    for a, b, c in curated_triples:
        _, la, loa, _, note_a = by_name[a]
        _, lb, lob, _, note_b = by_name[b]
        _, lc, loc, _, note_c = by_name[c]
        r_ab = _cardinal_rel_geo(la, loa, lb, lob)
        r_ac = _cardinal_rel_geo(la, loa, lc, loc)
        r_bc = _cardinal_rel_geo(lb, lob, lc, loc)
        r_cb = _cardinal_rel_geo(lc, loc, lb, lob)
        s1 = f"Sulla mappa geografica, {a} ({note_a}) si trova a {r_ab} {_di_prep(b)} ({note_b}) e a {r_ac} {_di_prep(c)} ({note_c})."
        s2 = f"Di conseguenza, in senso geografico-spaziale, {b} si trova a {r_bc} {_di_prep(c)}, mentre {c} si trova a {r_cb} {_di_prep(b)}."
        docs.append(f"[Geografia] {s1} <REL> {s2}")
    return docs


def sample_geospatial_sft_v12(rng: random.Random) -> dict[str, Any]:
    """Procedurally sample exact 2D Geo-Spatial QA (direct relative position, twin-anchor, & multi-hop deduction!)."""
    kind_filter = rng.choice(["stato", "stato", "regione"])
    pool = [row for row in GEO_MAP_COORDS_IT if row[3] == kind_filter]
    a, b, c = rng.sample(pool, 3)
    na, la, loa, _, _ = a
    nb, lb, lob, _, _ = b
    nc, lc, loc, _, _ = c
    r_ab = _cardinal_rel_geo(la, loa, lb, lob)
    r_ac = _cardinal_rel_geo(la, loa, lc, loc)
    r_ba = _cardinal_rel_geo(lb, lob, la, loa)

    mode = rng.choice(["single", "twin_anchor", "inverse"])
    na_cap = na[0].upper() + na[1:]
    if mode == "twin_anchor":
        prompt = f"Dove si trova {na} rispetto {_a_prep(nb)} e {_a_prep(nc)}?"
        resp = f"Geograficamente {na} si trova a {r_ab} {_di_prep(nb)} e a {r_ac} {_di_prep(nc)}."
    elif mode == "inverse":
        prompt = f"Se {na} si trova a {r_ab} {_di_prep(nb)}, in quale direzione si trova {nb} rispetto {_a_prep(na)}?"
        resp = f"Per simmetria spaziale, {nb} si trova a {r_ba} {_di_prep(na)}."
    else:
        prompt = f"In quale direzione geografica si trova {na} rispetto {_a_prep(nb)}?"
        resp = f"{na_cap} si trova a {r_ab} {_di_prep(nb)}."
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "geospatial_qa"}

BASIC_CHEMISTRY_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "Un atomo è composto da un nucleo centrale con protoni (carica positiva) e neutroni (carica neutra), circondato da elettroni (carica negativa). Il numero atomico Z indica il numero di protoni e identifica l'elemento nella tavola periodica.",
        "Nella tavola periodica gli elementi sono ordinati per numero atomico Z crescente: l'idrogeno (H) ha Z=1, il carbonio (C) ha Z=6, l'azoto (N) ha Z=7 e l'ossigeno (O) ha Z=8.",
        "Che cosa rappresenta il numero atomico Z in chimica? Il numero di protoni presenti nel nucleo di un atomo, che identifica in modo univoco ogni elemento chimico.",
    ),
    (
        "I legami chimici uniscono gli atomi per formare molecole e solidi: nel legame ionico un atomo cede elettroni a un altro (come nel cloruro di sodio NaCl), mentre nel legame covalente gli atomi condividono coppie di elettroni (come nell'acqua H2O).",
        "L'acqua (H2O) forma legami a idrogeno tra molecole vicine grazie alla polarità tra ossigeno e idrogeno: questo spiega il suo alto punto di ebollizione (100 °C) e perché il ghiaccio galleggia sull'acqua liquida.",
        "Qual è la differenza tra legame ionico e legame covalente? Nel legame ionico avviene un trasferimento di elettroni formando ioni opposti, mentre nel legame covalente gli atomi condividono elettroni.",
    ),
    (
        "La mole (mol) è l'unità di misura della quantità di sostanza (costante di Avogadro ≈ 6,022 × 10^23 particelle). Il numero di moli si calcola dividendo la massa in grammi per la massa molare: n = m / M.",
        "La scala del pH misura l'acidità di una soluzione acquosa da 0 a 14: pH < 7 indica una soluzione acida (eccesso di ioni H+), pH = 7 è neutra (acqua pura) e pH > 7 è basica o alcalina.",
        "Come si interpreta la scala del pH? Un pH minore di 7 indica una soluzione acida, uguale a 7 una soluzione neutra, e maggiore di 7 una soluzione basica.",
    ),
)

PHILOSOPHY_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "Socrate (469-399 a.C.) fondò il metodo dialettico e maieutico: attraverso domande mirate e il riconoscimento del 'so di non sapere', aiutava l'interlocutore a esaminare criticamente le proprie convinzioni.",
        "Platone, allievo di Socrate, distinse il mondo sensibile (mutevole) dal mondo delle Idee (eterno e perfetto), mentre il suo allievo Aristotele riportò le forme dentro le cose concrete, fondando la logica formale del sillogismo.",
        "Qual è la differenza principale tra Platone e Aristotele? Per Platone le Idee esistono in un mondo separato da quello sensibile, mentre per Aristotele la forma è immanente nella materia delle cose reali.",
    ),
    (
        "René Descartes (Cartesio) inaugurò il razionalismo moderno con il dubbio metodico, giungendo alla certezza del 'Cogito, ergo sum' (penso, dunque sono) come fondamento della conoscenza razionale.",
        "In contrasto con il razionalismo, gli empiristi britannici come John Locke e David Hume sostennero che tutta la conoscenza deriva dall'esperienza sensibile e criticarono l'idea di causalità necessaria come abitudine psicologica.",
        "Qual è il contrasto tra razionalismo ed empirismo? Il razionalismo (Cartesio) pone la ragione e le idee innate alla base della conoscenza, mentre l'empirismo (Locke, Hume) la fonda sull'esperienza sensibile.",
    ),
    (
        "Immanuel Kant operò nella 'Critica della ragion pura' la sintesi tra razionalismo ed empirismo: la conoscenza nasce dall'esperienza sensibile, ma viene organizzata dalle forme a priori della mente (spazio, tempo e categorie).",
        "Nell'etica, Kant formulò l'imperativo categorico: agisci trattando l'umanità, in te e negli altri, sempre anche come fine e mai semplicemente come mezzo.",
        "Come supera Kant il conflitto tra razionalismo ed empirismo? Sostenendo che i dati vengono dall'esperienza, ma la mente li ordina attraverso strutture a priori (spazio, tempo e categorie).",
    ),
)

BIOLOGY_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "La cellula è l'unità fondamentale della vita: le cellule procariote (come i batteri) non hanno un nucleo delimitato da membrana, mentre le cellule eucariote (animali, piante, funghi) possiedono un nucleo definito e organelli specializzati come mitocondri e reticolo endoplasmatico.",
        "I mitocondri sono le centrali energetiche della cellula eucariote perché producono ATP attraverso la respirazione cellulare; nelle cellule vegetali i cloroplasti svolgono la fotosintesi clorofilliana trasformando luce solare, acqua e CO2 in glucosio e ossigeno.",
        "Qual è la differenza tra cellula procariote ed eucariote? La cellula procariote è priva di nucleo membranoso e organelli complessi, mentre quella eucariote racchiude il DNA in un nucleo e contiene organelli specializzati come i mitocondri.",
    ),
    (
        "Il DNA (acido desossiribonucleico) è una doppia elica di nucleotidi con basi azotate adenina-timina (A-T) e citosina-guanina (C-G) che custodisce l'informazione genetica. Durante la trascrizione il DNA viene copiato in RNA messaggero (mRNA).",
        "Nella traduzione i ribosomi leggono l'mRNA a triplette (codoni) e assemblano gli amminoacidi in proteine; questo flusso di informazione (DNA -> RNA -> Proteina) è noto come dogma centrale della biologia molecolare.",
        "Che ruolo hanno DNA e RNA nella sintesi proteica? Il DNA conserva il codice genetico nel nucleo, l'mRNA trasporta la copia del gene fino ai ribosomi e questi traducono il messaggio in catene di amminoacidi (proteine).",
    ),
    (
        "La mitosi divide una cellula eucariote in due cellule figlie geneticamente identiche alla cellula madre, mantenendo lo stesso numero di cromosomi (diploide 2n), ed è responsabile della crescita e riparazione dei tessuti.",
        "A differenza della mitosi, la meiosi produce quattro gameti (cellule riproduttive) aploidi (n) con metà dei cromosomi e promuove la variabilità genetica tramite il crossing-over.",
        "Qual è la differenza tra mitosi e meiosi? La mitosi genera due cellule identiche con corredo cromosomico completo (2n), mentre la meiosi genera quattro gameti con metà cromosomi (n) e ricombinazione genetica.",
    ),
    (
        "Charles Darwin formulò la teoria dell'evoluzione per selezione naturale: all'interno di una popolazione esistono variazioni ereditarie casuali e gli individui con caratteri più adatti all'ambiente hanno maggiori probabilità di sopravvivere e riprodursi.",
        "La genetica mendeliana integra l'evoluzione spiegando l'ereditarietà dei caratteri tramite geni e alleli (dominanti e recessivi), distinguendo tra genotipo (patrimonio genetico) e fenotipo (caratteristiche osservabili).",
        "Come funziona la selezione naturale di Darwin? Gli individui con tratti ereditari più favorevoli in un dato ambiente sopravvivono e si riproducono di più, rendendo quei tratti più frequenti nelle generazioni successive.",
    ),
)

DISCURSIVE_MATH_CLUSTERS_IT: tuple[tuple[str, str, str], ...] = (
    (
        "In matematica, una funzione f: A -> B è una relazione che associa a ogni elemento x dell'insieme di partenza (dominio A) uno e un solo elemento y = f(x) dell'insieme di arrivo (codominio B).",
        "La derivata f'(x) di una funzione misura il tasso di variazione istantaneo e corrisponde geometricamente al coefficiente angolare della retta tangente al grafico nel punto x; l'integrale definito misura invece l'area con segno compresa tra la curva e l'asse x.",
        "Che cos'è una funzione in matematica e che cos'è la sua derivata? Una funzione associa a ogni input del dominio un unico output; la derivata misura quanto rapidamente cambia l'output rispetto all'input (la pendenza della tangente).",
    ),
    (
        "Per risolvere un'equazione si applicano i principi di equivalenza: si può sommare o sottrarre la stessa quantità a entrambi i membri e moltiplicare o dividere entrambi i membri per lo stesso numero diverso da zero senza cambiare le soluzioni.",
        "Nelle disequazioni valgono regole analoghe, ma con una differenza cruciale: quando si moltiplica o si divide entrambi i membri per un numero negativo, il verso della disuguaglianza si inverte (> diventa < e viceversa).",
        "Qual è la regola speciale da ricordare nelle disequazioni quando si divide per un numero negativo? Dividendo o moltiplicando entrambi i membri per un numero negativo bisogna sempre invertire il verso della disequazione.",
    ),
    (
        "Il teorema di Pitagora afferma che in ogni triangolo rettangolo il quadrato costruito sull'ipotenusa è uguale alla somma dei quadrati costruiti sui due cateti: c^2 = a^2 + b^2.",
        "Un numero primo è un numero naturale maggiore di 1 divisibile solo per 1 e per sé stesso (come 2, 3, 5, 7, 11); per il teorema fondamentale dell'aritmetica ogni intero maggiore di 1 si scompone in modo unico in prodotto di fattori primi.",
        "Che cosa afferma il teorema di Pitagora? In un triangolo rettangolo, il quadrato dell'ipotenusa è uguale alla somma dei quadrati dei due cateti (c^2 = a^2 + b^2).",
    ),
)

GRAMMAR_STYLE_QA_IT: tuple[tuple[str, str], ...] = (
    ("Quali sono le tre analisi principali della grammatica italiana?", "Sono tre: l'analisi grammaticale (studia ogni singola parola e la sua categoria morfologica), l'analisi logica (individua soggetto, predicato e complementi nella frase) e l'analisi del periodo (distingue proposizione principale, coordinate e subordinate)."),
    ("Si scrive 'qual è' con o senza apostrofo?", "Si scrive 'qual è' senza apostrofo, perché si tratta di un troncamento (apocope) e non di un'elisione."),
    ("Si scrive 'un'amica' o 'un amica'?", "Si scrive 'un'amica' con l'apostrofo perché 'amica' è femminile; invece con i nomi maschili come 'un amico' l'apostrofo non si mette mai."),
    ("Hai scritto 'quore', come si scrive correttamente?", "La grafia corretta è 'cuore', con la 'c': in italiano le parole 'cuore', 'cuoco', 'scuola' e 'cuoio' si scrivono con 'cu'."),
    ("Correggi la frase: 'Il mio metodo di analisi è la seguente.'", "La forma corretta è: 'Il mio metodo di analisi è il seguente.', perché 'metodo' è un nome maschile singolare e l'aggettivo deve concordare al maschile."),
    ("Cos'è il soggetto nell'analisi logica?", "Il soggetto è l'elemento della frase di cui il predicato dice qualcosa (chi compie l'azione nella forma attiva o chi la subisce nella forma passiva)."),
    ("Cos'è una proposizione subordinata causale nell'analisi del periodo?", "È una proposizione dipendente che esprime la causa o il motivo di quanto detto nella reggente, spesso introdotta da 'perché', 'poiché' o 'siccome'."),
)

# Spontaneous Italian "Botta e Risposta" dialogues (natural rhythm, zero Wikipedia voice!)
BOTTA_E_RISPOSTA_SINGLE_IT: tuple[tuple[str, str], ...] = (
    ("ciao", "Ciao! Dimmi pure, di cosa vuoi parlare o su cosa lavoriamo oggi?"),
    ("come stai?", "Tutto bene, grazie! Tu come stai?"),
    ("come va?", "Alla grande! Dimmi pure cosa hai in mente."),
    ("chi sei?", "Sono NeuroSleep v12, un assistente italiano basato su ragionamento concettuale e un motore matematico neurale dedicato."),
    ("cosa sai fare?", "Posso chiacchierare, spiegare grammatica, filosofia, chimica, fisica, geografia e macro-storia, risolvere equazioni, disequazioni, radici e dimostrazioni, e dirti onestamente quando non so qualcosa."),
    ("hai un cuore?", "Non in senso biologico: sono un programma neurale, quindi niente battito cardiaco, ma cerco di ragionare e rispondere con cura!"),
    ("hai un quore?", "Si scrive 'cuore' con la c! Comunque no, sono un modello neurale e non ho un cuore fisico."),
    ("io sono tuo padre", "Nooooo! Scherzi a parte, bella citazione di Star Wars. Come posso aiutarti oggi?"),
    ("sono una seppia", "Una seppia che scrive sulla tastiera sarebbe davvero notevole! Dimmi pure cosa vuoi chiedermi."),
    ("ho fame", "Allora fai bene a fare una pausa e mangiare qualcosa! Quando torni sono qui."),
    ("dimmi un numero qualsiasi da 1 a 10", "Scelgo il 7."),
    ("dimmi un numero a caso tra 1 e 10", "Ti dico 4."),
    ("cos'è il titanic?", "Il Titanic era un celebre transatlantico britannico considerato inaffondabile, affondato nell'Oceano Atlantico nell'aprile del 1912 dopo aver urtato un iceberg durante il suo viaggio inaugurale."),
    ("mi parli della bibbia?", "La Bibbia è la raccolta di testi sacri dell'ebraismo e del cristianesimo, divisa per i cristiani in Antico e Nuovo Testamento; ha avuto un'enorme influenza storica, culturale e letteraria."),
    ("cos'è la matematica?", "La matematica è la scienza che studia numeri, quantità, strutture, spazio e relazioni attraverso il ragionamento logico e le dimostrazioni formali."),
    ("vaffanculo", "Capisco che qualcosa ti abbia fatto arrabbiare: dimmi cosa non ha funzionato così lo sistemiamo."),
    ("nooooooooooooooo, ma cosa dici?", "Hai ragione a fermarmi se ho detto una sciocchezza! Dimmi qual è il punto che vuoi chiarire e ripartiamo con ordine."),
)

# True Multi-Turn Botta e Risposta (2..5 turns: topic switches, self-correction, negative constraints, DeltaNet state!)
BOTTA_E_RISPOSTA_MULTITURN_IT: tuple[list[tuple[str, str]], ...] = (
    # 1. Topic switch (greeting -> math -> geography -> casual)
    [
        ("ciao", "Ciao! Come posso aiutarti?"),
        ("dove si trova la Francia?", "La Francia si trova nell'Europa occidentale e la sua capitale è Parigi."),
        ("e l'Italia?", "L'Italia si trova nell'Europa meridionale, nel Mar Mediterraneo, e la sua capitale è Roma."),
    ],
    # 2. Epistemic pushback / self-correction (NEVER stubbornly repeat a mistake!)
    [
        ("mi parli di un compositore minore del 1612 chiamato Alberico Zanchi?", "<ABSTAIN> Non ho informazioni affidabili su Alberico Zanchi e preferisco non inventare."),
        ("ma sei sicuro che non lo conosci?", "Sì, preferisco essere trasparente: non ho dati verificati su questa figura."),
    ],
    [
        ("secondo me la Bibbia l'ha scritta Giuseppe Verdi", "No, attenzione: Giuseppe Verdi era un compositore italiano dell'Ottocento, mentre la Bibbia è una raccolta antica di testi sacri dell'ebraismo e del cristianesimo."),
        ("ah ok, scusa mi ero confuso", "Nessun problema, capita! Se vuoi approfondire uno dei due argomenti dimmi pure."),
    ],
    # 3. General negative conversational constraint ("smettila di dire X", "cambia argomento")
    [
        ("parliamo di Malta", "Volentieri! Malta è uno Stato insulare nel Mar Mediterraneo, a sud della Sicilia, con capitale La Valletta."),
        ("basta, non parlare più di Malta e smettila di nominare quella parola", "Ricevuto, cambio subito argomento senza più nominarla. Di cosa preferisci parlare adesso?"),
        ("dimmi qual è la capitale della Francia", "La capitale della Francia è Parigi."),
    ],
    # 4. DeltaNet entity overwrite across turns!
    [
        ("Ricorda: Marco è in cucina e Matteo è in salotto.", "Capito: Marco è in cucina e Matteo è in salotto."),
        ("Ora Marco va in giardino.", "Aggiornato: Marco ora è in giardino, mentre Matteo resta in salotto."),
        ("Dove si trovano Marco e Matteo?", "Marco è in giardino e Matteo è in salotto."),
    ],
    # 5. Negated math instruction inside multi-turn!
    [
        ("ciao", "Ciao! Dimmi pure."),
        ("non risolvere 3+3", "Nessun problema, lascio da parte 3+3 senza calcolarlo."),
        ("bravo, invece dimmi in che anno c'è stata l'Unità d'Italia", "L'Unità d'Italia è avvenuta nel 1861."),
    ],
)


def build_curated_pretrain_docs_v12(
    include_paired_parse_ratio: float = 0.15,
    seed: int = 12,
) -> list[str]:
    """Build `<REL>`-linked multidisciplinary pretraining documents with 10-15% Paired Text <-> `<PARSE>`!"""
    rng = random.Random(seed)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=False)
    docs: list[str] = []

    domain_groups = [
        ("Storia", MACRO_HISTORY_CLUSTERS_IT),
        ("Geografia", ESSENTIAL_GEOGRAPHY_CLUSTERS_IT),
        ("Chimica", BASIC_CHEMISTRY_CLUSTERS_IT),
        ("Biologia", BIOLOGY_CLUSTERS_IT),
        ("Matematica", DISCURSIVE_MATH_CLUSTERS_IT),
        ("Filosofia", PHILOSOPHY_CLUSTERS_IT),
    ]
    for dom, clusters in domain_groups:
        for d1, d2, qa in clusters:
            linked = f"[{dom}] {d1} <REL> {d2} <REL> {qa}"
            docs.append(linked)
            if rng.random() < max(0.35, include_paired_parse_ratio):
                docs.append(analyzer.build_paired_parse_document(d1, domain_tag=dom))
    # Include exact 2D Geo-Spatial mental map docs (Italy/Europe/Mediterranean!)
    for gdoc in build_geospatial_pretrain_docs_v12():
        docs.append(gdoc)
        if rng.random() < max(0.35, include_paired_parse_ratio):
            body = gdoc.replace("[Geografia] ", "", 1)
            docs.append(analyzer.build_paired_parse_document(body, domain_tag="Geografia"))
    # Include curated Italian-explained Python [Codice] docs + AST <PARSE> pairs!
    docs.extend(build_curated_python_pretrain_docs_v12(include_parse_ratio=max(0.45, include_paired_parse_ratio), seed=seed))
    # Include Cross-Domain Interdisciplinary Bridges (`<REL>` uniting all 9 pillars!)
    docs.extend(build_cross_domain_bridges_v12())
    rng.shuffle(docs)
    return docs


def sample_natural_math_tool_sft_v12(rng: random.Random) -> dict[str, Any]:
    """Natural-Italian prompt -> Unified `<TOOL>...</TOOL><OBS>...</OBS>` -> Clear Italian explanation!"""
    ex = sample_v12_math_item(rng)
    cmd = ex["prompt"]
    ans = ex["answer"]
    cot = ex["cot"]
    fam = ex["family"]

    # Generate varied natural Italian phrasing (including compact unspaced math like `774+978`, `x^2-1=0`, `x^2>4`!)
    if fam.startswith("eq_"):
        expr = cmd.replace("risolvi ", "")
        compact = expr.replace(" ", "") if rng.random() < 0.5 else expr
        prompt = rng.choice([f"Risolvi {compact}", f"risolvi questa {compact}", f"{compact}", f"Trova x in {compact}"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> La soluzione è {ans}."
    elif fam.startswith("ineq_"):
        expr = cmd.replace("disequazione ", "")
        compact = expr.replace(" ", "") if rng.random() < 0.5 else expr
        prompt = rng.choice([f"Risolvi la disequazione {compact}", f"risolvi {compact}", compact])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> L'intervallo soluzione è {ans}."
    elif fam.startswith("rad_"):
        expr = cmd.replace("radice ", "")
        prompt = rng.choice([f"Semplifica la radice {expr}", f"Quanto vale {expr}?"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Il valore semplificato è {ans}."
    elif fam.startswith("arith_"):
        expr = cmd.replace("calcola ", "")
        compact = expr.replace(" ", "") if rng.random() < 0.6 else expr
        prompt = rng.choice([f"quanto fa {compact}", f"Quanto fa {compact}?", compact, f"Calcola {compact}"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Il risultato è {ans}."
    elif fam == "calc_deriva_transc":
        expr = cmd.replace("deriva ", "")
        p_expr = expr.replace("ln ( x )", rng.choice(["log(x)", "ln(x)"]))
        prompt = rng.choice([f"derivata di {p_expr}", f"Calcola la derivata di {p_expr}"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> La derivata è {ans}."
    elif fam.startswith("proof_"):
        prompt = f"Dimostra o verifica la validità: {cmd.replace('dimostra ', '')}"
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Esito verifica formale: {ans} ({cot})."
    elif fam.startswith("chem_"):
        prompt = f"Risolvi questo esercizio di chimica: {cmd.replace('chimica ', '')}"
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Il risultato chimico è {ans}."
    elif fam.startswith("phys_"):
        prompt = f"Calcola in fisica: {cmd.replace('fisica ', '')}"
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Il risultato fisico è {ans}."
    elif fam == "count_symbols":
        syms = cmd.replace("conta simboli ", "").replace(" ", "")
        prompt = rng.choice([f"conta i simboli: {syms}", f"conta {syms}", f"Quanti simboli ci sono in {syms}?"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Ci sono esattamente {ans} simboli."
    elif fam.startswith("spatial_"):
        body = cmd.replace("spaziale ", "")
        prompt = rng.choice([f"Valuta spazialmente: {body}", f"Ragionamento spaziale: {body}"])
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Valutazione spaziale: {ans}."
    else:
        prompt = f"Calcola: {cmd}"
        resp = f"<TOOL> {cmd} </TOOL> <OBS> {ans} </OBS> Il risultato è {ans}."
    return {"prompt": prompt, "response": resp, "answerable": True, "source": "formal_tool"}


def build_stratified_sft_v12(
    total_rows: int = 2000,
    seed: int = 12,
    external_human_rows: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Build v12 SFT enforcing the INVERTED ratio:
      - `65-70%` Natural Italian Chat (Botta e Risposta + Multi-Turn + 5 Knowledge Pillars + 3 Analyses + Epistemic)
      - `30-35%` Unified Formal Tools (Algebra, Roots, Inequalities, Proofs, Physics, Chemistry, Counting)!
    """
    rng = random.Random(seed)
    analyzer = ItalianLinguisticAnalyzerV12(prefer_spacy=False)
    n_formal = int(total_rows * 0.32)
    n_natural = total_rows - n_formal

    natural_pool: list[dict[str, Any]] = []
    # 1. Single-turn Botta e Risposta + Knowledge + Grammar QA
    for q, a in BOTTA_E_RISPOSTA_SINGLE_IT:
        natural_pool.append({"prompt": q, "response": a, "answerable": True, "source": "botta_risposta"})
    for q, a in GRAMMAR_STYLE_QA_IT:
        natural_pool.append({"prompt": q, "response": a, "answerable": True, "source": "grammar_style"})
    for clusters in (
        MACRO_HISTORY_CLUSTERS_IT,
        ESSENTIAL_GEOGRAPHY_CLUSTERS_IT,
        BASIC_CHEMISTRY_CLUSTERS_IT,
        BIOLOGY_CLUSTERS_IT,
        DISCURSIVE_MATH_CLUSTERS_IT,
        PHILOSOPHY_CLUSTERS_IT,
    ):
        for d1, d2, qa in clusters:
            if "?" in qa:
                q_part, a_part = qa.split("?", 1)
                natural_pool.append({"prompt": q_part.strip() + "?", "response": a_part.strip(), "answerable": True, "source": "knowledge"})
            # Explicit linguistic analysis Q&A on real sentences!
            an = analyzer.analyze_sentence(d1.split(".")[0] + ".")
            natural_pool.append({
                "prompt": f"Fai l'analisi logica e del periodo della frase: \"{d1.split('.')[0]}.\"",
                "response": f"Analisi logica: {an['logica']}. Analisi del periodo: {an['periodo']}.",
                "answerable": True,
                "source": "grammar_parse_qa",
            })

    # 2. True Multi-Turn Botta e Risposta (explicit `<TURN>` boundaries!)
    mt_rows: list[dict[str, Any]] = []
    for conv in BOTTA_E_RISPOSTA_MULTITURN_IT:
        for turn_i in range(len(conv)):
            hist_str = " ".join(f"<USER> {u} <ASSISTANT> {a} <TURN>" for u, a in conv[:turn_i])
            cur_u, cur_a = conv[turn_i]
            prompt = f"{hist_str} {cur_u}".strip() if hist_str else cur_u
            mt_rows.append({
                "prompt": prompt,
                "response": cur_a,
                "answerable": "<ABSTAIN>" not in cur_a,
                "source": "multiturn_botta_risposta",
            })

    # 3. Real Italian Epistemic Honesty (BOTH unknown words AND real Italian questions outside knowledge!)
    epistemic_rows = [
        {"prompt": "jujutsu kaisen", "response": "<ABSTAIN> Non ho informazioni affidabili su 'jujutsu kaisen' e preferisco non inventare.", "answerable": False, "source": "epistemic"},
        {"prompt": "Chi vinse la battaglia minore di Castelvecchio del 1347?", "response": "<ABSTAIN> Non dispongo di fonti storiche affidabili su questo evento specifico e preferisco non inventare.", "answerable": False, "source": "epistemic"},
        {"prompt": "modulo di 43", "response": "<ABSTAIN> Per il modulo (resto della divisione) servono due numeri, ad esempio '43 mod 5'. Se intendevi il valore assoluto |43|, vale 43.", "answerable": False, "source": "epistemic"},
        {"prompt": "3*pugno+2*cavolacci=tripoli", "response": "<ABSTAIN> Non è un'equazione numerica risolvibile: contiene tre parole non definite e una sola uguaglianza.", "answerable": False, "source": "epistemic"},
    ]

    # 4. General Negative Instructions (not just `non risolvere 2+2`!)
    neg_rows = [
        {"prompt": "non risolvere 2+2", "response": "Ricevuto: non eseguo il calcolo di 2+2.", "answerable": True, "source": "negation"},
        {"prompt": "non risolvere 3+3", "response": "Nessun problema, lascio da parte 3+3 senza calcolarlo.", "answerable": True, "source": "negation"},
        {"prompt": "rispondi senza usare la parola malfa", "response": "Va bene, rispetto il vincolo e rispondo senza mai usare quella parola.", "answerable": True, "source": "negation"},
        {"prompt": "smettila di parlare di opere liriche e cambia argomento", "response": "Perfetto, chiudo subito quell'argomento. Di cosa vuoi parlare adesso?", "answerable": True, "source": "negation"},
    ]

    ext = list(external_human_rows or [])
    rows: list[dict[str, Any]] = []
    # Stratified natural+code+reasoning allocation (~68% total):
    #   multi-turn, epistemic/negation, Python (~12%), everyday logic (<THINK>, ~7%), in-context RAG (~8%), & core Italian/Geo-Spatial!
    n_mt = int(total_rows * 0.16)
    n_ep_neg = int(total_rows * 0.07)
    n_py = int(total_rows * 0.12)
    n_logic = int(total_rows * 0.07)
    n_rag = int(total_rows * 0.08)
    n_core_nat = max(0, n_natural - n_mt - n_ep_neg - n_py - n_logic - n_rag)

    for _ in range(n_mt):
        rows.append(dict(rng.choice(mt_rows)))
    for _ in range(n_ep_neg):
        rows.append(dict(rng.choice(epistemic_rows + neg_rows)))
    for _ in range(n_py):
        rows.append(sample_python_sft_v12(rng))
    for _ in range(n_logic):
        rows.append(sample_everyday_logic_sft_v12(rng))
    for _ in range(n_rag):
        rows.append(sample_in_context_rag_sft_v12(rng))
    for _ in range(n_core_nat):
        r_pick = rng.random()
        if r_pick < 0.18:
            rows.append(sample_geospatial_sft_v12(rng))
        elif ext and r_pick < 0.62:
            rows.append(dict(rng.choice(ext)))
        else:
            rows.append(dict(rng.choice(natural_pool)))
    # Formal tool allocation (`32%` total): ~70% direct math/proof/phys/chem/spatial + ~30% Italian Word Problems -> `<TOOL>`!
    n_wp = int(n_formal * 0.30)
    for _ in range(n_wp):
        rows.append(sample_word_problem_tool_sft_v12(rng))
    for _ in range(n_formal - n_wp):
        rows.append(sample_natural_math_tool_sft_v12(rng))

    rng.shuffle(rows)
    return rows


def build_dpo_pairs_v12(count: int = 1000, seed: int = 120) -> list[dict[str, str]]:
    """Build Tool-Protected DPO pairs (`>= 45%` `<TOOL>` fidelity + anti-parrot + epistemic + constraints)."""
    rng = random.Random(seed)
    pairs: list[dict[str, str]] = []

    static_pairs = [
        # Anti-Wiki-Attractor & Epistemic Honesty
        ("mi parli della bibbia?", "La Bibbia è la raccolta di testi sacri dell'ebraismo e del cristianesimo, divisa in Antico e Nuovo Testamento.", "La bibbia è un'opera teatrale in tre atti di Giuseppe Verdi, su libretto di Giuseppe Verdi."),
        ("cos'è il titanic?", "Il Titanic era un transatlantico britannico affondato nel 1912 nell'Oceano Atlantico dopo aver colpito un iceberg.", "Il ticeli (in italiano anche ticeli) è un tipo di ticeli che si riferisce a un'area di cielo."),
        ("dove si trova la francia?", "La Francia si trova nell'Europa occidentale e la sua capitale è Parigi.", "La luglio è un'area geografica dell'Europa occidentale. La sua capitale è Jena, in Russia."),
        ("dove si trova l'italia?", "L'Italia si trova nell'Europa meridionale, nel Mar Mediterraneo, e la sua capitale è Roma.", "L'unità è un'unità di misura della potenza, la cui unità di misura è la stessa di una unità."),
        ("in che anno è avvenuta l'unità d'italia?", "L'Unità d'Italia è avvenuta il 17 marzo 1861.", "15 anni"),
        # Anti-unwanted-tool & Negative Constraints
        ("dimmi un numero qualsiasi da 1 a 10", "Scelgo il 7.", "<TOOL> sottrai 10 11 </TOOL> <OBS> -1 </OBS> Il risultato è 11."),
        ("non risolvere 3+3", "Nessun problema, lascio da parte 3+3 senza calcolarlo.", "<TOOL> calcola 3 + 3 </TOOL> <OBS> 6 </OBS> Il risultato è 6."),
        ("smettila di dire malfa", "Ricevuto, non la nomino più. Di cosa preferisci parlare?", "Il controllo di Malfa è un'attività di gestione di Malfa."),
    ]

    for i in range(count):
        if i % 2 == 0:
            # 50% Tool-Protected DPO pairs (exact digits & right verb vs corrupted digit or wrong verb!)
            kind = rng.choice(["digit_exact", "quad_ineq_verb", "quad_b0", "transc_deriv"])
            if kind == "digit_exact":
                a, b = rng.randint(100, 999), rng.randint(100, 999)
                bad_a = a + rng.choice([1, 3, 10])
                pairs.append({
                    "prompt": f"{a}+{b}",
                    "chosen": f"<TOOL> calcola {a} + {b} </TOOL> <OBS> {a + b} </OBS> Il risultato è {a + b}.",
                    "rejected": f"<TOOL> calcola {bad_a} + {b} </TOOL> <OBS> {bad_a + b} </OBS> Ora hai {a + 4} chiavi.",
                })
            elif kind == "quad_ineq_verb":
                r = rng.randint(2, 9)
                pairs.append({
                    "prompt": f"risolvi la x^2>{r * r}",
                    "chosen": f"<TOOL> disequazione x ^ 2 > {r * r} </TOOL> <OBS> x < -{r} o x > {r} </OBS> L'intervallo soluzione è x < -{r} o x > {r}.",
                    "rejected": f"<TOOL> deriva2 x ^ 2 > {r * r} </TOOL> <OBS> 2 </OBS> La derivata è 2.",
                })
            elif kind == "quad_b0":
                r = rng.randint(1, 9)
                pairs.append({
                    "prompt": f"x^2-{r * r}=0",
                    "chosen": f"<TOOL> risolvi x ^ 2 - {r * r} = 0 </TOOL> <OBS> -{r} , {r} </OBS> Le soluzioni sono -{r} e {r}.",
                    "rejected": f"<TOOL> risolvi x ^ 2 = {r * r}0 </TOOL> <OBS> {r} </OBS> Le soluzioni sono x = {r} e x = {r}.",
                })
            else:
                pairs.append({
                    "prompt": "derivata di log(x)",
                    "chosen": "<TOOL> deriva ln ( x ) </TOOL> <OBS> 1 / x </OBS> La derivata di ln(x) è 1 / x.",
                    "rejected": "L' logx () è un tipo di log che si occupa dello studio dell' log in questione.",
                })
        else:
            if rng.random() < 0.25:
                pairs.append(sample_python_dpo_pair_v12(rng))
            else:
                p, c, rj = rng.choice(static_pairs)
                pairs.append({"prompt": p, "chosen": c, "rejected": rj})
    return pairs


def save_jsonl_v12(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
