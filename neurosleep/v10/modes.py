"""Canonical Modes & Formal Command Registry for NeuroSleep v10.

Every training record in `data_v10/` carries an explicit semantic mode (`V10_MODES`):
  - `CHAT`:         modern conversational Italian (1st/2nd person, greetings, short clear replies)
  - `RAGIONAMENTO`: logic, syllogisms, causality, NLI, world-state tracking, common-sense no-op traps
  - `MATE`:         formal/prose arithmetic, 1st & 2nd degree algebra, PEMDAS, verify, calculus, combinatorics, physics
  - `CONOSCENZA`:   encyclopedic Italian Wikipedia QA & modern scientific explanations
  - `NARRATIVA`:    literary prose from books (strictly isolated so books enrich Italian without hijacking chat!)
  - `INCERTO`:      nonsense/gibberish (`kokkode`) & incomplete math/questions -> calibrated low confidence + clarification

During inference the user NEVER types mode tags — `ConceptEncoder` / `ConceptCore` predicts the mode
distribution directly from continuous concepts (and suppresses `NARRATIVA` by default in chat!).
"""
from __future__ import annotations

V10_MODES: tuple[str, ...] = (
    "CHAT",
    "RAGIONAMENTO",
    "MATE",
    "CONOSCENZA",
    "NARRATIVA",
    "INCERTO",
)

MODE_TO_ID: dict[str, int] = {m: i for i, m in enumerate(V10_MODES)}
ID_TO_MODE: dict[int, str] = {i: m for i, m in enumerate(V10_MODES)}

# Full canonical formal command prefixes supported by MathNet v10 (v7 62 tasks + v10 extensions!)
V10_FORMAL_PREFIXES: tuple[str, ...] = (
    # Core arithmetic & number theory (v7 + v10)
    "somma ",
    "sottrai ",
    "moltiplica ",
    "dividi ",
    "confronta ",
    "modulo ",
    "ass ",
    "potenza ",
    "radice ",
    "mcd ",
    "mcm ",
    "primo ",
    "fattorizza ",
    # Expressions, algebra 1st & 2nd degree, verification, calculus (NEW in v10!)
    "calcola ",
    "verifica ",
    "risolvi ",
    "risolvi2 ",
    "deriva ",
    "valuta ",
    "sistema ",
    "disequazione ",
    # Combinatorics, statistics, geometry, elementary physics (NEW in v10!)
    "fattoriale ",
    "combina ",
    "media ",
    "mediana ",
    "ipotenusa ",
    "area ",
    "spazio ",
    "velocita ",
    "ohm ",
    # Symbolic logic, algebra, sets, fractions & sequences (full v7 + v10 unification — 52 families!)
    "logica ",
    "tautologia ",
    "soddisfa ",
    "decimale ",
    "frazione ",
    "espandi ",
    "semplifica ",
    "ordina ",
    "sequenza ",
    "appartiene ",
    "cardinalita ",
    "unione ",
    "intersezione ",
    "differenza ",
    "sottoinsieme ",
    "minimo ",
    "massimo ",
    "deduci ",
    "quantifica ",
    "filtra ",
    "sillogismo ",
)

DOMAIN_TO_MODE: dict[str, str] = {
    # CHAT
    "chat_it": "CHAT",
    "chat_identity": "CHAT",
    "camoscio_it": "CHAT",
    "alpaca_it": "CHAT",
    # RAGIONAMENTO
    "world_state": "RAGIONAMENTO",
    "causal_prose": "RAGIONAMENTO",
    "syllogism_prose": "RAGIONAMENTO",
    "logic_prose": "RAGIONAMENTO",
    "noop_trap": "RAGIONAMENTO",
    "paraphrase_it": "RAGIONAMENTO",
    "nli_it": "RAGIONAMENTO",
    # MATE
    "arith_prose": "MATE",
    "algebra_prose": "MATE",
    "math_v10": "MATE",
    "math_verify": "MATE",
    "math_multistep": "MATE",
    "gsm8k_it": "MATE",
    # CONOSCENZA
    "reading_qa_it": "CONOSCENZA",
    "redix_wiki_qa_it": "CONOSCENZA",
    "science_explain_it": "CONOSCENZA",
    "wiki_it": "CONOSCENZA",
    "local_conoscenza_it": "CONOSCENZA",
    # NARRATIVA
    "custom_text_it": "NARRATIVA",
    # INCERTO
    "uncertain_ood": "INCERTO",
    "incomplete_query": "INCERTO",
}


def infer_mode_from_domain(domain: str) -> str:
    return DOMAIN_TO_MODE.get(domain, "RAGIONAMENTO")
