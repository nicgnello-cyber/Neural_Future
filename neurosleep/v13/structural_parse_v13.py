"""NeuroSleep v13 — Domain-Specific Deterministic `<PARSE>` Structural Analyzers (Zero-Hallucination CPU Extractors).

Extends Italian grammatical/logical/period `<PARSE>` to EVERY pillar of the corpus:
  1. **Python (`analyze_python_deep_v13`):** stdlib `ast` v2 extracting functions, I/O flow (`Input -> return/yield`),
     raised/caught exceptions, loop nesting depth / structural complexity (`O(1)`, `O(n)`, `O(n^2)`, recursion),
     constructs & variables!
  2. **Mathematics (`analyze_math_doc_v13`):** detects mathematical problem class (Italian & English `FineMath`/`InfiWebMath`),
     extracted key formulas/equations, required Condizioni di Esistenza (C.E.) when `/`, `sqrt`, `log`/`ln` appear,
     and logical proof structure (`Ipotesi -> Svolgimento -> Conclusione`)!
  3. **History, Geography, Physics, Chemistry, Biology & Philosophy (`analyze_knowledge_doc_v13`):**
     high-confidence extraction of chronological timelines (`1789 -> 1861`), entities (`spaCy` NER or fallback),
     cardinal/border relations, scientific formulas/units (`J`, `mol`, `pH`, `DNA`, `ATP`, `CO2`), and causal/process links!
"""
from __future__ import annotations

import ast
import re
from typing import Any

from neurosleep.v12.python_code_v12 import analyze_python_ast_v12, strip_license_header_v12


# ---------------------------------------------------------------------------
# 1. Deep Python AST v2 Analyzer (I/O Flow + Exceptions + Loop Depth / Complexity)
# ---------------------------------------------------------------------------

def _max_loop_depth(node: ast.AST, cur: int = 0) -> int:
    best = cur
    for child in ast.iter_child_nodes(node):
        inc = 1 if isinstance(child, (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) else 0
        d = _max_loop_depth(child, cur + inc)
        if d > best:
            best = d
    return best


def analyze_python_deep_v13(code: str) -> dict[str, str]:
    """Deterministic Python AST v2 analysis: signatures, I/O flow, exceptions & structural loop complexity."""
    clean = strip_license_header_v12(code)
    base = analyze_python_ast_v12(clean)
    try:
        tree = ast.parse(clean)
    except Exception:
        return base

    depth = _max_loop_depth(tree, 0)
    is_rec = "ricorsione" in base["costrutti"]
    if depth == 0:
        comp = "ricorsiva" if is_rec else "O(1) sequenziale/condizionale"
    elif depth == 1:
        comp = "O(n) iterazione lineare" + (" + ricorsione" if is_rec else "")
    elif depth == 2:
        comp = "O(n^2) cicli annidati" + (" + ricorsione" if is_rec else "")
    else:
        comp = f"O(n^{depth}) cicli annidati (profondità {depth})"

    inputs: list[str] = []
    outputs: list[str] = []
    exceptions: list[str] = []
    seen_exc: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and len(inputs) < 4:
            args = [a.arg for a in node.args.args if a.arg != "self"][:5]
            if args:
                inputs.append(f"{node.name}({', '.join(args)})")
        elif isinstance(node, ast.Return) and node.value is not None:
            if "return" not in outputs:
                outputs.append("return")
        elif isinstance(node, ast.Yield):
            if "yield" not in outputs:
                outputs.append("yield")
        elif isinstance(node, ast.Raise) and node.exc is not None:
            exc_name = None
            if isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name):
                exc_name = node.exc.func.id
            elif isinstance(node.exc, ast.Name):
                exc_name = node.exc.id
            if exc_name and exc_name not in seen_exc and len(exceptions) < 5:
                seen_exc.add(exc_name)
                exceptions.append(exc_name)
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            if isinstance(node.type, ast.Name) and node.type.id not in seen_exc and len(exceptions) < 5:
                seen_exc.add(node.type.id)
                exceptions.append(node.type.id)

    in_s = ", ".join(inputs) if inputs else "script/stato globale"
    out_s = "/".join(outputs) if outputs else "effetto laterale/print"
    exc_s = ", ".join(exceptions) if exceptions else "nessuna"
    flusso = f"Input: {in_s} -> Output: {out_s}; Eccezioni: {exc_s}"
    riepilogo = (
        f"Analisi codice Python: Funzioni: {base['funzioni']} | Flusso: {flusso} | "
        f"Complessità strutturale: {comp} | Costrutti: {base['costrutti']} | Variabili: {base['variabili']}"
    )
    return {**base, "complessita": comp, "flusso": flusso, "riepilogo": riepilogo}


# ---------------------------------------------------------------------------
# 2. Mathematical Structural Analyzer (FineMath / InfiWebMath / Italian Math)
# ---------------------------------------------------------------------------

_MATH_TOPICS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("equazione", re.compile(r"\b(?:equazion\w*|equation\w*|solve|risolvi|radici|roots?)\b", re.I)),
    ("disequazione", re.compile(r"(?:\bdisequazion\w*|\binequalit\w*|<=|>=|\\le\b|\\ge\b)", re.I)),
    ("derivata", re.compile(r"(?:\bderivat\w*|\bdifferenti\w*|d/dx|f'\(x\)|\\frac\{d\})", re.I)),
    ("integrale", re.compile(r"(?:\bintegral\w*|\\int\b|∫)", re.I)),
    ("limite", re.compile(r"(?:\blimit\w*|\\lim\b|->\s*0|->\s*\\?oo)", re.I)),
    ("matrice/algebra lineare", re.compile(r"\b(?:matric\w*|determinant\w*|autovalor\w*|eigenvalue\w*|vettor\w*|vector\w*)\b", re.I)),
    ("probabilità/combinatoria", re.compile(r"\b(?:probabilit\w*|binomial\w*|permutazion\w*|combinazion\w*|bayes|variance|varianza|media|median\w*)\b", re.I)),
    ("geometria", re.compile(r"\b(?:triangol\w*|triangle\w*|cerchi\w*|circle\w*|parabol\w*|ipotenus\w*|pitagora|pythagor\w*|distanz\w*|volume|area|perimetr\w*)\b", re.I)),
    ("dimostrazione", re.compile(r"\b(?:dimostr\w*|teorem\w*|theorem\w*|proof|prove|lemma|qed|controesempi\w*|counterexample|induzion\w*|induction|assurdo|contradiction)\b", re.I)),
    ("logaritmo/esponenziale", re.compile(r"(?:\blogaritm\w*|\besponenzial\w*|\bexponential|\bln\s*\(|\blog\s*\(|e\^)", re.I)),
    ("radicale", re.compile(r"(?:sqrt\s*\(|\\sqrt|√|\bradice\s+(?:quadrata|cubica)\b)", re.I)),
)

_FORMULA_RE = re.compile(
    r"(?:[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_,\s+-]+\))?\s*(?:=|<=|>=|<|>)\s*[^\n.;,]{2,36})"
)
_CE_DENOM_RE = re.compile(r"(?:/\s*\([^)]*[a-zA-Z][^)]*\)|\\frac\{[^}]+\}\{[^}]*[a-zA-Z][^}]*\})")
_CE_SQRT_RE = re.compile(r"(?:sqrt\s*\(|\\sqrt\{|√|radice\s+quadrata)", re.I)
_CE_LOG_RE = re.compile(r"(?:\bln\s*\(|\blog(?:_?\d+)?\s*\(|\\ln\b|\\log\b)", re.I)
_HYP_RE = re.compile(r"\b(?:supponiamo|dato|sia|ipotesi|se|given|suppose|let|assume)\b", re.I)
_CONC_RE = re.compile(r"\b(?:quindi|dunque|pertanto|soluzione|conclusione|qed|therefore|hence|thus|solution)\b", re.I)


def analyze_math_doc_v13(text: str) -> dict[str, str] | None:
    """Extract high-confidence mathematical structure (topic, key formulas, required C.E. & logical flow)."""
    t = text.strip()
    if len(t) < 60:
        return None
    topics = [name for name, pat in _MATH_TOPICS if pat.search(t)][:4]
    if not topics:
        return None

    formulas: list[str] = []
    for m in _FORMULA_RE.finditer(t[:2400]):
        f = re.sub(r"\s+", " ", m.group(0).strip())
        if 4 <= len(f) <= 44 and any(ch in f for ch in "+-*/^0123456789()") and f not in formulas:
            formulas.append(f)
            if len(formulas) >= 3:
                break

    ce_list: list[str] = []
    if _CE_DENOM_RE.search(t):
        ce_list.append("denominatore != 0")
    if _CE_SQRT_RE.search(t):
        ce_list.append("radicando >= 0")
    if _CE_LOG_RE.search(t):
        ce_list.append("argomento log > 0")

    has_hyp = bool(_HYP_RE.search(t))
    has_conc = bool(_CONC_RE.search(t))
    if has_hyp and has_conc:
        struttura = "Ipotesi/Dato -> Svolgimento -> Conclusione"
    elif has_conc:
        struttura = "Impostazione -> Svolgimento -> Risultato"
    else:
        struttura = "Esposizione/Definizione matematica"

    parts = [f"Tipo: {', '.join(topics)}"]
    if formulas:
        parts.append(f"Formule chiave: {' ; '.join(formulas)}")
    parts.append(f"C.E. richieste: {', '.join(ce_list) if ce_list else 'nessuna restrizione esplicita (polinomiale/reale)'}")
    parts.append(f"Struttura: {struttura}")
    riepilogo = "Analisi strutturale matematica: " + " | ".join(parts)
    return {
        "tipo": ", ".join(topics),
        "formule": " ; ".join(formulas),
        "ce": ", ".join(ce_list) if ce_list else "nessuna",
        "struttura": struttura,
        "riepilogo": riepilogo,
    }


# ---------------------------------------------------------------------------
# 3. Knowledge / Science / History / Geography / Philosophy Relational Analyzer
# ---------------------------------------------------------------------------

_YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-2][0-9]|[4-9][0-9]{2})\b")
_CENTURY_RE = re.compile(r"\b(?:[XVI]{1,5}\s+secolo|Ottocento|Novecento|Settecento|Seicento|Cinquecento|Quattrocento|Medioevo|Rinascimento|Illuminismo|Risorgimento)\b", re.I)
_CAP_ENTITY_RE = re.compile(r"(?<![.!?\n]\s)\b([A-ZÀÈÉÌÒÙ][a-zàèéìòù']{2,}(?:\s+(?:d'|de\s+|di\s+)?[A-ZÀÈÉÌÒÙ][a-zàèéìòù']{2,}){0,2})\b")
_GEO_REL_RE = re.compile(
    r"\b(?:a\s+(?:nord|sud|est|ovest|nord-est|nord-ovest|sud-est|sud-ovest)\s+(?:di|del|dello|della|dell'|dei|degli|delle)\s+[A-ZÀÈÉÌÒÙ][a-zàèéìòù']+|"
    r"confina\s+con\s+[A-ZÀÈÉÌÒÙ][a-zàèéìòù'\s,]{2,40}|capitale\s+(?:è\s+)?[A-ZÀÈÉÌÒÙ][a-zàèéìòù']+)\b"
)
_SCI_TOKENS_RE = re.compile(
    r"\b(?:H2O|CO2|O2|H2|NaCl|NaOH|CH4|HCl|ATP|DNA|RNA|mRNA|pH|m/s\^?2?|km/h|mol|g/mol|kg|joule|newton|volt|ampere|ohm|kelvin|watt|hertz)\b"
)
_CAUSAL_RE = re.compile(r"\b(?:perché|poiché|quindi|provoca|causa|determina|conseguenza|permette|trasforma|implica|produce)\b", re.I)
_PHIL_CONCEPTS_RE = re.compile(
    r"\b(?:etica|logica|sillogismo|razionalismo|empirismo|epistemologia|metafisica|ontologia|dialettica|stoicismo|fenomenologia|imperativo categorico|falsificabilità)\b",
    re.I,
)
_STOP_ENTITIES = frozenset({"Nel", "Nella", "Nelle", "Negli", "Con", "Per", "Tra", "Fra", "Dal", "Dalla", "Dopo", "Prima", "Come", "Quando", "Dove", "Questa", "Questo", "Anche", "Inoltre", "Infatti", "Quindi"})


def _extract_entities(text: str, spacy_nlp=None) -> list[str]:
    ents: list[str] = []
    seen: set[str] = set()
    if spacy_nlp is not None:
        try:
            doc = spacy_nlp(text[:1200])
            for e in doc.ents:
                val = e.text.strip()
                if e.label_ in ("PER", "LOC", "ORG", "MISC") and len(val) >= 3 and val not in seen:
                    seen.add(val)
                    ents.append(val)
                    if len(ents) >= 6:
                        return ents
        except Exception:
            pass
    for m in _CAP_ENTITY_RE.finditer(text[:1600]):
        val = m.group(1).strip()
        if val not in _STOP_ENTITIES and val not in seen and len(val) >= 3:
            seen.add(val)
            ents.append(val)
            if len(ents) >= 6:
                break
    return ents


def analyze_knowledge_doc_v13(text: str, domain: str, spacy_nlp=None) -> dict[str, str] | None:
    """High-confidence structural card (`Timeline`, `Entità`, `Relazioni spaziali`, `Grandezze/Formule`, `Nessi causali`)."""
    t = text.strip()
    if len(t) < 80:
        return None

    parts: list[str] = [f"Dominio: {domain}"]
    hits = 0
    ents = _extract_entities(t, spacy_nlp=spacy_nlp)

    if domain == "Storia":
        years = sorted({int(y) for y in _YEAR_RE.findall(t) if 400 <= int(y) <= 2026})[:6]
        eras = list(dict.fromkeys(m.group(0) for m in _CENTURY_RE.finditer(t)))[:3]
        if years:
            parts.append("Timeline: " + " -> ".join(str(y) for y in years))
            hits += 1
        elif eras:
            parts.append("Epoca: " + ", ".join(eras))
            hits += 1
        if ents:
            parts.append("Entità/Luoghi: " + ", ".join(ents[:5]))
            hits += 1
    elif domain == "Geografia":
        rels = list(dict.fromkeys(re.sub(r"\s+", " ", m.group(0).strip(" ,.")) for m in _GEO_REL_RE.finditer(t)))[:4]
        if rels:
            parts.append("Relazioni spaziali: " + " ; ".join(rels))
            hits += 2
        if ents:
            parts.append("Luoghi: " + ", ".join(ents[:5]))
            hits += 1
    elif domain in ("Fisica", "Chimica", "Biologia"):
        sci = list(dict.fromkeys(m.group(0) for m in _SCI_TOKENS_RE.finditer(t)))[:6]
        if sci:
            parts.append("Grandezze/Formule/Unità: " + ", ".join(sci))
            hits += 2
        if ents:
            parts.append("Concetti/Autori: " + ", ".join(ents[:4]))
            hits += 1
    elif domain == "Filosofia":
        ph = list(dict.fromkeys(m.group(0).lower() for m in _PHIL_CONCEPTS_RE.finditer(t)))[:5]
        if ph:
            parts.append("Concetti filosofici: " + ", ".join(ph))
            hits += 2
        if ents:
            parts.append("Autori/Scuole: " + ", ".join(ents[:4]))
            hits += 1
    else:
        return None

    causal = list(dict.fromkeys(m.group(0).lower() for m in _CAUSAL_RE.finditer(t)))[:3]
    if causal:
        parts.append("Nessi causali/processi: " + ", ".join(causal))
        hits += 1

    if hits < 2:
        return None
    riepilogo = "Scheda strutturale: " + " | ".join(parts)
    return {"dominio": domain, "riepilogo": riepilogo}
