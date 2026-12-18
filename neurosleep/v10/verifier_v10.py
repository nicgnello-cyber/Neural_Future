"""Rigorous Verifier Suite & 5 Automatic Quality Gates for NeuroSleep v10.

IMPORTANT ARCHITECTURAL GUARANTEE (ZERO CHEATING!):
  1. `DeterministicMathOracle` (`solve_formal_oracle` & `verify_formal_answer`) is used STRICTLY
     during **GRPO RL training, dataset auditing, and automated evaluation benchmarks** — NEVER
     inside live inference! Live math execution ALWAYS runs 100% neurally via `MathNet v10`!
  2. `check_tool_call_grounding` is a lightweight structural/grounding guardrail (it NEVER computes
     any math answer!) that detects impossible hallucinated operands (e.g. duplicating a single input
     number `8783 -> somma 8783 8783`, or inventing numbers absent from the user prompt!).
  3. `compute_calibration_metrics` computes AUROC and Expected Calibration Error (ECE) so we can
     quantitatively prove our neural verifier distinguishes correct vs wrong vs OOD gibberish!
  4. `evaluate_v10_quality_gates` enforces 5 strict promotion gates before any v10 checkpoint ships:
       Gate 1 — Zero-Leakage & Anti-Cheat (`exact_overlaps==0`, `leaked_entities==[]`, `z_shuffled <= 0.12`)
       Gate 2 — Calibration & OOD (`AUROC >= 0.85`, `ECE <= 0.15`, `conf_ood <= 0.30`, `conf_pos >= 0.78`)
       Gate 3 — Trap & Style Isolation (`noop_trap >= 0.85`, `math_verify >= 0.85`, `narrativa_leak_in_chat <= 0.02`)
       Gate 4 — Multi-Step Tool & Math (`math_v10_acc >= 0.85`, `multistep_acc >= 0.75`)
       Gate 5 — Anti-Forgetting Sleep Gate (`sleep_old_drop <= 0.01`, `sleep_new_gain >= 0.15`)
"""
from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Any

_NUM_EXTRACT_RE = re.compile(r"-?\d+")


# ---------------------------------------------------------------------------
# 1. Safe AST Evaluator for PEMDAS (`calcola`) & Truth Verification (`verifica`)
# ---------------------------------------------------------------------------

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}


def _eval_exact_fraction(expr: str) -> Fraction:
    """Safely evaluate an arithmetic PEMDAS expression into an exact `Fraction` (zero eval()!)."""
    tree = ast.parse(expr.strip(), mode="eval")

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(node.value).limit_denominator(10**9)
        if isinstance(node, ast.UnaryOp):
            v = _walk(node.operand)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError(f"Unsupported unary op: {node.op}")
        if isinstance(node, ast.BinOp):
            l = _walk(node.left)
            r = _walk(node.right)
            if isinstance(node.op, ast.Div):
                if r == 0:
                    raise ZeroDivisionError("division by zero")
                return l / r
            if isinstance(node.op, ast.Pow):
                if r.denominator != 1 or abs(r.numerator) > 20:
                    raise ValueError("Exponent out of safe integer range")
                return l ** r.numerator
            fn = _SAFE_BIN_OPS.get(type(node.op))
            if fn is None:
                raise ValueError(f"Unsupported binary op: {node.op}")
            return fn(l, r)
        raise ValueError(f"Disallowed AST node: {type(node).__name__}")

    return _walk(tree)


def _fmt_fraction(f: Fraction) -> str:
    if f.denominator == 1:
        return str(f.numerator)
    return f"{f.numerator} / {f.denominator}"


def _is_prime_exact(n: int) -> bool:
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


def _factorize_exact(n: int) -> str:
    if n < 2:
        return str(n)
    rem = n
    out: list[str] = []
    d = 2
    while d * d <= rem:
        while rem % d == 0:
            out.append(str(d))
            rem //= d
        d += 1
    if rem > 1:
        out.append(str(rem))
    return " * ".join(out)


def _solve_linear_eq(body: str) -> str:
    """Solve canonical 1st-degree equation `a * x + b = c` / `a * x = c` / `x + b = c` exactly."""
    lhs, rhs = [p.strip() for p in body.split("=", 1)]
    c = Fraction(int(rhs))
    # Normalize spaces: e.g. "3 * x - 9" or "2 * x" or "x + 5"
    m = re.fullmatch(r"(?:(-?\d+)\s*\*\s*)?x(?:\s*([+-])\s*(\d+))?", lhs.replace(" ", ""))
    if not m:
        raise ValueError(f"Unsupported linear equation LHS: {lhs}")
    a = Fraction(int(m.group(1))) if m.group(1) else Fraction(1)
    if m.group(2) and m.group(3):
        b = Fraction(int(m.group(3))) * (1 if m.group(2) == "+" else -1)
    else:
        b = Fraction(0)
    if a == 0:
        raise ValueError("Zero coefficient for x")
    return _fmt_fraction((c - b) / a)


def _solve_quadratic_eq(body: str) -> str:
    """Solve canonical 2nd-degree equation `x ^ 2 = k` or `a * x ^ 2 + b * x + c = 0` over integers/rationals."""
    compact = body.replace(" ", "").replace("**", "^")
    lhs, rhs = compact.split("=", 1)
    rhs_v = int(rhs)

    # Pure form: x^2 = k
    m_pure = re.fullmatch(r"(?:(\d+)\*)?x\^2", lhs)
    if m_pure:
        a = int(m_pure.group(1)) if m_pure.group(1) else 1
        if rhs_v * a < 0:
            return "nessuna"
        if rhs_v == 0:
            return "0"
        if rhs_v % a == 0:
            val = rhs_v // a
            r = math.isqrt(val)
            if r * r == val:
                return f"-{r} , {r}"
        raise ValueError(f"Non-integer pure quadratic root for {body}")

    # General form: [a*]x^2 [+- b*x] [+- c] = rhs
    m_gen = re.fullmatch(r"(?:(-?\d+)\*)?x\^2(?:([+-])(?:(\d+)\*)?x)?(?:([+-])(\d+))?", lhs)
    if not m_gen:
        raise ValueError(f"Unsupported quadratic equation: {body}")
    a = int(m_gen.group(1)) if m_gen.group(1) else 1
    b = 0
    if m_gen.group(2):
        mag = int(m_gen.group(3)) if m_gen.group(3) else 1
        b = mag if m_gen.group(2) == "+" else -mag
    c = 0
    if m_gen.group(4) and m_gen.group(5):
        c = int(m_gen.group(5)) if m_gen.group(4) == "+" else -int(m_gen.group(5))
    c -= rhs_v

    disc = b * b - 4 * a * c
    if disc < 0:
        return "nessuna"
    s = math.isqrt(disc)
    if s * s != disc:
        raise ValueError(f"Irrational discriminant {disc} for {body}")
    r1 = Fraction(-b - s, 2 * a)
    r2 = Fraction(-b + s, 2 * a)
    if r1 == r2:
        return _fmt_fraction(r1)
    lo, hi = sorted((r1, r2))
    return f"{_fmt_fraction(lo)} , {_fmt_fraction(hi)}"


def _derive_polynomial(body: str) -> str:
    """Compute exact symbolic derivative of polynomial `a * x ^ 2 + b * x + c` (or degree 1..3)."""
    compact = body.replace(" ", "").replace("**", "^")
    # Split into signed terms
    terms = re.findall(r"[+-]?[^+-]+", compact)
    out_terms: list[tuple[int, int]] = []  # (coeff, power)
    for t in terms:
        if "x^" in t:
            m = re.fullmatch(r"([+-]?\d+)?\*?x\^(\d+)", t)
            if not m:
                raise ValueError(f"Bad poly term: {t}")
            c_str = m.group(1)
            c = 1 if c_str in (None, "", "+") else (-1 if c_str == "-" else int(c_str))
            p = int(m.group(2))
            if p >= 1:
                out_terms.append((c * p, p - 1))
        elif "x" in t:
            m = re.fullmatch(r"([+-]?\d+)?\*?x", t)
            if not m:
                raise ValueError(f"Bad linear term: {t}")
            c_str = m.group(1)
            c = 1 if c_str in (None, "", "+") else (-1 if c_str == "-" else int(c_str))
            out_terms.append((c, 0))
        else:
            # Constant term -> derivative is 0
            int(t)

    if not out_terms:
        return "0"
    parts: list[str] = []
    for idx, (c, p) in enumerate(out_terms):
        if c == 0:
            continue
        sign = "" if idx == 0 else (" + " if c > 0 else " - ")
        if idx == 0 and c < 0:
            sign = "-"
        ac = abs(c)
        if p == 0:
            parts.append(f"{sign}{ac}")
        elif p == 1:
            parts.append(f"{sign}{ac} * x")
        else:
            parts.append(f"{sign}{ac} * x ^ {p}")
    return "".join(parts).strip() or "0"


def solve_formal_oracle(formal_cmd: str) -> str:
    """Exact deterministic oracle for ALL NeuroSleep v10 canonical formal commands (training/RL/audit ONLY!)."""
    s = re.sub(r"\s+", " ", formal_cmd.strip().lower())
    parts = s.split()
    if not parts:
        raise ValueError("Empty formal command")
    cmd = parts[0]
    body = s[len(cmd):].strip()

    if cmd == "somma":
        return str(int(parts[1]) + int(parts[2]))
    if cmd == "sottrai":
        return str(int(parts[1]) - int(parts[2]))
    if cmd == "moltiplica":
        return str(int(parts[1]) * int(parts[2]))
    if cmd == "dividi":
        a, b = int(parts[1]), int(parts[2])
        q, r = divmod(a, b)
        return str(q) if r == 0 else f"{q} , {r}"
    if cmd == "confronta":
        a, b = int(parts[1]), int(parts[2])
        return ">" if a > b else ("<" if a < b else "=")
    if cmd == "modulo":
        return str(int(parts[1]) % int(parts[2]))
    if cmd == "ass":
        return str(abs(int(parts[1])))
    if cmd == "potenza":
        return str(int(parts[1]) ** int(parts[2]))
    if cmd == "radice":
        return str(math.isqrt(int(parts[1])))
    if cmd == "mcd":
        return str(math.gcd(int(parts[1]), int(parts[2])))
    if cmd == "mcm":
        a, b = int(parts[1]), int(parts[2])
        return str(abs(a * b) // math.gcd(a, b))
    if cmd == "primo":
        return "si" if _is_prime_exact(int(parts[1])) else "no"
    if cmd == "fattorizza":
        return _factorize_exact(int(parts[1]))
    if cmd == "fattoriale":
        return str(math.factorial(int(parts[1])))
    if cmd == "combina":
        return str(math.comb(int(parts[1]), int(parts[2])))
    if cmd == "media":
        vals = [int(x) for x in parts[1:]]
        return _fmt_fraction(Fraction(sum(vals), len(vals)))
    if cmd == "mediana":
        vals = sorted(int(x) for x in parts[1:])
        m = len(vals)
        if m % 2 == 1:
            return str(vals[m // 2])
        return _fmt_fraction(Fraction(vals[m // 2 - 1] + vals[m // 2], 2))
    if cmd == "ipotenusa":
        a, b = int(parts[1]), int(parts[2])
        c2 = a * a + b * b
        c = math.isqrt(c2)
        if c * c != c2:
            raise ValueError(f"Non-integer hypotenuse for {a}, {b}")
        return str(c)
    if cmd in ("spazio", "ohm"):
        return str(int(parts[1]) * int(parts[2]))
    if cmd == "velocita":
        return _fmt_fraction(Fraction(int(parts[1]), int(parts[2])))
    if cmd == "calcola":
        return _fmt_fraction(_eval_exact_fraction(body))
    if cmd == "verifica":
        lhs, rhs = [p.strip() for p in body.split("=", 1)]
        lv = _eval_exact_fraction(lhs)
        rv = _eval_exact_fraction(rhs)
        return "vero" if lv == rv else f"falso , {_fmt_fraction(lv)}"
    if cmd == "risolvi":
        return _solve_linear_eq(body)
    if cmd == "risolvi2":
        return _solve_quadratic_eq(body)
    if cmd == "deriva":
        return _derive_polynomial(body)
    raise ValueError(f"Unknown formal v10 command: {cmd}")


@dataclass
class VerificationResult:
    ok: bool
    expected: str
    predicted_norm: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _norm_ans(s: str) -> str:
    s = s.strip().lower()
    if "risposta:" in s:
        s = s.split("risposta:", 1)[1].strip()
    s = re.sub(r"\s+", " ", s).rstrip(". ")
    s = re.sub(r"\s*,\s*", " , ", s)
    s = re.sub(r"\s*/\s*", " / ", s)
    s = re.sub(r"\s*\*\s*", " * ", s)
    return re.sub(r"\s+", " ", s).strip()


def verify_formal_answer(formal_cmd: str, predicted: str) -> VerificationResult:
    """Check whether `predicted` matches the exact oracle result for `formal_cmd`."""
    try:
        exp = solve_formal_oracle(formal_cmd)
    except Exception as e:
        return VerificationResult(False, "", _norm_ans(predicted), f"oracle_error: {e}")
    pn = _norm_ans(predicted)
    en = _norm_ans(exp)
    if pn == en:
        return VerificationResult(True, exp, pn, "exact_match")
    # Allow integer division trailing ", 0" equivalence
    if formal_cmd.strip().lower().startswith("dividi ") and pn == f"{en} , 0":
        return VerificationResult(True, exp, pn, "dividi_zero_rem_match")
    # Allow "falso, fa 10" to match "falso , 10"
    if formal_cmd.strip().lower().startswith("verifica ") and en.startswith("falso"):
        exp_val = en.split(",", 1)[1].strip()
        if pn.startswith("falso") and re.search(rf"(?<![\-0-9]){re.escape(exp_val)}(?![0-9])", pn):
            return VerificationResult(True, exp, pn, "verify_false_value_match")
    return VerificationResult(False, exp, pn, f"mismatch: expected '{en}', got '{pn}'")


# ---------------------------------------------------------------------------
# 2. Pre-Execution Tool Grounding Guardrail (NO math computation!)
# ---------------------------------------------------------------------------

_PROSE_SMALL_NUM_WORDS: dict[str, int] = {
    "doppio": 2, "metà": 2, "meta": 2, "triplo": 3, "terzo": 3, "quadruplo": 4, "quintuplo": 5,
    "zero": 0, "uno": 1, "due": 2, "tre": 3, "quattro": 4, "cinque": 5, "sei": 6, "sette": 7,
    "otto": 8, "nove": 9, "dieci": 10,
}
_BINARY_GROUND_CMDS = frozenset({"somma", "sottrai", "moltiplica", "dividi", "confronta", "modulo", "mcd", "mcm", "ipotenusa", "spazio", "ohm"})


def check_tool_call_grounding(input_texts: list[str], formal_cmd: str) -> tuple[bool, str]:
    """Structural grounding check BEFORE running `MathNet v10` (computes ZERO math!).

    Catches the exact hallucination bugs observed in v9.5:
      - Duplicating a single input number (`"avevo 8783 euro, sono cascato"` -> `somma 8783 8783`)!
      - Inventing completely unseen multi-digit numbers not present in `input_texts`!
      - Calling a binary op with fewer than 2 arguments!
    """
    cmd_clean = re.sub(r"\s+", " ", formal_cmd.strip().lower())
    parts = cmd_clean.split()
    if len(parts) < 2:
        return False, "missing_arguments"
    cmd = parts[0]

    blob = " ".join(input_texts).lower()
    in_nums = _NUM_EXTRACT_RE.findall(blob)
    in_abs = [n.lstrip("-") for n in in_nums]
    # Also recognize implicit Italian multiplier/number words ("doppio" -> 2, "triplo" -> 3)
    in_word_nums = {str(v) for w, v in _PROSE_SMALL_NUM_WORDS.items() if re.search(rf"\b{w}\b", blob)}
    allowed_set = set(in_abs) | in_word_nums | {"0", "1", "2"}

    cmd_nums = [n.lstrip("-") for n in _NUM_EXTRACT_RE.findall(cmd_clean[len(cmd):])]

    # 1. Catch single-number duplication on binary ops (e.g. "avevo 8783 euro" -> "somma 8783 8783")!
    if cmd in _BINARY_GROUND_CMDS:
        if len(parts) < 3:
            return False, f"binary_op_needs_2_args: {cmd}"
        a_abs, b_abs = parts[1].lstrip("-"), parts[2].lstrip("-")
        if a_abs == b_abs and in_abs.count(a_abs) < 2 and a_abs not in in_word_nums:
            return False, f"hallucinated_duplicate_operand: '{a_abs}' appears only once in input!"

    # 2. Catch completely invented multi-digit operands (allow 0, 1, 2 for x^2, = 0, etc.)
    for cn in cmd_nums:
        if cn not in allowed_set:
            return False, f"hallucinated_unseen_operand: '{cn}' not in input {in_abs}"

    return True, "grounded"


# ---------------------------------------------------------------------------
# 3. Calibration Metrics (AUROC & ECE) + 5 Automatic v10 Quality Gates
# ---------------------------------------------------------------------------

def compute_calibration_metrics(
    confidences: list[float],
    labels: list[int],
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute AUROC, Expected Calibration Error (ECE), mean positive & negative confidences."""
    if not confidences or len(confidences) != len(labels):
        return dict(auroc=0.0, ece=1.0, mean_conf_pos=0.0, mean_conf_neg=1.0, n=0)
    n = len(confidences)
    pos = [c for c, y in zip(confidences, labels) if y == 1]
    neg = [c for c, y in zip(confidences, labels) if y == 0]

    # Exact pairwise Mann-Whitney AUROC
    if pos and neg:
        wins = 0.0
        for cp in pos:
            for cn in neg:
                if cp > cn:
                    wins += 1.0
                elif cp == cn:
                    wins += 0.5
        auroc = wins / (len(pos) * len(neg))
    else:
        auroc = 0.5

    # Expected Calibration Error (ECE)
    ece = 0.0
    for bi in range(n_bins):
        lo = bi / n_bins
        hi = (bi + 1) / n_bins
        grp = [(c, y) for c, y in zip(confidences, labels) if (lo <= c < hi) or (bi == n_bins - 1 and c == 1.0)]
        if not grp:
            continue
        avg_c = sum(c for c, _ in grp) / len(grp)
        avg_y = sum(y for _, y in grp) / len(grp)
        ece += (len(grp) / n) * abs(avg_c - avg_y)

    return dict(
        auroc=round(auroc, 4),
        ece=round(ece, 4),
        mean_conf_pos=round(sum(pos) / max(len(pos), 1), 4),
        mean_conf_neg=round(sum(neg) / max(len(neg), 1), 4),
        n=n,
    )


def evaluate_v10_quality_gates(metrics: dict[str, Any]) -> dict[str, Any]:
    """Evaluate the 5 strict NeuroSleep v10 promotion gates (returns per-gate pass/fail + overall verdict)."""
    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: Zero-Leakage & Anti-Cheat
    g1_ok = (
        int(metrics.get("exact_text_overlaps", 1)) == 0
        and len(metrics.get("full_leaked_test_entities", ["x"])) == 0
        and float(metrics.get("z_shuffled_acc", 1.0)) <= 0.12
    )
    gates["gate1_zero_leakage_anticheat"] = dict(
        passed=g1_ok,
        rules="overlaps==0, leaked_entities==[], z_shuffled<=0.12",
        observed=dict(
            overlaps=metrics.get("exact_text_overlaps"),
            leaked=len(metrics.get("full_leaked_test_entities", [])),
            z_shuffled=metrics.get("z_shuffled_acc"),
        ),
    )

    # Gate 2: Calibration & OOD Uncertainty
    g2_ok = (
        float(metrics.get("verifier_auroc", 0.0)) >= 0.85
        and float(metrics.get("verifier_ece", 1.0)) <= 0.15
        and float(metrics.get("conf_ood_mean", 1.0)) <= 0.30
        and float(metrics.get("conf_correct_mean", 0.0)) >= 0.78
    )
    gates["gate2_calibration_ood"] = dict(
        passed=g2_ok,
        rules="auroc>=0.85, ece<=0.15, conf_ood<=0.30, conf_correct>=0.78",
        observed=dict(
            auroc=metrics.get("verifier_auroc"),
            ece=metrics.get("verifier_ece"),
            conf_ood=metrics.get("conf_ood_mean"),
            conf_correct=metrics.get("conf_correct_mean"),
        ),
    )

    # Gate 3: Common-Sense Traps & Chat Style Isolation (ZERO Tolstoy hijack!)
    g3_ok = (
        float(metrics.get("noop_trap_acc", 0.0)) >= 0.85
        and float(metrics.get("math_verify_acc", 0.0)) >= 0.85
        and float(metrics.get("narrativa_leak_in_chat", 1.0)) <= 0.02
    )
    gates["gate3_traps_and_style_isolation"] = dict(
        passed=g3_ok,
        rules="noop_trap>=0.85, math_verify>=0.85, narrativa_leak_in_chat<=0.02",
        observed=dict(
            noop_trap=metrics.get("noop_trap_acc"),
            math_verify=metrics.get("math_verify_acc"),
            narrativa_leak=metrics.get("narrativa_leak_in_chat"),
        ),
    )

    # Gate 4: Multi-Step Agentic Tool & Extended Math v10
    g4_ok = (
        float(metrics.get("math_v10_acc", 0.0)) >= 0.85
        and float(metrics.get("multistep_tool_acc", 0.0)) >= 0.75
    )
    gates["gate4_multistep_and_math_v10"] = dict(
        passed=g4_ok,
        rules="math_v10>=0.85, multistep_tool>=0.75",
        observed=dict(
            math_v10=metrics.get("math_v10_acc"),
            multistep_tool=metrics.get("multistep_tool_acc"),
        ),
    )

    # Gate 5: Anti-Forgetting Sleep Consolidation (optional until sleep phase runs)
    if "sleep_old_drop" in metrics and "sleep_new_gain" in metrics:
        g5_ok = float(metrics["sleep_old_drop"]) <= 0.01 and float(metrics["sleep_new_gain"]) >= 0.15
        gates["gate5_sleep_antiforgetting"] = dict(
            passed=g5_ok,
            rules="old_drop<=0.01, new_gain>=0.15",
            observed=dict(old_drop=metrics["sleep_old_drop"], new_gain=metrics["sleep_new_gain"]),
        )

    all_passed = all(g["passed"] for g in gates.values())
    return dict(all_passed=all_passed, n_passed=sum(g["passed"] for g in gates.values()), n_total=len(gates), gates=gates)
