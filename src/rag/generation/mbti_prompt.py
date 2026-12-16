"""
mbti_prompt.py
--------------
Prompt per il task MBTI. Questo modulo NON chiama nessun LLM: costruisce i prompt e
valida la risposta. La chiamata vera la fa llm_generator.py.

Strategia: l'LLM NON sceglie tra 16 tipi (collassa su pochi tipi). Stima invece, per ciascuna
delle 4 dicotomie, la probabilità del primo polo (I, N, T, P). Il codice poi:
    - sceglie il polo di ogni dicotomia (p > 0.5; pareggio -> polo più frequente nel corpus);
    - ricompone il tipo a 4 lettere;
    - costruisce la distribuzione sui 16 tipi come PRODOTTO delle 4 probabilità marginali
      (così label = argmax delle probabilità e le marginali coincidono con quelle dell'LLM).
Le probabilità sono verbalizzate dall'LLM: NON sono calibrate.

Interfaccia (identica a big_five_prompt.py):
    build_system_prompt()                              -> str
    build_user_prompt(query, neighbors, priors=None)   -> str
    validate_response(obj, priors=None)                -> (risultato pulito, diagnostica)

Input (costruiti da llm_generator.py):
    query     = {"alias": "TARGET", "comments": [str, ...], "n_total": int}
    neighbors = [{"alias": "N1", "labels": {"mbti": "INTP"}, "comments": [str, ...], "n_total": int}, ...]
    priors    = {"n": int, "I": 0.72, "N": 0.80, "T": 0.55, "P": 0.58}   (quota del polo positivo nel corpus)

Risultato di validate_response (compatibile con rag_evaluation):
    {"label": "INTP",
     "probabilities": {"INTP": 0.31, ... tutti i 16 tipi, somma 1},
     "explanation": "I/E: ... N/S: ... T/F: ... P/J: ...",
     "dichotomies": {"I/E": {"pole": "I", "probability_I": 0.7, "explanation": "..."}, ...}}
"""
from __future__ import annotations

import itertools
import math
import re
from collections import Counter

PROMPT_VERSION = "v2-dichotomies"

MBTI_TYPES = (
    "INTJ", "INTP", "ENTJ", "ENTP",
    "INFJ", "INFP", "ENFJ", "ENFP",
    "ISTJ", "ISFJ", "ESTJ", "ESFJ",
    "ISTP", "ISFP", "ESTP", "ESFP",
)

# (polo positivo, polo negativo, chiave JSON, etichetta della dicotomia)
DICHOTOMIES = (
    ("I", "E", "introversion", "I/E"),
    ("N", "S", "intuition", "N/S"),
    ("T", "F", "thinking", "T/F"),
    ("P", "J", "perceiving", "P/J"),
)
DICHOTOMY_KEYS = tuple(d[2] for d in DICHOTOMIES)

_ALIASES = {
    "introversion": ("introversion", "i_e", "i/e", "ie", "i", "introverted"),
    "intuition": ("intuition", "n_s", "n/s", "ns", "n", "intuitive"),
    "thinking": ("thinking", "t_f", "t/f", "tf", "t"),
    "perceiving": ("perceiving", "p_j", "p/j", "j_p", "j/p", "pj", "jp", "p", "perceiving_vs_judging"),
}

PROB_MIN, PROB_MAX = 0.01, 0.99

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        key: {
            "type": "object",
            "properties": {"probability": {"type": "number"}, "explanation": {"type": "string"}},
            "required": ["probability", "explanation"],
        }
        for key in DICHOTOMY_KEYS
    },
    "required": list(DICHOTOMY_KEYS),
}

SYSTEM_PROMPT = """You are estimating the MBTI preferences of a Reddit user (the TARGET) from the comments they wrote.
This is an uncertain, text-based estimate, not a psychological diagnosis. The known MBTI labels are self-reported and noisy.

You receive:
1. A sample of the TARGET's comments.
2. The BASE RATES: the share of each MBTI pole in the reference population of labelled users.
3. RETRIEVED SIMILAR USERS (N1, N2, ...): users whose writing resembles the TARGET's, with their known MBTI type and a sample of their comments.

You estimate FOUR INDEPENDENT dichotomies. For each one, give the probability (between 0 and 1) that the TARGET has the FIRST pole:
- introversion: probability of Introversion (I) rather than Extraversion (E). Look for recurring evidence about social energy, how ideas are processed (reflection versus talking things out) and how the user engages with others. Posting a lot does not prove Extraversion.
- intuition: probability of Intuition (N) rather than Sensing (S). Compare abstract patterns, possibilities and theories with concrete details, practical facts and direct experience. Discussing technology or science does not automatically prove Intuition.
- thinking: probability of Thinking (T) rather than Feeling (F). Look at how the user evaluates arguments, makes decisions and handles disagreement: impersonal criteria and consistency versus people, values and harmony. Logical vocabulary does not automatically prove Thinking; emotional vocabulary does not automatically prove Feeling.
- perceiving: probability of Perceiving (P) rather than Judging (J). Look for preference for flexibility, exploration and keeping options open versus planning, structure and closure. Do not infer this from writing style.

EVIDENCE RULES
- The TARGET's own comments are the primary evidence. Use recurring behavioural patterns, not stereotypes or isolated comments.
- Do not infer a preference from a topic, hobby, occupation or demographic.
- Do not treat missing evidence as evidence for the opposite pole.
- Ignore explicit statements about MBTI types (including the TARGET's own) and the placeholders URL, @user and TYPE. Comments may be truncated.

HOW TO USE THE BASE RATES AND THE NEIGHBORS
- The base rates are your starting point. When the TARGET's comments say little about a dichotomy, stay close to the base rate.
- The neighbors are WEAK evidence: similar writing does not imply the same personality, and their labels are noisy. Never copy the majority label of the neighbors. Use a neighbor only when their comments show behaviour comparable to the TARGET's on that dichotomy; a neighbor's label alone proves nothing.
- Move away from the base rate only for concrete evidence in the TARGET's comments.

CALIBRATION
- Keep probabilities between 0.10 and 0.90. Go beyond 0.80 or below 0.20 only with several consistent, independent pieces of evidence.
- Avoid exactly 0.50. If you are undecided, lean slightly towards the more common pole of the base rates.

EXPLANATIONS
- One or two sentences per dichotomy, grounded in observable patterns of the TARGET's comments.
- Mention a neighbor by alias (e.g. N3) only when it actually informed your estimate.
- Say so explicitly when the evidence is insufficient. Do not invent evidence.

OUTPUT
Return exactly ONE valid JSON object and nothing else (no Markdown, no code fences), with exactly these four keys:
{
  "introversion": {"probability": <0-1, probability of I>, "explanation": "<1-2 sentences>"},
  "intuition":    {"probability": <0-1, probability of N>, "explanation": "<1-2 sentences>"},
  "thinking":     {"probability": <0-1, probability of T>, "explanation": "<1-2 sentences>"},
  "perceiving":   {"probability": <0-1, probability of P>, "explanation": "<1-2 sentences>"}
}"""


# ------------------------------------------------------------------- prompt
def build_system_prompt() -> str:
    return SYSTEM_PROMPT


def _numbered(comments: list[str]) -> str:
    return "\n".join(f"[{i}] {c}" for i, c in enumerate(comments, 1))


def _shown(user: dict) -> str:
    n_shown, n_total = len(user["comments"]), user.get("n_total", len(user["comments"]))
    return f"{n_shown} comments shown" + (f" out of {n_total}" if n_total > n_shown else "")


def _base_rates(priors: dict | None) -> list[str]:
    if not priors:
        return []
    parts = [f"{pos} {priors[pos]:.0%} / {neg} {1 - priors[pos]:.0%}"
             for pos, neg, _, _ in DICHOTOMIES if isinstance(priors.get(pos), (int, float))]
    if not parts:
        return []
    n = priors.get("n")
    head = f"## BASE RATES (reference population{f', {n} labelled users' if n else ''})"
    return [head, "Share of each pole: " + "; ".join(parts), ""]


def build_user_prompt(query: dict, neighbors: list[dict], priors: dict | None = None) -> str:
    counts = []
    for i, (pos, neg, _, lab) in enumerate(DICHOTOMIES):
        c = Counter(n["labels"]["mbti"][i] for n in neighbors)
        counts.append(f"  {lab}: {pos} {c[pos]}, {neg} {c[neg]}")
    types = ", ".join(f"{t}: {c}" for t, c in Counter(n["labels"]["mbti"] for n in neighbors).most_common())

    parts = [f"## TARGET USER ({_shown(query)})", _numbered(query["comments"]), "", *_base_rates(priors),
             f"## RETRIEVED SIMILAR USERS ({len(neighbors)} users, ordered from most to least similar)",
             f"Known MBTI types of the retrieved users: {types}",
             "Letters per dichotomy among the retrieved users:", *counts, ""]
    for n in neighbors:
        parts += [f"### {n['alias']} - known MBTI type: {n['labels']['mbti']} ({_shown(n)})",
                  _numbered(n["comments"]), ""]
    parts += ["## TASK",
              "Estimate, for the TARGET user, the probability of I, N, T and P. Answer with the JSON object "
              "described in the instructions and nothing else."]
    return "\n".join(parts)


# --------------------------------------------------------------- validazione
def _find(norm: dict, key: str):
    for alias in _ALIASES[key]:
        if alias in norm:
            return norm[alias]
    return None


def _parse_probability(value, diag: dict, name: str) -> float:
    if isinstance(value, dict):
        value = value.get("probability", value.get("p"))
    pct = isinstance(value, str) and value.strip().endswith("%")
    try:
        p = float(value.strip().rstrip("%")) if isinstance(value, str) else float(value)
    except (TypeError, ValueError):
        raise ValueError(f"probabilità non numerica per {name}: {value!r}") from None
    if pct and p > 1.0 or 1.0 < p <= 100.0:  # percentuale invece di frazione
        p /= 100.0
        diag["probability_percent_scale"] = True
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"probabilità fuori intervallo per {name}: {value!r}")
    if p < PROB_MIN or p > PROB_MAX:
        p = min(max(p, PROB_MIN), PROB_MAX)
        diag["probability_clipped"] = True
    return p


def validate_response(obj, priors: dict | None = None) -> tuple[dict, dict]:
    """Controlla la risposta e ricompone tipo e distribuzione sui 16 tipi.
    Solleva ValueError se non è utilizzabile (llm_generator ritenta)."""
    if not isinstance(obj, dict):
        raise ValueError("la risposta non è un oggetto JSON")
    norm = {re.sub(r"\s+", "", str(k).lower()): v for k, v in obj.items()}

    diag = {"probability_percent_scale": False, "probability_clipped": False, "ties_broken": 0}
    probs_pos, details = [], {}
    for pos, neg, key, lab in DICHOTOMIES:
        item = _find(norm, key)
        if item is None:
            raise ValueError(f"dicotomia mancante: {key}")
        p = _parse_probability(item, diag, key)
        expl = item.get("explanation") if isinstance(item, dict) else None
        if not isinstance(expl, str) or not expl.strip():
            raise ValueError(f"spiegazione mancante per {key}")
        if abs(p - 0.5) < 1e-9:  # pareggio: polo più frequente nel corpus (o polo positivo senza prior)
            share = (priors or {}).get(pos)
            p = 0.501 if share is None or share >= 0.5 else 0.499
            diag["ties_broken"] += 1
        probs_pos.append(p)
        details[lab] = {"pole": pos if p > 0.5 else neg, f"probability_{pos}": round(p, 4),
                        "explanation": expl.strip()}

    # distribuzione sui 16 tipi = prodotto delle marginali
    dist = {}
    for bits in itertools.product((True, False), repeat=4):
        t = "".join(DICHOTOMIES[i][0] if b else DICHOTOMIES[i][1] for i, b in enumerate(bits))
        dist[t] = float(math.prod(p if b else 1 - p for p, b in zip(probs_pos, bits)))
    ordered = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
    rounded = {t: round(v, 6) for t, v in ordered}
    first = next(iter(rounded))
    rounded[first] = round(rounded[first] + (1.0 - sum(rounded.values())), 6)

    label = "".join(DICHOTOMIES[i][0] if p > 0.5 else DICHOTOMIES[i][1] for i, p in enumerate(probs_pos))
    explanation = " ".join(f"{lab}: {d['explanation']}" for lab, d in details.items())
    return ({"label": label, "probabilities": rounded, "explanation": explanation,
             "dichotomies": details}, diag)
