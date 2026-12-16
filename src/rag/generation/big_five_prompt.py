"""
big_five_prompt.py
------------------
Prompt per il task Big Five BINARIO. Ogni tratto è "low" oppure "high" (soglia 50 sul punteggio
originale 0-100: "high" = 50 o più). Questo modulo NON chiama nessun LLM: costruisce i prompt e
valida la risposta. La chiamata vera la fa llm_generator.py.

Per ogni tratto l'LLM dà la probabilità che sia "high" (`probability_high`). L'etichetta la ricava il
codice (>= 0.5 -> high), così label e probabilità sono sempre coerenti e la probabilità può servire
come score (AUC). Le probabilità sono verbalizzate: NON sono calibrate.

Interfaccia (identica a mbti_prompt.py):
    build_system_prompt()                              -> str
    build_user_prompt(query, neighbors, priors=None)   -> str
    validate_response(obj, priors=None)                -> (risultato pulito, diagnostica)

Input (costruiti da llm_generator.py):
    query     = {"alias": "TARGET", "comments": [str, ...], "n_total": int}
    neighbors = [{"alias": "N1", "labels": {"openness": "high", ...}, "comments": [...], "n_total": int}, ...]
    priors    = {"n": int, "openness": 0.62, ...}   (quota di "high" per tratto nel corpus)

Risultato di validate_response (compatibile con rag_evaluation):
    {"openness": {"label": "high", "probability_high": 0.64, "explanation": "..."}, ...}
"""
from __future__ import annotations

from collections import Counter

PROMPT_VERSION = "v2-probability-high"

TRAITS = ("openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism")
LEVELS = ("low", "high")
PROB_MIN, PROB_MAX = 0.01, 0.99

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        t: {
            "type": "object",
            "properties": {"probability_high": {"type": "number"}, "explanation": {"type": "string"}},
            "required": ["probability_high", "explanation"],
        }
        for t in TRAITS
    },
    "required": list(TRAITS),
}

SYSTEM_PROMPT = """You are an expert in computational personality psychology. You estimate the Big Five (OCEAN) \
profile of a Reddit user (the TARGET) from the comments they wrote.

Each trait is a BINARY label derived from a questionnaire score on a 0-100 scale, split at 50: "high" means a score \
of 50 or more, "low" means a score below 50. "High" therefore means above the midpoint of the scale, not necessarily \
extreme. For each trait you give the probability (between 0 and 1) that the TARGET is "high".

You receive:
1. A sample of the TARGET's comments.
2. The BASE RATES: the share of "high" users for each trait in the reference population of labelled users.
3. RETRIEVED SIMILAR USERS (N1, N2, ...): users whose writing resembles the TARGET's, with their known high/low \
labels and a sample of their comments.

The five traits:
- openness: curiosity, intellectual interests, imagination, appetite for new ideas and experiences, versus preference \
for the familiar and the concrete.
- conscientiousness: organisation, discipline, carefulness, reliability, planning, versus spontaneity and disorder.
- extraversion: sociability, assertiveness, energy, enthusiasm in interaction, versus reserve and solitude.
- agreeableness: warmth, cooperation, empathy, trust, politeness, versus hostility, scepticism and competitiveness.
- neuroticism: emotional instability, anxiety, irritability, rumination, vulnerability to stress, versus calm and \
emotional stability.

HOW TO USE THE EVIDENCE
- The TARGET's own comments are the primary evidence: tone, vocabulary, how they treat other people, emotional \
expression, level of detail and structure. Do not infer a trait from a topic, hobby or occupation alone.
- The BASE RATES are your starting point for each trait. When the TARGET's comments say little about a trait, stay \
close to the base rate.
- The neighbors are WEAK evidence: similar writing does not imply the same personality, and the labels are noisy. \
Never copy the majority label of the neighbors. A neighbor supports an estimate only when their comments show \
behaviour comparable to the TARGET's on that trait.
- Move away from the base rate only for concrete evidence in the TARGET's comments.
- Decide each trait separately; do not let one trait automatically drive another.
- The tokens URL, @user and TYPE are anonymisation placeholders: ignore them. Comments may be truncated.

CALIBRATION
- Keep probabilities between 0.10 and 0.90. Go beyond 0.80 or below 0.20 only with several consistent, independent \
pieces of evidence.
- Avoid exactly 0.50. If you are undecided, lean slightly towards the more common level in the base rates.

EXPLANATIONS
- One or two sentences per trait, grounded in observable patterns of the TARGET's comments. Do not quote at length.
- Mention a neighbor by alias (e.g. N3) only when it actually informed your estimate.
- Say so explicitly when the evidence is insufficient. Do not invent evidence.

OUTPUT
Return exactly ONE valid JSON object and nothing else (no Markdown, no code fences), with exactly these five keys:
{
  "openness":          {"probability_high": <0-1>, "explanation": "<1-2 sentences>"},
  "conscientiousness": {"probability_high": <0-1>, "explanation": "<1-2 sentences>"},
  "extraversion":      {"probability_high": <0-1>, "explanation": "<1-2 sentences>"},
  "agreeableness":     {"probability_high": <0-1>, "explanation": "<1-2 sentences>"},
  "neuroticism":       {"probability_high": <0-1>, "explanation": "<1-2 sentences>"}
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
    lines = [f"  {t}: {priors[t]:.0%} high" for t in TRAITS if isinstance(priors.get(t), (int, float))]
    if not lines:
        return []
    n = priors.get("n")
    return [f"## BASE RATES (reference population{f', {n} labelled users' if n else ''})",
            "Share of users with a 'high' label per trait:", *lines, ""]


def build_user_prompt(query: dict, neighbors: list[dict], priors: dict | None = None) -> str:
    summary = []
    for t in TRAITS:
        c = Counter(n["labels"][t] for n in neighbors)
        summary.append(f"  {t}: high {c['high']}, low {c['low']}")

    parts = [f"## TARGET USER ({_shown(query)})", _numbered(query["comments"]), "", *_base_rates(priors),
             f"## RETRIEVED SIMILAR USERS ({len(neighbors)} users, ordered from most to least similar)",
             "Labels of the retrieved users, count per trait:", *summary, ""]
    for n in neighbors:
        labels = ", ".join(f"{t[:1].upper()}={n['labels'][t]}" for t in TRAITS)
        parts += [f"### {n['alias']} - known labels: {labels} ({_shown(n)})", _numbered(n["comments"]), ""]
    parts += ["(O=openness, C=conscientiousness, E=extraversion, A=agreeableness, N=neuroticism)", "",
              "## TASK",
              "Estimate, for the TARGET user, the probability of 'high' on each of the five traits. Answer with "
              "the JSON object described in the instructions and nothing else."]
    return "\n".join(parts)


# --------------------------------------------------------------- validazione
_PROB_KEYS = ("probability_high", "probability", "p_high", "prob_high")


def validate_response(obj, priors: dict | None = None) -> tuple[dict, dict]:
    """Controlla e normalizza la risposta. Solleva ValueError se non è utilizzabile (llm_generator ritenta).
    L'etichetta è ricavata dalla probabilità (>= 0.5 -> high)."""
    if not isinstance(obj, dict):
        raise ValueError("la risposta non è un oggetto JSON")
    norm = {str(k).strip().lower(): v for k, v in obj.items()}

    diag = {"probability_percent_scale": False, "probability_clipped": False, "ties_broken": 0}
    out: dict[str, dict] = {}
    for t in TRAITS:
        item = norm.get(t)
        if not isinstance(item, dict):
            raise ValueError(f"tratto mancante: {t}")
        raw = next((item[k] for k in _PROB_KEYS if k in item), None)
        pct = isinstance(raw, str) and raw.strip().endswith("%")
        try:
            p = float(raw.strip().rstrip("%")) if isinstance(raw, str) else float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"probability_high non numerica per {t}: {raw!r}") from None
        if pct and p > 1.0 or 1.0 < p <= 100.0:
            p /= 100.0
            diag["probability_percent_scale"] = True
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"probability_high fuori intervallo per {t}: {raw!r}")
        if p < PROB_MIN or p > PROB_MAX:
            p = min(max(p, PROB_MIN), PROB_MAX)
            diag["probability_clipped"] = True
        if abs(p - 0.5) < 1e-9:  # pareggio: livello più frequente nel corpus (senza prior: high)
            share = (priors or {}).get(t)
            p = 0.501 if share is None or share >= 0.5 else 0.499
            diag["ties_broken"] += 1
        expl = item.get("explanation")
        if not isinstance(expl, str) or not expl.strip():
            raise ValueError(f"spiegazione mancante per {t}")
        out[t] = {"label": "high" if p > 0.5 else "low", "probability_high": round(p, 4),
                  "explanation": expl.strip()}
    return out, diag
