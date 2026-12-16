"""
llm_generator.py
----------------
Generazione finale MBTI e Big Five tramite LLM.

Per ogni utente TEST fa una richiesta per MBTI e una per Big Five. Il LLM riceve i commenti del
TARGET, le frequenze di base del corpus (calcolate sui corpora mbti/big_five, MAI sul test) e i
commenti + etichette dei vicini recuperati. Le etichette vere del TARGET non vengono mai passate.

Formato di risposta (definito in mbti_prompt.py / big_five_prompt.py, che contengono anche
validazione e ricomposizione del risultato):
    MBTI      4 dicotomie con probabilità -> tipo + distribuzione sui 16 tipi (prodotto delle marginali)
    Big Five  probability_high per tratto -> label high/low
Le probabilità sono verbalizzate dal LLM: NON sono calibrate.

Differenze principali rispetto alla versione precedente
    - prompt, schema JSON e validatore sono un'unica fonte (niente più "scores" vs "probabilities");
    - client Ollama NATIVO (/api/chat): imposta num_ctx per richiesta e segnala se il prompt è stato
      troncato (con l'endpoint OpenAI-compatibile il contesto resta quello di default, più corto);
    - temperatura 0 di default (riproducibile); sui retry sale, altrimenti rifarebbe la stessa risposta;
    - nei file raw: token usati, diagnostica, ultima risposta grezza dei fallimenti.

Uso:
    python -m src.rag.generation.llm_generator --task mbti --limit 5 --print-prompt
    python -m src.rag.generation.llm_generator --task both
    python -m src.rag.generation.llm_generator --task both --run-name prova2     # nuova config separata
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from ..indexer.build_vector_db import BIG_FIVE_COLS, VectorDB
from ..post_retrieval.class_balancing import neighbors_with_labels
from ..retrieval.common import TASKS, load_results, resolve_db_dir

from . import big_five_prompt, mbti_prompt

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

log = logging.getLogger(__name__)

PROMPTS = {"mbti": mbti_prompt, "big_five": big_five_prompt}
_MBTI_RE = re.compile(r"^([EI][NS][TF][JP])")


# ---------------------------------------------------------------------
# CLIENT LLM
# ---------------------------------------------------------------------
@dataclass
class LLMOutput:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class PromptTruncated(Exception):
    """Il prompt non è entrato nel contesto: il LLM non ha visto tutto. Non si ritenta."""


class LLMFailure(RuntimeError):
    def __init__(self, msg: str, last_text: str = ""):
        super().__init__(msg)
        self.last_text = last_text


def attempt_temperature(base: float | None, attempt: int) -> float | None:
    """Temperatura base al primo tentativo; sui retry sale (a T=0 rifarebbe la stessa risposta)."""
    if base is None:
        return None
    return base if attempt == 0 else min(0.8, base + 0.3 * attempt)


class OllamaClient:
    """API nativa di Ollama: permette num_ctx per richiesta, structured output e think=false."""

    def __init__(self, model: str, temperature: float | None, max_tokens: int, host: str | None,
                 num_ctx: int, think: bool, seed: int, timeout: float):
        import requests
        self.requests = requests
        host = (host or "http://localhost:11434").rstrip("/")
        self.host = host[:-3] if host.endswith("/v1") else host
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.num_ctx, self.think, self.seed, self.timeout = num_ctx, think, seed, timeout

    def complete(self, system: str, user: str, task: str, attempt: int = 0) -> LLMOutput:
        options = {"num_ctx": self.num_ctx, "num_predict": self.max_tokens, "seed": self.seed}
        temp = attempt_temperature(self.temperature, attempt)
        if temp is not None:
            options["temperature"] = temp
        body = {"model": self.model, "stream": False, "think": self.think,
                "format": PROMPTS[task].RESPONSE_SCHEMA, "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        r = self.requests.post(f"{self.host}/api/chat", json=body, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        pt, ct = data.get("prompt_eval_count"), data.get("eval_count")
        if pt is not None and pt >= self.num_ctx - 32:
            raise PromptTruncated(f"prompt di {pt} token con num_ctx={self.num_ctx}: contesto saturo, il prompt è "
                                  f"stato troncato. Aumenta --num-ctx o riduci i budget di caratteri.")
        return LLMOutput((data.get("message") or {}).get("content") or "", pt, ct)


class OpenAIClient:
    """OpenAI o qualunque server OpenAI-compatibile (vLLM, LM Studio...). Structured output con json_schema."""

    def __init__(self, model: str, temperature: float | None, max_tokens: int, base_url: str | None):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url) if base_url else OpenAI()
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def complete(self, system: str, user: str, task: str, attempt: int = 0) -> LLMOutput:
        kwargs = {"model": self.model, "max_tokens": self.max_tokens,
                  "response_format": {"type": "json_schema", "json_schema": {
                      "name": f"{task}_prediction", "strict": False, "schema": PROMPTS[task].RESPONSE_SCHEMA}},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        temp = attempt_temperature(self.temperature, attempt)
        if temp is not None:
            kwargs["temperature"] = temp
        resp = self.client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        if not (choice.message.content or "").strip():
            log.warning("Risposta vuota. finish_reason=%s usage=%s", choice.finish_reason, resp.usage)
        usage = getattr(resp, "usage", None)
        return LLMOutput(choice.message.content or "", getattr(usage, "prompt_tokens", None),
                         getattr(usage, "completion_tokens", None))


class AnthropicClient:
    def __init__(self, model: str, temperature: float | None, max_tokens: int, base_url: str | None):
        import anthropic
        self.client = anthropic.Anthropic(base_url=base_url) if base_url else anthropic.Anthropic()
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens

    def complete(self, system: str, user: str, task: str, attempt: int = 0) -> LLMOutput:
        kwargs = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                  "messages": [{"role": "user", "content": user}]}
        temp = attempt_temperature(self.temperature, attempt)
        if temp is not None:
            kwargs["temperature"] = temp
        resp = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        usage = getattr(resp, "usage", None)
        return LLMOutput(text, getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))


def make_client(a: argparse.Namespace):
    temp = None if a.temperature is None or a.temperature < 0 else a.temperature
    if a.llm_provider == "ollama":
        return OllamaClient(a.llm_model, temp, a.max_tokens, a.base_url, a.num_ctx, a.think, a.seed, a.timeout)
    if a.llm_provider == "anthropic":
        return AnthropicClient(a.llm_model, temp, a.max_tokens, a.base_url)
    return OpenAIClient(a.llm_model, temp, a.max_tokens, a.base_url)


# ---------------------------------------------------------------------
# JSON + CHIAMATA CON RETRY
# ---------------------------------------------------------------------
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def extract_json(text: str) -> dict:
    text = _THINK_RE.sub("", text or "")
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.IGNORECASE)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Nessun oggetto JSON nella risposta") from None
        obj = json.loads(text[start:end + 1])
    if not isinstance(obj, dict):
        raise ValueError("La risposta JSON non è un oggetto")
    return obj


def call_llm(client, system: str, user: str, task: str, priors: dict | None, max_retries: int,
             retry_wait: float) -> tuple[dict, dict, dict]:
    """Restituisce (risultato validato, diagnostica, usage). Ritenta se la risposta non è valida
    (subito, con temperatura più alta) o se l'API fallisce (con attesa esponenziale)."""
    last_error, last_text = None, ""
    for attempt in range(max_retries):
        try:
            out = client.complete(system, user, task, attempt)
            last_text = out.text
            log.debug("[%s] risposta grezza (tentativo %d):\n%s", task, attempt + 1, out.text)
            result, diag = PROMPTS[task].validate_response(extract_json(out.text), priors=priors)
            return result, diag, {"prompt_tokens": out.prompt_tokens, "completion_tokens": out.completion_tokens,
                                  "attempts": attempt + 1}
        except PromptTruncated:
            raise
        except ValueError as e:  # JSON o contenuto non valido
            last_error = e
            log.warning("[%s] risposta non valida, tentativo %d/%d: %s", task, attempt + 1, max_retries, e)
        except Exception as e:  # errore di rete/API
            last_error = e
            wait = retry_wait * (2 ** attempt)
            log.warning("[%s] errore API, tentativo %d/%d: %s. Attendo %.0fs", task, attempt + 1, max_retries, e, wait)
            time.sleep(wait)
    raise LLMFailure(f"Fallito dopo {max_retries} tentativi: {last_error}", last_text)


# ---------------------------------------------------------------------
# DATI
# ---------------------------------------------------------------------
def load_comments(path: Path, authors: set[str], chunksize: int = 500_000) -> dict[str, list[str]]:
    out = defaultdict(list)
    if not authors:
        return out
    for chunk in pd.read_csv(path, usecols=["author_id", "text"], dtype={"author_id": str}, chunksize=chunksize):
        chunk = chunk[chunk["author_id"].isin(authors)].dropna(subset=["text"])
        for author, text in zip(chunk["author_id"], chunk["text"]):
            out[author].append(str(text))
    return out


def select_comments(comments: list[str], author_id: str, char_budget: int, max_chars: int,
                    seed: int) -> tuple[list[str], int]:
    total = len(comments)
    order = list(range(total))
    random.Random(f"{seed}:{author_id}").shuffle(order)
    chosen, used = [], 0
    for index in order:
        comment = comments[index]
        if len(comment) > max_chars:
            comment = comment[:max_chars].rstrip() + "..."
        if used + len(comment) > char_budget:
            if char_budget - used < 80:
                break
            continue
        chosen.append(comment)
        used += len(comment)
    return chosen, total


def norm_level(v) -> str | None:
    """Etichetta Big Five di un vicino -> 'low' / 'high' / None. Accetta low/high, 0/1 e punteggi continui."""
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip().lower()
        if s in big_five_prompt.LEVELS:
            return s
        try:
            v = float(s)
        except ValueError:
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f):
        return None
    if f in (0.0, 1.0):
        return "high" if f == 1.0 else "low"
    return "high" if f >= (0.5 if f <= 1.0 else 50.0) else "low"


def extract_labels(task: str, meta: dict) -> dict | None:
    if task == "mbti":
        label = str(meta.get("mbti") or "").strip().upper()
        return {"mbti": label} if label in mbti_prompt.MBTI_TYPES else None
    labels = {c: norm_level(meta.get(c)) for c in BIG_FIVE_COLS}
    return labels if all(labels.values()) else None


def compute_priors(task: str, data_dir: Path) -> dict | None:
    """Frequenze di base dal CORPUS di riferimento ({task}_labels.csv). Mai dal test."""
    path = Path(data_dir) / f"{task}_labels.csv"
    if not path.exists():
        log.warning("[%s] %s non trovato: nessun base rate nel prompt", task, path)
        return None
    df = pd.read_csv(path, dtype=str, low_memory=False)
    if task == "mbti":
        types = df["mbti"].astype(str).str.strip().str.upper().str.extract(_MBTI_RE, expand=False).dropna()
        if types.empty:
            return None
        return {"n": int(len(types)),
                **{pos: float((types.str[i] == pos).mean()) for i, (pos, _, _, _) in enumerate(mbti_prompt.DICHOTOMIES)}}
    levels = pd.DataFrame({t: df[t].map(norm_level) for t in big_five_prompt.TRAITS if t in df.columns})
    if levels.empty:
        return None
    return {"n": int(levels.notna().all(axis=1).sum()),
            **{t: float((levels[t].dropna() == "high").mean()) for t in levels.columns}}


# ---------------------------------------------------------------------
# PROMPT
# ---------------------------------------------------------------------
def build_prompts(task: str, qid: str, cands: list[dict], q_comments: dict, n_comments: dict,
                  priors: dict | None, a: argparse.Namespace) -> tuple[str, str, list[str]]:
    module = PROMPTS[task]
    q_selected, q_total = select_comments(q_comments.get(qid, []), qid, a.query_char_budget,
                                          a.max_chars_per_comment, a.seed)
    if not q_selected:
        raise ValueError("L'utente TARGET non ha commenti nel file test")
    query = {"alias": "TARGET", "comments": q_selected, "n_total": q_total}

    neighbors = []
    for nb in cands:
        labels = extract_labels(task, nb)
        if labels is None:
            continue
        selected, total = select_comments(n_comments.get(nb["author_id"], []), nb["author_id"],
                                          a.neighbor_char_budget, a.max_chars_per_comment, a.seed)
        if not selected:
            continue
        neighbors.append({"alias": f"N{len(neighbors) + 1}", "author_id": nb["author_id"], "labels": labels,
                          "comments": selected, "n_total": total})
    if not neighbors:
        raise ValueError("Nessun vicino utilizzabile")

    return (module.build_system_prompt(), module.build_user_prompt(query, neighbors, priors),
            [n["author_id"] for n in neighbors])


# ---------------------------------------------------------------------
# FILE
# ---------------------------------------------------------------------
def tag(value: str) -> str:
    return re.sub(r"[^\w.-]+", "_", value)


def config_name(a: argparse.Namespace) -> str:
    """Stessa regola di sempre (rag_evaluation ricava il nome della config dal file predictions_<cfg>.json)."""
    cfg = f"{a.model}_{a.strategy}_{tag(a.llm_model)}"
    return f"{cfg}_{tag(a.run_name)}" if a.run_name else cfg


def raw_path(a: argparse.Namespace, task: str) -> Path:
    return a.out_dir / f"raw_{task}_{config_name(a)}.jsonl"


def load_raw(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    if rec.get("ok"):
                        done[rec["query_id"]] = rec
    return done


# ---------------------------------------------------------------------
# ESECUZIONE
# ---------------------------------------------------------------------
def run_task(task: str, a: argparse.Namespace, client) -> Path:
    results, _ = load_results(a.in_dir / f"final_{task}_{a.model}_{a.strategy}.json")
    queries = list(results)[:a.limit] if a.limit else list(results)
    result_path = raw_path(a, task)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    if a.restart and result_path.exists():
        result_path.unlink()

    done = {} if a.print_prompt else load_raw(result_path)
    todo = [q for q in queries if q not in done]
    log.info("[%s] %d utenti | già fatti: %d | da fare: %d", task, len(queries), len(done), len(todo))
    if a.print_prompt:
        todo = todo[:1]
    if not todo:
        return result_path

    priors = None if a.no_priors else compute_priors(task, a.data_dir)
    if priors:
        log.info("[%s] base rate dal corpus: %s", task, {k: round(v, 2) if isinstance(v, float) else v
                                                          for k, v in priors.items()})

    db = VectorDB.load(resolve_db_dir(a.db_root, task, a.model))
    neighbors = neighbors_with_labels({q: results[q] for q in todo}, db)
    if a.k:
        neighbors = {q: v[:a.k] for q, v in neighbors.items()}

    log.info("[%s] Carico i commenti...", task)
    query_comments = load_comments(a.data_dir / "test_comments.csv", set(todo))
    needed = {nb["author_id"] for q in todo for nb in neighbors[q]}
    neighbor_comments = load_comments(a.data_dir / f"{task}_comments.csv", needed)

    if a.print_prompt:
        system, user, _ = build_prompts(task, todo[0], neighbors[todo[0]], query_comments, neighbor_comments,
                                        priors, a)
        print(f"\n{'=' * 30} SYSTEM [{task}] {'=' * 30}\n{system}\n\n{'=' * 30} USER [{task}] {'=' * 30}\n{user}")
        n_chars = len(system) + len(user)
        print(f"\n[{n_chars} caratteri, circa {n_chars // 4} token; num_ctx={getattr(a, 'num_ctx', '?')}]")
        return result_path

    def job(query_id: str) -> dict:
        record = {"query_id": query_id, "task": task, "ok": False}
        try:
            system, user, neighbor_ids = build_prompts(task, query_id, neighbors[query_id], query_comments,
                                                       neighbor_comments, priors, a)
            record["neighbor_ids"] = neighbor_ids
            result, diag, usage = call_llm(client, system, user, task, priors, a.max_retries, a.retry_wait)
            record.update({"result": result, "diagnostics": diag, "usage": usage, "ok": True})
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
            if isinstance(e, LLMFailure) and e.last_text:
                record["last_response"] = e.last_text[:2000]
            log.error("[%s] %s: %s", task, query_id, record["error"])
        return record

    n_ok = n_fail = 0
    prompt_tokens = []
    with result_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = [ex.submit(job, q) for q in todo]
        it = as_completed(futures)
        if tqdm:
            it = tqdm(it, total=len(futures), desc=f"LLM {task}", unit="utente")
        for fut in it:
            rec = fut.result()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += int(rec["ok"])
            n_fail += int(not rec["ok"])
            pt = (rec.get("usage") or {}).get("prompt_tokens")
            if pt:
                prompt_tokens.append(pt)
    log.info("[%s] Completati: %d | Falliti: %d%s", task, n_ok, n_fail,
             f" | token di prompt: media {sum(prompt_tokens) / len(prompt_tokens):.0f}, max {max(prompt_tokens)}"
             if prompt_tokens else "")
    return result_path


def merge(a: argparse.Namespace, tasks: list[str]) -> Path:
    per_task = {t: load_raw(raw_path(a, t)) for t in tasks}
    user_ids = []
    for t in tasks:
        for uid in per_task[t]:
            if uid not in user_ids:
                user_ids.append(uid)

    meta = {"retrieval_model": a.model, "strategy": a.strategy, "llm": a.llm_model, "k": a.k,
            "temperature": a.temperature, "num_ctx": a.num_ctx if a.llm_provider == "ollama" else None,
            "priors_in_prompt": not a.no_priors, "run_name": a.run_name,
            "prompt_version": {"mbti": mbti_prompt.PROMPT_VERSION, "big_five": big_five_prompt.PROMPT_VERSION}}
    records = []
    for uid in user_ids:
        m, b = per_task.get("mbti", {}).get(uid), per_task.get("big_five", {}).get(uid)
        records.append({"user_id": uid,
                        "mbti": m["result"] if m else None,
                        "big_five": b["result"] if b else None,
                        "neighbors": {"mbti": m["neighbor_ids"] if m else None,
                                      "big_five": b["neighbor_ids"] if b else None},
                        "meta": meta})

    out = a.out_dir / f"predictions_{config_name(a)}.json"
    tmp = out.with_name(out.name + ".tmp")
    tmp.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    n_both = sum(r["mbti"] is not None and r["big_five"] is not None for r in records)
    log.info("Salvato %s | %d utenti | %d con entrambi i task", out, len(records), n_both)
    return out


# ---------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", choices=[*TASKS, "both"], default="both")
    p.add_argument("--model", default="mentalbert", help="modello di retrieval (nome dei file final_*)")
    p.add_argument("--strategy", choices=["top_k", "mmr"], default="top_k")
    p.add_argument("--k", type=int, help="usa solo i primi k vicini del file final_*")
    p.add_argument("--llm-provider", choices=["ollama", "anthropic", "openai"], default="ollama")
    p.add_argument("--llm-model", default="qwen3:8b")
    p.add_argument("--base-url", help="ollama: http://localhost:11434 (anche con /v1, viene tolto)")
    p.add_argument("--temperature", type=float, default=0.0, help="negativa = non inviarla; sui retry sale")
    p.add_argument("--max-tokens", type=int, default=2000)
    p.add_argument("--num-ctx", type=int, default=16384, help="solo Ollama: finestra di contesto per richiesta")
    p.add_argument("--think", action="store_true", help="solo Ollama: abilita il thinking (default: spento)")
    p.add_argument("--timeout", type=float, default=600.0, help="solo Ollama: timeout per richiesta (s)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-retries", type=int, default=4)
    p.add_argument("--retry-wait", type=float, default=5.0)
    p.add_argument("--query-char-budget", type=int, default=12000)
    p.add_argument("--neighbor-char-budget", type=int, default=2500)
    p.add_argument("--max-chars-per-comment", type=int, default=800)
    p.add_argument("--no-priors", action="store_true", help="non mettere i base rate nel prompt")
    p.add_argument("--run-name", help="suffisso del nome della config (per tenere separati più esperimenti)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--in-dir", type=Path, default=Path("data/retrieval"))
    p.add_argument("--db-root", type=Path, default=Path("vector_db"))
    p.add_argument("--out-dir", type=Path, default=Path("data/generation"))
    p.add_argument("--limit", type=int)
    p.add_argument("--print-prompt", action="store_true")
    p.add_argument("--restart", action="store_true", help="cancella i raw esistenti di questa config")
    p.add_argument("--merge-only", action="store_true")
    p.add_argument("--verbose", action="store_true", help="logga le risposte grezze")
    args = p.parse_args()

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(levelname)s: %(message)s")
    tasks = list(TASKS) if args.task == "both" else [args.task]

    if not args.merge_only:
        client = None if args.print_prompt else make_client(args)
        for t in tasks:
            run_task(t, args, client)
    if not args.print_prompt:
        merge(args, tasks)
