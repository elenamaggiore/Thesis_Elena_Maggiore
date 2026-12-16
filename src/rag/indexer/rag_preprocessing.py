"""
rag_preprocessing.py
--------------------
Prende i dati originali (mbti_comments.csv, big_five_comments.csv, comments_final.csv)
e le etichette (author_profiles.csv), e li prepara per chunker/encoder e per BM25.

Schema atteso dei file di commenti:
    author, author_flair_text, body, created_utc, subreddit, lang
(usati solo: author, body, lang. author_flair_text NON viene usato: spesso contiene
 direttamente il tipo MBTI.)

Cosa fa:
  - tiene solo i commenti in inglese (lang == 'en')
  - pulisce il testo (HTML, link markdown, URL, menzioni, citazioni, [deleted]) e toglie i duplicati
  - corpus "mbti":     solo autori con un tipo MBTI valido in author_profiles.csv
  - corpus "big_five": solo autori con tutti e 5 i tratti in author_profiles.csv
  - corpus "test":     tutti gli autori di comments_final.csv (etichette salvate dove esistono)
  - toglie dai corpora mbti/big_five gli autori del test (niente data leakage)
  - binarizza i 5 tratti Big Five in "low" / "high" con soglia (default 50). Le colonne
    openness, conscientiousness, ... vengono SOVRASCRITTE (i punteggi numerici non vengono
    salvati). Vale per tutti i corpora: mbti, big_five e test.

Regola di binarizzazione:  punteggio >= soglia -> "high",  punteggio < soglia -> "low".
Punteggio mancante (NaN) -> valore mancante.
ATTENZIONE: la soglia 50 presuppone punteggi su scala 0-100. Se i valori sono su scala 0-1
il programma lo segnala (con soglia 50 sarebbero tutti "low"): usa --big-five-threshold 0.5.

Output in data/processed/:
    {nome}_comments.csv   author_id, comment_id, text
    {nome}_labels.csv     author_id, mbti, introverted, intuitive, thinking, perceiving,
                          openness, conscientiousness, extraversion, agreeableness, neuroticism
                          (questi ultimi cinque con valori "low" / "high")

Uso (dalla root personality_rag/):
    python -m indexer.rag_preprocessing --data-dir "C:\\Users\\37350\\Documents\\Thesis_data"
    python -m indexer.rag_preprocessing --data-dir ... --big-five-threshold 50
"""
from __future__ import annotations

import argparse
import html
import logging
import re
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

# L'ordine conta: "test" per primo, così se ne possono escludere gli autori dagli altri corpora.
DATASETS = {
    "test": "comments_final.csv",
    "mbti": "mbti_comments.csv",
    "big_five": "big_five_comments.csv",
}
LABELS_FILE = "author_profiles.csv"

AUTHOR_COL, TEXT_COL, LANG_COL = "author", "body", "lang"
MBTI_COL = "mbti"
DICHOTOMY_COLS = ["introverted", "intuitive", "thinking", "perceiving"]
BIG_FIVE_COLS = ["openness", "conscientiousness", "extraversion", "agreeableness", "neuroticism"]
LABEL_COLS = [MBTI_COL, *DICHOTOMY_COLS, *BIG_FIVE_COLS]

# Big Five binario: i tratti diventano "low" / "high" rispetto alla soglia
BIG_FIVE_THRESHOLD = 50.0
LOW, HIGH = "low", "high"

# Placeholder (riusati da rag_create_documents per toglierli dal BM25)
URL_TOKEN = "URL"
USER_TOKEN = "@user"
TYPE_TOKEN = "TYPE"

_MBTI_VALID = re.compile(r"^([EI][NS][TF][JP])")
_TYPE_RE = re.compile(r"\b[EI][NS][TF][JP]s?\b", re.IGNORECASE)  # "INTP", "infjs"
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_USER_RE = re.compile(r"(?<![\w/])/?u/[\w-]+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [testo](url) -> testo
_QUOTE_RE = re.compile(r"^\s*>+\s?", flags=re.M)  # citazioni reddit
_MD_CHARS_RE = re.compile(r"[*~`^]+")
_WS_RE = re.compile(r"\s+")
_DELETED = {"[deleted]", "[removed]", "deleted", "removed", ""}
_BOT_AUTHORS = {"automoderator"}


# ---------------------------------------------------------------- testo
def clean_text(text: str, mask_types: bool = False) -> str:
    """Pulizia leggera. Niente lowercase (lo decide il tokenizer del modello, cased o
    uncased) e punteggiatura intatta (per i BERT porta informazione)."""
    text = html.unescape(str(text))
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _URL_RE.sub(URL_TOKEN, text)
    text = _USER_RE.sub(USER_TOKEN, text)
    text = _QUOTE_RE.sub("", text)
    text = _MD_CHARS_RE.sub("", text)
    if mask_types:
        text = _TYPE_RE.sub(TYPE_TOKEN, text)
    return _WS_RE.sub(" ", text).strip()


def clean_comments(df: pd.DataFrame, min_chars: int = 10, mask_types: bool = False,
                   drop_duplicates: bool = True) -> pd.DataFrame:
    """df grezzo (author, body) -> df con colonne author_id, text."""
    out = pd.DataFrame({"author_id": df[AUTHOR_COL].astype(str).str.strip(), "text": df[TEXT_COL]})
    out = out.dropna()
    out = out[~out["author_id"].str.lower().isin(_DELETED | _BOT_AUTHORS)]
    out = out[~out["text"].astype(str).str.strip().str.lower().isin(_DELETED)]
    out["text"] = out["text"].map(lambda t: clean_text(t, mask_types))
    out = out[out["text"].str.len() >= min_chars]
    if drop_duplicates:  # stesso autore, stesso testo (spam, bot, copia-incolla)
        out = out.drop_duplicates(subset=["author_id", "text"])
    return out.reset_index(drop=True)


def finalize(df: pd.DataFrame, min_comments: int = 1, max_comments: int | None = None,
             seed: int = 42) -> pd.DataFrame:
    """Tetto opzionale di commenti per autore (campione casuale riproducibile),
    soglia minima di commenti, e assegnazione dei comment_id."""
    if max_comments:
        keep = df.sample(frac=1, random_state=seed).groupby("author_id").head(max_comments).index
        df = df.loc[keep.sort_values()]
    counts = df["author_id"].map(df["author_id"].value_counts())
    df = df[counts >= min_comments].reset_index(drop=True)
    df["comment_id"] = df["author_id"] + "_" + df.groupby("author_id").cumcount().astype(str)
    return df[["author_id", "comment_id", "text"]]


# ------------------------------------------------------------- etichette
def _binarize_score(value: float, threshold: float):
    """>= soglia -> 'high', < soglia -> 'low', NaN -> NA."""
    if pd.isna(value):
        return pd.NA
    return HIGH if value >= threshold else LOW


def binarize_big_five(df: pd.DataFrame, threshold: float = BIG_FIVE_THRESHOLD) -> pd.DataFrame:
    """Sovrascrive i 5 tratti numerici con 'low' / 'high' (NaN resta mancante)."""
    for c in BIG_FIVE_COLS:
        df[c] = df[c].map(lambda v: _binarize_score(v, threshold)).astype("object")
    return df


def load_labels(path: Path, threshold: float = BIG_FIVE_THRESHOLD) -> pd.DataFrame:
    """author_profiles.csv -> una riga per autore, con author_id + colonne di LABEL_COLS.
    I tratti Big Five escono già binarizzati ('low' / 'high')."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in [AUTHOR_COL, MBTI_COL, *BIG_FIVE_COLS] if c not in header]
    if missing:
        raise KeyError(f"Colonne mancanti in {path.name}: {missing}")
    cols = [AUTHOR_COL] + [c for c in LABEL_COLS if c in header]
    df = pd.read_csv(path, usecols=cols, dtype=str, low_memory=False)

    df["author_id"] = df.pop(AUTHOR_COL).str.strip()
    df = df.dropna(subset=["author_id"])
    df[MBTI_COL] = df[MBTI_COL].str.strip().str.upper().str.extract(_MBTI_VALID, expand=False)
    for c in BIG_FIVE_COLS:  # sono TEXT nel DB: li converto in numeri
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in DICHOTOMY_COLS:
        if c in df:
            df[c] = df[c].str.strip().replace("", pd.NA)

    df = df.groupby("author_id", sort=False).first().reset_index()

    # controllo di scala: con punteggi in 0-1 la soglia 50 darebbe tutti "low"
    vals = df[BIG_FIVE_COLS].stack()
    if len(vals) and vals.max() <= 1.0 and threshold > 1.0:
        log.warning("I punteggi Big Five sembrano su scala 0-1 (max %.2f) ma la soglia è %g: "
                    "tutti i tratti risulterebbero 'low'. Usa --big-five-threshold 0.5.",
                    vals.max(), threshold)

    df = binarize_big_five(df, threshold)

    log.info("Etichette: %d autori | MBTI validi: %d | Big Five completi: %d",
             len(df), df[MBTI_COL].notna().sum(), df[BIG_FIVE_COLS].notna().all(axis=1).sum())
    for c in BIG_FIVE_COLS:
        n_hi, n_lo = (df[c] == HIGH).sum(), (df[c] == LOW).sum()
        log.info("  %-18s soglia %g -> high: %d | low: %d", c, threshold, n_hi, n_lo)
    return df[["author_id", *[c for c in LABEL_COLS if c in df.columns]]]


def eligible_authors(labels: pd.DataFrame, name: str) -> set[str] | None:
    """Autori ammessi in un corpus (None = tutti, per il test)."""
    if name == "mbti":
        return set(labels.loc[labels[MBTI_COL].notna(), "author_id"])
    if name == "big_five":
        return set(labels.loc[labels[BIG_FIVE_COLS].notna().all(axis=1), "author_id"])
    return None


# ---------------------------------------------------------------- run
def read_comments(path: Path, lang: str | None) -> pd.DataFrame:
    header = pd.read_csv(path, nrows=0).columns
    for c in (AUTHOR_COL, TEXT_COL):
        if c not in header:
            raise KeyError(f"Colonna '{c}' non trovata in {path.name}. Colonne: {list(header)}")
    usecols = [c for c in (AUTHOR_COL, TEXT_COL, LANG_COL) if c in header]
    df = pd.read_csv(path, usecols=usecols, dtype={AUTHOR_COL: str}, low_memory=False)
    n = len(df)
    if lang and LANG_COL in df.columns:
        df = df[df[LANG_COL].astype(str).str.strip().str.lower() == lang.lower()]
        log.info("  filtro lingua '%s': %d -> %d commenti", lang, n, len(df))
    elif lang:
        log.warning("  colonna '%s' assente in %s: nessun filtro di lingua", LANG_COL, path.name)
    return df


def run(data_dir: Path, out_dir: Path, labels_path: Path, datasets: list[str], lang: str | None = "en",
        min_chars: int = 10, min_comments: int = 1, max_comments: int | None = None,
        mask_types: bool = False, keep_overlap: bool = False, seed: int = 42,
        big_five_threshold: float = BIG_FIVE_THRESHOLD) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(labels_path, big_five_threshold)
    test_authors: set[str] | None = None

    for name in [d for d in DATASETS if d in datasets]:
        path = data_dir / DATASETS[name]
        if not path.exists():
            log.warning("File mancante, salto %s: %s", name, path)
            continue
        log.info("[%s] leggo %s", name, path)
        clean = clean_comments(read_comments(path, lang), min_chars, mask_types)

        if name == "test":
            test_authors = set(clean["author_id"])
        else:
            ok = eligible_authors(labels, name)
            before = clean["author_id"].nunique()
            clean = clean[clean["author_id"].isin(ok)]
            log.info("[%s] autori con etichetta valida: %d / %d", name, clean["author_id"].nunique(), before)

            if test_authors is None and (out_dir / "test_comments.csv").exists():
                test_authors = set(pd.read_csv(out_dir / "test_comments.csv", usecols=["author_id"],
                                               dtype=str)["author_id"])
            if test_authors:
                overlap = set(clean["author_id"]) & test_authors
                if overlap and not keep_overlap:
                    log.warning("[%s] %d autori sono anche nel test: li tolgo dal corpus", name, len(overlap))
                    clean = clean[~clean["author_id"].isin(overlap)]
                elif overlap:
                    log.warning("[%s] %d autori in comune col test (--keep-overlap attivo)", name, len(overlap))

        final = finalize(clean, min_comments, max_comments, seed)
        final.to_csv(out_dir / f"{name}_comments.csv", index=False)
        log.info("[%s] salvati %d commenti di %d autori", name, len(final), final["author_id"].nunique())

        lab = labels[labels["author_id"].isin(final["author_id"].unique())]
        lab.to_csv(out_dir / f"{name}_labels.csv", index=False)
        if name == "test":
            n_no = final["author_id"].nunique() - len(lab)
            if n_no:
                log.warning("[test] %d autori senza nessuna riga in author_profiles", n_no)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=Path("data"), help="cartella dei CSV originali")
    p.add_argument("--labels", type=Path, help=f"default: <data-dir>/{LABELS_FILE}")
    p.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    p.add_argument("--lang", default="en", help="lingua da tenere; 'any' per non filtrare")
    p.add_argument("--min-chars", type=int, default=10, help="scarta commenti più corti")
    p.add_argument("--min-comments", type=int, default=1, help="scarta autori con meno commenti")
    p.add_argument("--max-comments-per-author", type=int, default=None,
                   help="tetto di commenti per autore (campione casuale)")
    p.add_argument("--mask-types", action="store_true",
                   help="sostituisce le menzioni di tipi MBTI nel testo (es. 'INTP') con un placeholder")
    p.add_argument("--keep-overlap", action="store_true",
                   help="non togliere dai corpora gli autori presenti nel test")
    p.add_argument("--big-five-threshold", type=float, default=BIG_FIVE_THRESHOLD,
                   help="soglia di binarizzazione dei tratti Big Five: >= soglia 'high', altrimenti 'low' "
                        "(default 50, scala 0-100; per punteggi 0-1 usa 0.5)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    run(a.data_dir, a.out_dir, a.labels or a.data_dir / LABELS_FILE, a.datasets,
        None if a.lang.lower() == "any" else a.lang, a.min_chars, a.min_comments,
        a.max_comments_per_author, a.mask_types, a.keep_overlap, a.seed, a.big_five_threshold)
