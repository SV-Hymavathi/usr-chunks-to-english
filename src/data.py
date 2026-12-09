"""Load the USR Hindi-English corpus and its train/dev/test splits.

The corpus is read directly from its public GitHub repository
(https://github.com/SV-Hymavathi/usr-hindi-english-corpus, CC BY-NC-SA 4.0),
so this project does not copy the data.
"""
import json
import re
import urllib.request

BASE = "https://raw.githubusercontent.com/SV-Hymavathi/usr-hindi-english-corpus/main/corpus/"
DOMAINS = ["tourism", "health", "geography"]


def _get(url):
    with urllib.request.urlopen(url) as f:
        return f.read().decode("utf-8")


def load_corpus(base=BASE):
    """Return a list of dicts: id, domain, hindi, usr, reference, gold_chunks, generator_chunks."""
    rows = []
    for domain in DOMAINS:
        for line in _get(base + f"{domain}.jsonl").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_splits(rows, base=BASE):
    """Split rows into train/dev/test using the corpus's own id lists."""
    out = {}
    for split in ["train", "dev", "test"]:
        ids = set(_get(base + f"splits/{split}_ids.txt").split())
        out[split] = [r for r in rows if r["id"] in ids]
    return out


def strip_chunks(chunks):
    """Rule-only baseline: remove brackets and role labels, keep the words in chunk order.
    '[moksha]_SUBJ [by visit of saptapuris] [gets]_ACTIVE' -> 'moksha by visit of saptapuris gets'"""
    text = re.sub(r"\]_[A-Z_]+", "]", chunks)
    text = text.replace("[", " ").replace("]", " ")
    return re.sub(r"\s+", " ", text).strip()


def make_input(row, field="generator_chunks"):
    """Model input: an instruction plus the chunks produced from the USR."""
    return "Order these chunks into one fluent English sentence: " + row[field]
