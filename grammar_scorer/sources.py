"""Loaders for the raw text sources used to build the training set."""

from __future__ import annotations

import json
import random
import re
from collections.abc import Iterator
from pathlib import Path

WIKI_DATASET, WIKI_CONFIG = "wikimedia/wikipedia", "20231101.sv"
DALAJ_REPO = "sbx/superlim-2"
DALAJ_FILE = "data/dalaj-ged-superlim/dalaj-ged-superlim_{split}.jsonl"

_DETOK = [(re.compile(r"\s+([.,!?:;%)])"), r"\1"), (re.compile(r"([(])\s+"), r"\1"), (re.compile(r"\s+"), " ")]
_BAD_CHARS = re.compile(r"[|=<>{}\[\]#*_^~\\]|https?:|\d{4,}")


def detokenize(text: str) -> str:
    """Undo whitespace tokenisation such as 'Jag bor här .' -> 'Jag bor här.'"""
    for pattern, repl in _DETOK:
        text = pattern.sub(repl, text)
    return text.strip()


def looks_like_prose(text: str, min_chars: int = 40, max_chars: int = 700) -> bool:
    """Cheap filter that drops lists, tables, headings, citations and other non-prose."""
    if not (min_chars <= len(text) <= max_chars) or text[-1] not in ".!?":
        return False
    if not text[0].isupper() or _BAD_CHARS.search(text):
        return False
    letters = sum(c.isalpha() for c in text)
    return letters / len(text) > 0.75 and len(text.split()) >= 6


def wikipedia_paragraphs(n: int, seed: int, min_article_chars: int = 3000) -> Iterator[str]:
    """Yield ``n`` prose paragraphs from Swedish Wikipedia.

    Short articles are skipped because Swedish Wikipedia contains about a
    million bot-generated stubs (species, lakes, mountains) with templated text.
    """
    from datasets import load_dataset

    rng = random.Random(seed)
    stream = load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True)
    count = 0
    for article in stream.shuffle(seed=seed, buffer_size=10_000):
        if len(article["text"]) < min_article_chars:
            continue
        paragraphs = [p.strip() for p in article["text"].split("\n") if looks_like_prose(p.strip())]
        if paragraphs:  # one random paragraph per article, for topic diversity
            yield rng.choice(paragraphs)
            count += 1
            if count >= n:
                return


def dalaj(split: str = "train") -> list[dict]:
    """DaLAJ-GED: sentences by learners of Swedish, each with at most one error.

    Returns dicts with ``text`` and ``correct`` (bool), deduplicated.
    """
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DALAJ_REPO, DALAJ_FILE.format(split=split), repo_type="dataset")
    seen, rows = set(), []
    for row in read_jsonl(path):
        label = str(row["label"]).lower()
        if label not in {"correct", "incorrect", "0", "1"}:
            raise ValueError(f"Unexpected DaLAJ label: {row['label']!r}")
        text = detokenize(row["sentence"])
        if text in seen:
            continue
        seen.add(text)
        rows.append({"text": text, "correct": label in {"correct", "0"}})  # ClassLabel: 0 = correct
    return rows


def read_lines(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
