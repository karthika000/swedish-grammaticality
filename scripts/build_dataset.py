"""Build the training set.

Sources
  * clean prose paragraphs from Swedish Wikipedia, plus the correct sentences
    of DaLAJ-GED; each clean passage is kept as a "good" example and paired
    with a copy carrying 1-4 synthetic errors (grammar_scorer.corrupt),
  * the real learner errors of DaLAJ-GED (one error each),
  * the 478 labelled examples of the task's starter data.

A good passage and its corrupted copy share a ``group`` and always land in the
same split, so validation never contains a near-duplicate of a training text.

Example:
    python scripts/build_dataset.py --n-wiki 40000 --out data/built
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import spacy
from spacy.tokens import Doc

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grammar_scorer.corrupt import CLEAN_SCORE, corrupt, score_for  # noqa: E402
from grammar_scorer.sources import dalaj, read_jsonl, read_lines, wikipedia_paragraphs  # noqa: E402

N_ERRORS, N_ERRORS_WEIGHTS = [1, 2, 3, 4], [0.45, 0.30, 0.17, 0.08]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/built", help="output folder for train/validation JSONL")
    p.add_argument("--n-wiki", type=int, default=40_000, help="Wikipedia paragraphs to use (0 to skip)")
    p.add_argument("--no-dalaj", action="store_true", help="skip DaLAJ-GED")
    p.add_argument("--clean-text", help="optional file with extra clean Swedish text, one passage per line")
    p.add_argument("--starter", default="data/train.jsonl", help="task starter data ('' to skip)")
    p.add_argument("--starter-repeats", type=int, default=3, help="upsampling factor for the starter data")
    p.add_argument("--p-heavy", type=float, default=0.05, help="share of corruptions with 5-8 errors")
    p.add_argument("--val-pct", type=int, default=3, help="percent of groups held out for validation")
    p.add_argument("--min-count", type=int, default=2, help="min corpus frequency for the vocabulary")
    p.add_argument("--workers", type=int, default=1, help="spaCy processes")
    p.add_argument("--seed", type=int, default=13)
    return p.parse_args()


def sample_passage(doc: Doc, rng: random.Random) -> Doc:
    """A window of 1-3 consecutive sentences, so the model sees varied lengths."""
    sents = list(doc.sents)
    k = min(len(sents), rng.choice([1, 1, 2, 3]))
    s = rng.randrange(len(sents) - k + 1)
    return doc[sents[s].start : sents[s + k - 1].end].as_doc()


def build_vocab(docs: list[Doc], min_count: int) -> frozenset[str]:
    counts = Counter(t.text.lower() for d in docs for t in d if t.is_alpha)
    return frozenset(w for w, c in counts.items() if c >= min_count)


def example(text: str, errors: list[str], source: str, group: str, score: float | None = None) -> dict:
    score = score_for(errors) if score is None else score
    return {
        "text": text,
        "score": score,
        "label": "good" if score >= 0.9 else "poor",
        "errors": errors,
        "source": source,
        "group": group,
    }


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    nlp = spacy.load("sv_core_news_sm", disable=["ner", "lemmatizer"])

    clean: list[tuple[str, str]] = []
    if args.n_wiki:
        clean += [(p, "wikipedia") for p in wikipedia_paragraphs(args.n_wiki, seed=args.seed)]
    dalaj_rows = [] if args.no_dalaj else dalaj("train")
    clean += [(r["text"], "dalaj") for r in dalaj_rows if r["correct"]]
    if args.clean_text:
        clean += [(t, "custom") for t in read_lines(args.clean_text)]
    print(f"Parsing {len(clean)} clean passages...")
    docs = list(nlp.pipe((t for t, _ in clean), batch_size=256, n_process=args.workers))
    vocab = build_vocab(docs, args.min_count)

    rows = []
    for i, (doc, (_, source)) in enumerate(zip(docs, clean, strict=True)):
        passage, group = sample_passage(doc, rng), f"{source}-{i}"
        rows.append(example(passage.text, [], source, group, score=CLEAN_SCORE))
        heavy = rng.random() < args.p_heavy
        n = rng.randint(5, 8) if heavy else rng.choices(N_ERRORS, N_ERRORS_WEIGHTS)[0]
        if result := corrupt(passage, n, rng, vocab):
            rows.append(example(result.text, result.kinds, source, group))

    rows += [
        example(r["text"], ["learner_error"], "dalaj", f"dalaj-err-{i}") for i, r in enumerate(dalaj_rows) if not r["correct"]
    ]

    if args.starter:
        for r in read_jsonl(args.starter):
            errors = [e.strip() for e in (r.get("error") or "").split(";") if e.strip()]
            rows += [example(r["text"], errors, "starter", f"starter-{r['group']}", score=r["score"])] * args.starter_repeats

    def in_val(group: str) -> bool:
        return int(hashlib.md5(group.encode()).hexdigest(), 16) % 100 < args.val_pct

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits = {"train": [r for r in rows if not in_val(r["group"])], "validation": [r for r in rows if in_val(r["group"])]}
    for name, split in splits.items():
        rng.shuffle(split)
        with open(out / f"{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in split)

    kinds = Counter(k for r in rows if r["source"] != "starter" for k in r["errors"])
    print(f"Wrote {len(splits['train'])} train / {len(splits['validation'])} validation rows to {out}")
    print("Labels:", dict(Counter(r["label"] for r in rows)), "| sources:", dict(Counter(r["source"] for r in rows)))
    print("Error kinds:", dict(kinds.most_common()))


if __name__ == "__main__":
    main()
