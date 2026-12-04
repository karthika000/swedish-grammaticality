"""Rule-based generator of realistic Swedish grammatical errors.

Each operation takes a spaCy ``Doc`` and returns an :class:`Edit` (a set of
token replacements) or ``None`` when the sentence offers no place to apply it.
The operations target the error types that learners of Swedish and weak
machine-generated text typically produce: V2 word order, negation placement,
definiteness, grammatical gender, adjective agreement, verb forms, pronoun
case, reflexive possessives, prepositions, plural forms and split compounds.

Every rewrite is chosen so that the result is ungrammatical in context, not
merely a different grammatical sentence (e.g. we never swap one finite tense
for another).
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from itertools import pairwise

from spacy.tokens import Doc, Token

VOWELS = set("aeiouyåäö")


@dataclass(frozen=True)
class Edit:
    kind: str
    changes: dict[int, str]  # token index -> replacement text ("" deletes the token)


@dataclass(frozen=True)
class Corruption:
    text: str
    edits: list[Edit]

    @property
    def kinds(self) -> list[str]:
        return [e.kind for e in self.edits]


Operation = Callable[[Doc, random.Random, frozenset[str]], Edit | None]


# --------------------------------------------------------------------------- helpers


def _match_case(src: str, new: str) -> str:
    return new[:1].upper() + new[1:] if src[:1].isupper() else new


def _morph(tok: Token, feat: str) -> str:
    vals = tok.morph.get(feat)
    return vals[0] if vals else ""


def _is_finite(tok: Token) -> bool:
    return tok.pos_ in {"VERB", "AUX"} and _morph(tok, "VerbForm") == "Fin"


def _known(word: str, vocab: frozenset[str]) -> bool:
    """Accept any word when no vocabulary is given (unit tests)."""
    return not vocab or word.lower() in vocab


def _swap(doc: Doc, i: int, j: int, kind: str) -> Edit:
    """Swap two tokens, keeping sentence-initial capitalisation correct."""
    a, b = doc[i], doc[j]
    ta, tb = a.text, b.text
    if a.is_sent_start:
        ta = ta if a.pos_ == "PROPN" else ta.lower()
        tb = _match_case(a.text, tb)
    return Edit(kind, {i: tb, j: ta})


def _pick(rng: random.Random, candidates: list[Edit]) -> Edit | None:
    return rng.choice(candidates) if candidates else None


# --------------------------------------------------------------------------- operations


def definiteness(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """bron -> bro, huset -> hus, bilarna -> bilar; en bil -> en bilen."""
    cands = []
    for t in doc:
        w, gender = t.text, _morph(t, "Gender")
        if t.pos_ != "NOUN" or not t.is_alpha or len(w) < 4:
            continue
        new = None
        has_det = any(c.dep_ in {"det", "amod"} for c in t.children)
        if _morph(t, "Definite") == "Def":
            if _morph(t, "Number") == "Plur":
                # "symtomen" -> "symtom" is often still grammatical; "de gamla husen" -> "de gamla hus" is not.
                if has_det and w.endswith(("na", "en")):
                    new = w[:-2]
            elif w.endswith(("en", "et")):
                new = w[:-2]
            elif w.endswith(("n", "t")) and w[-2] in VOWELS:
                new = w[:-1]
        elif _morph(t, "Number") == "Sing" and any(c.dep_ == "det" for c in t.children):
            suffix = {"Com": "en", "Neut": "et"}.get(gender)
            if suffix:
                new = w + (suffix[1:] if w[-1] in VOWELS else suffix)
        if new and new != w and _known(new, vocab):
            cands.append(Edit("definiteness", {t.i: new}))
    return _pick(rng, cands)


_GENDER_PAIRS = {
    "en": "ett",
    "ett": "en",
    "den": "det",
    "det": "den",
    "min": "mitt",
    "mitt": "min",
    "din": "ditt",
    "ditt": "din",
    "vår": "vårt",
    "vårt": "vår",
    "någon": "något",
    "något": "någon",
    "ingen": "inget",
    "inget": "ingen",
    "denna": "detta",
    "detta": "denna",
}


def gender(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """en hus, ett bil, den barnet, mitt bil."""
    cands = []
    for t in doc:
        low = t.text.lower()
        if low in _GENDER_PAIRS and t.dep_ in {"det", "nmod:poss"} and t.head.pos_ == "NOUN":
            if _morph(t.head, "Number") == "Plur":
                continue
            cands.append(Edit("gender", {t.i: _match_case(t.text, _GENDER_PAIRS[low])}))
    return _pick(rng, cands)


def adjective_agreement(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """ett stor hus, en stort bil, de gamla -> de gaml... (only real word forms)."""
    cands = []
    for t in doc:
        w = t.text
        if t.pos_ != "ADJ" or not t.is_alpha or len(w) < 3 or _morph(t, "Degree") not in {"Pos", ""}:
            continue
        if w.endswith(("a", "t")):
            options = [w[:-1]]
        elif w.endswith("e"):  # moderne, öde: indeclinable or rare
            continue
        else:
            options = [w + "t", w + "a"]
        for new in options:
            if len(new) >= 3 and _known(new, vocab):
                cands.append(Edit("adjective_agreement", {t.i: new}))
    return _pick(rng, cands)


def v2_word_order(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """Igår gick jag -> Igår jag gick (subject moved before the finite verb)."""
    cands = []
    for sent in doc.sents:
        if sent.text.rstrip().endswith("?"):
            continue
        root = sent.root
        finite = root if _is_finite(root) else next((c for c in root.children if c.dep_ == "aux" and _is_finite(c)), None)
        subj = next((c for c in root.children if c.dep_.startswith("nsubj")), None)
        if finite is None or subj is None or finite.i == sent.start:
            continue
        start, end = subj.left_edge.i, subj.right_edge.i
        if start != finite.i + 1 or end - start > 3:  # subject must directly follow the verb
            continue
        cands.append(Edit("v2_word_order", {finite.i: "", end: f"{doc[end].text} {finite.text}"}))
    return _pick(rng, cands)


_ADVERBS = {"inte", "aldrig", "alltid", "ofta", "också", "redan", "bara", "nog"}


def adverb_placement(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """han kom inte -> han inte kom; att han inte kom -> att han kom inte."""
    cands = []
    for t in doc:
        if t.text.lower() not in _ADVERBS:
            continue
        for j in (t.i - 1, t.i + 1):
            if 0 <= j < len(doc) and _is_finite(doc[j]) and not doc[min(t.i, j)].is_sent_start:
                cands.append(_swap(doc, min(t.i, j), max(t.i, j), "adverb_placement"))
    return _pick(rng, cands)


def verb_form(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """har anställt -> har anställde, han cyklar -> han cykla, ska skriva -> ska skriver.

    Only produces forms that cannot be grammatical in the original slot; finite
    tenses are never swapped for each other because that stays grammatical.
    """
    cands = []
    for t in doc:
        w, form, tense = t.text, _morph(t, "VerbForm"), _morph(t, "Tense")
        if t.pos_ not in {"VERB", "AUX"} or not t.is_alpha or len(w) < 4:
            continue
        options: list[str] = []
        if form == "Sup":
            options = [w[:-2] + "ade"] if w.endswith("at") else [w[:-1] + "de"] if w.endswith("t") else []
        elif form == "Inf" and w.endswith("a"):
            options = [w + "r", w[:-1] + "er"]
        elif form == "Fin" and tense == "Pres" and w.endswith(("ar", "er")):
            options = [w[:-1] if w.endswith("ar") else w[:-2] + "a"]
        elif form == "Fin" and tense == "Past":
            if w.endswith("ade"):
                options = [w[:-3] + "at", w[:-2]]
            elif w.endswith(("de", "te")):
                options = [w[:-2] + "t"]
        cands += [Edit("verb_form", {t.i: _match_case(w, o)}) for o in options if o != w]
    return _pick(rng, cands)


_CASE_PAIRS = {
    "jag": "mig",
    "mig": "jag",
    "du": "dig",
    "dig": "du",
    "han": "honom",
    "honom": "han",
    "hon": "henne",
    "henne": "hon",
    "vi": "oss",
    "oss": "vi",
    "de": "dem",
    "dem": "de",
}
_REFLEXIVE = {"sin": ["hans", "hennes"], "sitt": ["hans", "hennes"], "sina": ["deras"]}


def pronoun(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """De -> Dem, mig -> jag; sålde sitt hus -> sålde deras hus."""
    cands = []
    for t in doc:
        low = t.text.lower()
        if t.pos_ == "PRON" and low in _CASE_PAIRS:
            cands.append(Edit("pronoun_case", {t.i: _match_case(t.text, _CASE_PAIRS[low])}))
        elif low in _REFLEXIVE:
            new = rng.choice(_REFLEXIVE[low])
            cands.append(Edit("reflexive_possessive", {t.i: _match_case(t.text, new)}))
    return _pick(rng, cands)


_PREP_CONFUSIONS = {
    "i": ["på", "till"],
    "på": ["i", "för"],
    "till": ["åt", "på"],
    "för": ["på", "till"],
    "av": ["från", "med"],
    "från": ["av"],
    "om": ["på", "för"],
    "med": ["på", "av"],
    "vid": ["på", "i"],
    "över": ["om", "på"],
    "åt": ["till"],
    "under": ["på"],
}


def preposition(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """bor i Sverige -> bor på Sverige, vänta på -> vänta för."""
    cands = [
        Edit("preposition", {t.i: _match_case(t.text, rng.choice(_PREP_CONFUSIONS[t.text.lower()]))})
        for t in doc
        if t.pos_ == "ADP" and t.text.lower() in _PREP_CONFUSIONS
    ]
    return _pick(rng, cands)


def plural_form(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """bilar -> biler, medarbetare -> medarbetarer, hus -> huser."""
    cands = []
    for t in doc:
        w = t.text
        if t.pos_ != "NOUN" or not t.is_alpha or len(w) < 3:
            continue
        if _morph(t, "Number") != "Plur" or _morph(t, "Definite") != "Ind":
            continue
        swaps = {"ar": ["or", "er"], "or": ["ar", "er"], "er": ["ar", "or"]}
        options = [w[:-2] + s for s in swaps[w[-2:]]] if w[-2:] in swaps else [w + "er", w + "ar"]
        cands.append(Edit("plural_form", {t.i: rng.choice(options)}))
    return _pick(rng, cands)


def compound_split(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """vinterjacka -> vinter jacka, arbetsgivare -> arbets givare (needs a vocabulary)."""
    if not vocab:
        return None
    cands = []
    for t in doc:
        w = t.text
        if t.pos_ != "NOUN" or not t.is_alpha or len(w) < 8:
            continue
        for k in range(3, len(w) - 2):
            left, right = w[:k].lower(), w[k:].lower()
            left_ok = left in vocab or (left.endswith("s") and left[:-1] in vocab)
            if left_ok and right in vocab:
                cands.append(Edit("compound_split", {t.i: f"{w[:k]} {w[k:]}"}))
    return _pick(rng, cands)


_DROPPABLE = {"det", "case", "mark", "aux", "expl", "cop"}


def drop_word(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """det regnar -> regnar, väntar på bussen -> väntar bussen."""
    cands = [Edit("missing_word", {t.i: ""}) for t in doc if t.dep_ in _DROPPABLE and not t.is_punct]
    cands += [Edit("missing_word", {t.i: ""}) for t in doc if t.dep_ == "nsubj" and t.pos_ == "PRON"]
    return _pick(rng, cands)


def word_swap(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """Swap two adjacent words (general scrambled word order)."""
    cands = [
        _swap(doc, t.i, t.i + 1, "word_swap")
        for t in doc[:-1]
        if t.is_alpha and doc[t.i + 1].is_alpha and t.text.lower() != doc[t.i + 1].text.lower()
    ]
    return _pick(rng, cands)


def typo(doc: Doc, rng: random.Random, vocab: frozenset[str]) -> Edit | None:
    """Character-level misspelling: deletion, transposition or stripped diacritic."""
    words = [t for t in doc if t.is_alpha and len(t.text) >= 5 and t.pos_ != "PROPN"]
    if not words:
        return None
    t = rng.choice(words)
    w, k = t.text, rng.randrange(1, len(t.text) - 1)
    strip = str.maketrans("åäöÅÄÖ", "aaoAAO")
    variants = [w[:k] + w[k + 1 :], w[:k] + w[k + 1] + w[k] + w[k + 2 :], w.translate(strip)]
    variants = [v for v in variants if v != w]
    return Edit("typo", {t.i: rng.choice(variants)}) if variants else None


# --------------------------------------------------------------------------- registry and scoring

# name -> (function, sampling weight, severity). Weights roughly follow the error
# mix in the task's example data; severity scales how much an error lowers the score.
OPERATIONS: dict[str, tuple[Operation, float, float]] = {
    "definiteness": (definiteness, 0.14, 1.0),
    "gender": (gender, 0.09, 1.0),
    "adjective_agreement": (adjective_agreement, 0.10, 1.0),
    "v2_word_order": (v2_word_order, 0.12, 1.2),
    "adverb_placement": (adverb_placement, 0.07, 1.0),
    "verb_form": (verb_form, 0.12, 1.0),
    "pronoun": (pronoun, 0.08, 1.0),
    "preposition": (preposition, 0.08, 0.9),
    "plural_form": (plural_form, 0.05, 1.0),
    "compound_split": (compound_split, 0.06, 0.9),
    "drop_word": (drop_word, 0.04, 1.1),
    "word_swap": (word_swap, 0.03, 1.2),
    "typo": (typo, 0.02, 0.7),
}

CLEAN_SCORE = 0.95
# (weighted error count, score) anchor points matching the task's labelling:
# one error ~0.40, two ~0.22, three ~0.12.
_SCORE_CURVE = [(0.0, CLEAN_SCORE), (1.0, 0.40), (2.0, 0.22), (3.0, 0.12), (5.0, 0.03)]


# Edit kinds that are produced by an operation with a different name.
_KIND_TO_OP = {"pronoun_case": "pronoun", "reflexive_possessive": "pronoun", "missing_word": "drop_word"}


def _severity(kind: str) -> float:
    """Severity of an error kind; kinds from other sources (e.g. real learner errors) count as 1."""
    op = OPERATIONS.get(_KIND_TO_OP.get(kind, kind))
    return op[2] if op else 1.0


def score_for(kinds: list[str]) -> float:
    """Map the errors in a text to a target score by piecewise-linear interpolation."""
    w = sum(_severity(k) for k in kinds)
    for (x0, y0), (x1, y1) in pairwise(_SCORE_CURVE):
        if w <= x1:
            return round(y0 + (y1 - y0) * (w - x0) / (x1 - x0), 3)
    return _SCORE_CURVE[-1][1]


def render(doc: Doc, edits: list[Edit]) -> str:
    texts = [t.text for t in doc]
    for e in edits:
        for i, s in e.changes.items():
            texts[i] = s
    out = "".join(s + doc[i].whitespace_ for i, s in enumerate(texts) if s)
    out = " ".join(out.split())  # collapse spaces left by deletions
    for p in (" ,", " .", " !", " ?", " :", " ;"):
        out = out.replace(p, p[1])
    if doc.text[:1].isupper():
        out = out[:1].upper() + out[1:]
    return out


def corrupt(doc: Doc, n_errors: int, rng: random.Random, vocab: frozenset[str] = frozenset()) -> Corruption | None:
    """Apply up to ``n_errors`` non-overlapping errors. Returns None if nothing applied."""
    names = list(OPERATIONS)
    weights = [OPERATIONS[n][1] for n in names]
    edits: list[Edit] = []
    touched: set[int] = set()
    for _ in range(n_errors * 10):
        if len(edits) == n_errors:
            break
        fn = OPERATIONS[rng.choices(names, weights)[0]][0]
        edit = fn(doc, rng, vocab)
        if edit is None:
            continue
        span = {j for i in edit.changes for j in (i - 1, i, i + 1)}  # keep errors apart
        if span & touched:
            continue
        edits.append(edit)
        touched |= set(edit.changes)
    if not edits:
        return None
    text = render(doc, edits)
    return Corruption(text, edits) if text != doc.text.strip() else None
