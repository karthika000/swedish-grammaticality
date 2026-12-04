# Scoring Swedish Grammaticality with a Fine-tuned Encoder and Synthetic Errors

**Karthika — AI Sweden master's thesis selection task**

Code: `https://github.com/karthika000/swedish-grammaticality` ·
Model: `veeravanenikarthika/swedish-grammaticality-modernbert-base` ·
Data: `veeravanenikarthika/swedish-grammaticality-data`

## 1. Approach

I fine-tune a Swedish encoder, `AI-Sweden-Models/ModernBERT-base` (~150M parameters), with a
single output logit; `sigmoid(logit)` is the grammaticality score. The model is trained with
binary cross-entropy against soft targets in [0, 1], so it predicts graded scores directly
and never needs clipping.

*Why this over the alternatives.* Grammaticality depends on local, token-level cues
(a missing suffix, a verb in the wrong position) that mean-pooled frozen embeddings blur;
the starter baseline (frozen ModernBERT-large + SVR) reaches only 0.53 Spearman. Fine-tuning
lets attention focus on these cues. I chose an encoder over a decoder (e.g. GPT-SW3
perplexity or prompting) because one forward pass per text is much faster, which matters for
the speed criterion, and because perplexity conflates rare-but-correct words with errors.
ModernBERT-base rather than -large keeps throughput high; see Experiments for the trade-off.

## 2. Data

There is little labelled Swedish grammaticality data, so most training data is synthetic:

- **Clean text.** 40,000 prose paragraphs from Swedish Wikipedia (articles under 3,000
  characters are skipped to avoid the ~1M bot-generated stubs; lists, tables and headings are
  filtered out), plus the correct sentences of DaLAJ-GED. From each paragraph I take a random
  window of 1–3 sentences so the model sees varied lengths.
- **Synthetic errors.** A rule-based generator (`grammar_scorer/corrupt.py`) uses spaCy's
  Swedish tagger and parser to inject 1–4 errors (5% of copies get 5–8, to imitate badly
  generated text). Its 13 operations cover the error types in the task examples: V2 word order
  (*Igår jag gick*), negation/adverb placement, definiteness (*den gamla bro*), gender
  (*en hus*), adjective agreement, verb forms (*har anställde*), pronoun case (*Dem bodde*),
  reflexive possessives (*sålde deras hus*), prepositions, plural forms, split compounds
  (*vinter jacka*), missing words and typos. Rules are restricted to rewrites that are
  ungrammatical in context, e.g. finite tenses are never swapped and plural definite suffixes
  are only removed inside a determiner phrase. Each clean passage is paired with its corrupted
  copy, giving balanced classes and minimal pairs.
- **Real errors.** The incorrect sentences of DaLAJ-GED (Volodina et al., 2021), written by
  learners of Swedish, each with one error.
- **Starter data.** The 478 labelled examples, upsampled 3×.

*Labels.* Clean text gets 0.95. Corrupted text gets a score from a piecewise-linear curve over
the severity-weighted error count, fitted to the starter data: one error → 0.40, two → 0.22,
three → 0.12. Word-order errors weigh slightly more and typos less. A clean text and its
corrupted copy share a group ID and always land in the same split (97/3 train/validation).
Total: TODO rows.

## 3. Experiments

Evaluation uses Spearman correlation and ROC-AUC on (a) the held-out synthetic validation split
and (b) the 120-example starter test set, which is never trained on. Speed is measured with the
starter `evaluate.py`, which includes model loading.

| Variant | Spearman | ROC-AUC | Notes |
|---|---|---|---|
| Starter baseline (frozen ModernBERT-large + SVR) | 0.528 | 0.783 | from task page |
| Fine-tuned, starter data only | TODO | TODO | overfits quickly |
| + synthetic Wikipedia errors | TODO | TODO | |
| + DaLAJ (final) | TODO | TODO | |
| Final recipe with ModernBERT-large | TODO | TODO | slower, see §4 |

TODO: one or two sentences on what did not work (e.g. a variant that hurt, a learning rate
that diverged, or MSE vs. BCE loss).

Hyperparameters: AdamW, learning rate 3e-5, 6% warm-up then linear decay, batch size 32,
2 epochs, max length 256 tokens, mixed precision, seed 13.

## 4. Results

| Model | Spearman | ROC-AUC | Time (s) | Samples/min | Hardware |
|---|---|---|---|---|---|
| Final (ModernBERT-base) | TODO | TODO | TODO | TODO | TODO (e.g. Colab T4) |

Inference sorts texts by length so each batch is padded only to its own longest text, and runs
in fp16 on GPU. On a 120-text test set, model loading dominates the measured time.

## 5. Limitations

- **Label noise from rules.** Some swaps are grammatical in context, e.g. *på* → *i* can still be
  correct (*på morgonen* / *i morgon*), and removing a definite suffix from a mass noun can give
  a valid sentence (*dricker kaffet* → *dricker kaffe*). The model learns to somewhat distrust
  those cues.
- **Error types not generated** are judged poorly: wrong word choice and collocations
  (*göra ett beslut*), comma and punctuation rules, subjunctive or idiomatic phrasing, and
  incoherent but locally grammatical text. TODO: add 2–3 real examples from your error analysis
  on the starter test set (look for the largest gaps between predicted and gold scores).
- **Domain.** Clean text is mostly encyclopedic, so informal or spoken-style Swedish that is
  correct may be scored lower.
- **Length.** Texts are truncated at 512 tokens in inference (256 in training), so errors late in
  very long texts are missed, and the score does not scale with how many errors there are per word.

## References

- Warner et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder.* arXiv:2412.13663.
- Volodina et al. (2021). *DaLAJ – a dataset for linguistic acceptability judgments for Swedish.* NLP4CALL.
- Berdičevskis et al. (2023). *Superlim: A Swedish Language Understanding Evaluation Benchmark.* EMNLP.
- Honnibal et al. (2020). *spaCy: Industrial-strength Natural Language Processing in Python.*
