# Scoring Swedish Grammaticality with a Fine-tuned Encoder and Synthetic Errors

**Karthika — AI Sweden master's thesis selection task**

Code: <https://github.com/karthika000/swedish-grammaticality> ·
Model: [veeravanenikarthika/swedish-grammaticality-modernbert-base](https://huggingface.co/veeravanenikarthika/swedish-grammaticality-modernbert-base) ·
Data: [veeravanenikarthika/swedish-grammaticality-data](https://huggingface.co/datasets/veeravanenikarthika/swedish-grammaticality-data)

## 1. Approach

I fine-tune a Swedish encoder, `AI-Sweden-Models/ModernBERT-base` (~150M parameters), with a
single output logit; `sigmoid(logit)` is the grammaticality score. Training minimises binary
cross-entropy against soft targets in [0, 1], so the model predicts graded scores directly and
never needs clipping.

*Why this over the alternatives.* Grammaticality depends on local, token-level cues (a missing
suffix, a verb in the wrong position) that mean-pooled frozen embeddings blur; the starter
baseline (frozen ModernBERT-large + SVR) reaches 0.53 Spearman. Fine-tuning lets the model attend
to these cues. I chose an encoder over a decoder (GPT-SW3 perplexity or prompting) because one
forward pass per text is much faster, which matters for the speed criterion, and because
perplexity confuses rare-but-correct words with errors. The base size keeps throughput high.

## 2. Data

Labelled Swedish grammaticality data is scarce, so most training data is synthetic:

- **Clean text.** 5,000 prose paragraphs from Swedish Wikipedia (articles under 3,000 characters
  are skipped to avoid bot-generated stubs; lists, tables and headings are filtered out), plus the
  correct sentences of DaLAJ-GED. From each paragraph I take a random window of 1–3 sentences so the
  model sees varied lengths.
- **Synthetic errors.** A rule-based generator (`grammar_scorer/corrupt.py`) uses spaCy's Swedish
  tagger and parser to inject 1–4 errors per copy (5% get 5–8, imitating badly generated text). Its
  13 operations cover the error types in the task examples: V2 word order (*Igår jag gick*),
  negation/adverb placement, definiteness (*den gamla bro*), gender (*en hus*), adjective agreement,
  verb forms (*har anställde*), pronoun case (*Dem bodde*), reflexive possessives (*sålde deras
  hus*), prepositions, plurals, split compounds (*vinter jacka*), missing words and typos. Rules only
  make rewrites that are ungrammatical in context: finite tenses are never swapped for each other,
  and plural definite suffixes are only removed inside a determiner phrase. Each clean passage is
  paired with its corrupted copy, giving balanced classes and minimal pairs.
- **Real errors.** The incorrect sentences of DaLAJ-GED (Volodina et al., 2021), written by learners
  of Swedish, one error each.
- **Starter data.** The 478 labelled examples, upsampled 3×.

*Labels.* Clean text gets 0.95. Corrupted text gets a score from a piecewise-linear curve over the
severity-weighted error count, fitted to the starter data: one error → 0.40, two → 0.22, three →
0.12. A clean text and its corrupted copy share a group ID and always land in the same split
(97/3 train/validation). The build is deterministic given the seed (verified byte-for-byte).
The final set has 61,554 training and 1,891 validation rows (23,155 good, 40,290 poor), built
from 22,444 clean passages; 18,018 poor rows are real DaLAJ learner errors and the rest synthetic
(most frequent: verb form, preposition, definiteness, missing word).

## 3. Experiments

I evaluate with Spearman correlation and ROC-AUC on the held-out synthetic validation split and on
the 120-example starter test set, which is never trained on. Speed is measured with the starter
`evaluate.py`, which times the whole run including model loading. Before training on GPU, I
verified the full pipeline end to end on CPU with a tiny randomly initialised ModernBERT, and unit
tests cover each error operation and the `predict.py` interface.

Hyperparameters: AdamW, learning rate 3e-5, 6% warm-up then linear decay, batch size 32, 1 epoch
(1,924 steps), max length 256 tokens, bf16 mixed precision, seed 13. Training took about 27 minutes
on one NVIDIA T4 on Kaggle.

| Checkpoint | Val Spearman | Val ROC-AUC | Starter-test Spearman | Starter-test ROC-AUC |
|---|---|---|---|---|
| Step 1,000 (half epoch) | 0.785 | 0.921 | 0.774 | 0.927 |
| Step 1,924 (final) | 0.817 | 0.945 | 0.825 | 0.953 |

Scores were still rising at the end of the epoch, so more data or a second epoch would likely help.

*What did not work / constraints.* The first version of the error generator removed plural
definite suffixes everywhere, but *symtomen → symtom* is usually still grammatical, which would
create mislabelled "poor" examples; I restricted it to determiner phrases and added a vocabulary
check to reject malformed stems (*vädret → vädr*). On Kaggle, the pinned PyTorch version conflicted
with the preinstalled torchvision/torchaudio, which I removed. Because of the time budget I trained
a single configuration on a reduced corpus (5,000 instead of 40,000 paragraphs, one epoch); ablations
over data sources and model size (ModernBERT-large) are the obvious next step.

## 4. Results

Starter test set (120 examples), measured with `evaluate.py`:

| Model | Spearman | ROC-AUC | Time (s) | Samples/min | Hardware |
|---|---|---|---|---|---|
| Starter baseline (frozen ModernBERT-large + SVR) | 0.528 | 0.783 | 10.1 | 714 | laptop CPU |
| This model (fine-tuned ModernBERT-base) | 0.825 | 0.953 | 7.7 | 934 | Kaggle, NVIDIA T4 |

Inference sorts texts by length so each batch is padded only to its own longest text, and runs in
fp16 on GPU. On a 120-text test set, model loading dominates the measured time, and the baseline
was timed on a laptop CPU, so the speed numbers are not directly comparable.

## 5. Limitations

- **Label noise from rules.** Some rewrites can still be grammatical: *på* → *i* is sometimes valid,
  and removing the definite suffix from a mass noun can give a correct sentence (*dricker kaffet* →
  *dricker kaffe*). These cues are therefore partly mislabelled in training.
- **Error types not generated** are likely judged too leniently: wrong word choice and collocations
  (*göra ett beslut* for *fatta ett beslut*), comma rules, and text that is locally grammatical but
  incoherent, like the task's first example.
- **Domain.** Clean text is mostly encyclopedic, so correct informal Swedish may score lower.
- **Length.** Texts are truncated at 512 tokens in inference (256 in training), so errors late in
  very long texts are missed, and the score does not account for error density in long texts.

## References

1. Warner, B. et al. (2024). *Smarter, Better, Faster, Longer: A Modern Bidirectional Encoder for Fast, Memory Efficient, and Long Context Finetuning and Inference* (ModernBERT). arXiv:2412.13663. <https://arxiv.org/abs/2412.13663>
2. Volodina, E., Mohammed, Y. A., Klezl, J. (2021). *DaLAJ – a dataset for linguistic acceptability judgments for Swedish.* Proceedings of the 10th Workshop on NLP for Computer Assisted Language Learning (NLP4CALL), pp. 28–37. <https://aclanthology.org/2021.nlp4call-1.3/>
3. Berdicevskis, A. et al. (2023). *Superlim: A Swedish Language Understanding Evaluation Benchmark.* EMNLP 2023, pp. 8137–8153. <https://doi.org/10.18653/v1/2023.emnlp-main.506>
4. Honnibal, M., Montani, I., Van Landeghem, S., Boyd, A. (2020). *spaCy: Industrial-strength Natural Language Processing in Python.* <https://doi.org/10.5281/zenodo.1212303>

**Resources used**

- Base model: AI-Sweden-Models/ModernBERT-base — <https://huggingface.co/AI-Sweden-Models/ModernBERT-base>
- DaLAJ-GED-SuperLim 2.0 data — <https://huggingface.co/datasets/sbx/superlim-2>
- Swedish Wikipedia dump (20231101.sv) — <https://huggingface.co/datasets/wikimedia/wikipedia>
- spaCy Swedish pipeline sv_core_news_sm — <https://spacy.io/models/sv>
- Task starter code and data — <https://github.com/nicher92/swedish_correctness_classifier>
