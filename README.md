# From USR chunks to fluent English

A small, reproducible experiment: can a **small open model**, fine-tuned on a free GPU, turn English chunks derived from a Hindi meaning representation into fluent English sentences?

## Background

[Universal Semantic Representation (USR)](https://github.com/SV-Hymavathi/usr-hindi-english-corpus) encodes the meaning of a Hindi sentence with Pāṇinian kāraka relations. The rule-based *usr2chunk* generator turns each USR into English chunks in source order, for example:

```
[moksha]_SUBJ [by visit of saptapuris] [gets]_ACTIVE
→ Moksha is attained by visiting the Saptapuris!
```

The chunks fix the content. This project fine-tunes a sequence-to-sequence model (`google/flan-t5-base`, 250M parameters) only to **order and smooth** them into a sentence.

## Data

The USR Hindi–English corpus (2,071 units; tourism, health and geography), read directly from its public repository, with the corpus's own splits: 1,590 train, 177 dev, 304 test. DOI: [10.5281/zenodo.23559461](https://doi.org/10.5281/zenodo.23559461). Licence: CC BY-NC-SA 4.0.

## Systems compared

| System | What it does |
|---|---|
| Rule-only | Chunk words in chunk order, brackets and labels removed |
| Zero-shot | flan-t5-base with an instruction, no training |
| Fine-tuned | flan-t5-base fine-tuned for 8 epochs on the training chunks and references |

Metrics: chrF++ and BLEU (sacreBLEU), per domain, and a paired bootstrap test (1,000 resamples).

## Run it

Open `run_in_colab.ipynb` in [Google Colab](https://colab.research.google.com) (File → Open notebook → GitHub → paste this repository's URL), choose a **T4 GPU**, and run the cells. Or locally:

```bash
pip install -r requirements.txt
python src/train.py --model google/flan-t5-base --epochs 8 --out outputs
python src/report.py outputs/test_outputs.jsonl
```

## Results (test set, 304 units)

| System | chrF++ | BLEU |
|---|---|---|
| Rule-only | 47.6 | 14.2 |
| Zero-shot flan-t5-base | *to be filled after the run* | |
| Fine-tuned flan-t5-base | *to be filled after the run* | |

## Repository

```
src/data.py      load corpus and splits; rule-only baseline
src/train.py     fine-tuning and generation
src/evaluate.py  chrF++, BLEU, per-domain scores, paired bootstrap
src/report.py    results table and examples
run_in_colab.ipynb
```

## Author

Veera Hymavathi Sirisipalli, IIT (BHU), Varanasi. [Website](https://sv-hymavathi.github.io) · [ORCID](https://orcid.org/0009-0008-2493-2538)

Code licence: MIT.
