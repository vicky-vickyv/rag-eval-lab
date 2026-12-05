# rag-eval-lab

A question-answering system over the NASA Systems Engineering Handbook, built
to measure how each RAG design choice affects answer quality.

> **Status:** In progress. Step 2: loading text from the PDF.

## Problem

Companies, institutions and governments publish long documents. Someone new to
them spends a lot of time and manual effort to find one specific answer. RAG can
shorten that search, but its answers cannot be trusted blindly. On an important
question, saying "I don't have the answer" is better than misleading the user.

This project uses the [NASA Systems Engineering Handbook](https://ntrs.nasa.gov/citations/20170001761)
(SP-2016-6105 Rev 2) as the test case. It is long, public, and mixes paragraphs,
lists, tables and diagrams, sometimes in different layouts on the same page.

## Why RAG?

- **Updating:** when documents change, they can be re-indexed without
  retraining the model.
- **Traceability:** answers can cite the passages they were based on.
- **Cost and focus:** sending a few relevant passages uses fewer tokens than
  sending the whole handbook with every question.

RAG does not guarantee correct answers. Retrieval can miss the right passage,
and the model can misread a passage it was given.

## What will be measured

| Part | Question | Planned metrics |
|---|---|---|
| Retrieval | Did we find the right passage? | Recall@k, MRR |
| Generation | Is the answer correct and supported? | Correctness, faithfulness |
| Refusal | Does it decline when there is no answer? | Refusal accuracy |
| Operations | Is it practical to run? | Latency, cost per question |

## Setup

Requires Python 3.12. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

Download the [handbook PDF](https://www.nasa.gov/sites/default/files/atoms/files/nasa_systems_engineering_handbook_0.pdf)
to `data/raw/nasa_se_handbook.pdf`. The PDF is not stored in this repository.

## PDF loading

The loader uses word positions to remove repeated headers, read columns in
order, and rejoin words split across lines. Each block keeps its PDF page and
its printed page for citations.

Known limitations:

- Tables, lists and figure labels are extracted as plain text.
- Text boxes inside a column can be mixed into the surrounding text.
- A header that appears on fewer than three nearby pages is kept.
- A split word found nowhere else in the document keeps its line-end hyphen.

## Chunking

Two strategies are implemented, to be compared on retrieval quality:

- **Fixed size:** 300 words with a 50-word overlap.
- **Structure-aware:** whole paragraphs up to 300 words, a new chunk at every
  numbered heading, and the section title added to chunks that lack it.

On the handbook (119,077 words):

| | Fixed size | Structure-aware |
|---|---|---|
| Chunks | 477 | 729 |
| Median words | 300 | 184 |
| Chunks mixing two sections | 210 (44%) | 0 of the detected sections |
| Chunks under 50 words | 0% | 25% |

Known limitations: table-of-contents lines are detected as headings, many
headings are joined to their paragraph so only the section number is kept, and
chunks with an added title can slightly exceed 300 words.

## Vector search

Search is built with plain NumPy: each vector is scaled to length 1, so one
matrix product gives the cosine similarity between the question and every
chunk. The index saves its vectors with the name of the model that made them,
and refuses questions embedded with a different model.

The default model is `BAAI/bge-small-en-v1.5`, run locally with `fastembed`:

```powershell
.venv\Scripts\python -m pip install -e ".[embed]"
```

## Roadmap

- [x] Load paragraph text from the PDF
- [ ] Extract headings, lists and tables
- [x] Build fixed-size and structure-aware chunking
- [ ] Compare chunking strategies on retrieval quality
- [x] Build vector search from scratch
- [ ] Run search on the handbook with a real embedding model
- [ ] Move vector search to pgvector
- [ ] Create an evaluation set and record a baseline
- [ ] Add hybrid search and reranking, and measure the change
- [ ] Generate answers with citations and refusals
- [ ] Serve through an API with Docker

## Results

No results yet. They will be added after the baseline is measured.
