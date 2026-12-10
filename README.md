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

## Project structure

The code follows the order of the pipeline: `ingest` prepares the document, `retrieval` searches it, and two commands at the top build and measure everything.

```text
src/rag_lab/
├── models.py            shared data shapes (Line, Block, Chunk)
├── ingest/              PDF -> chunks
│   ├── loader.py           PDF -> clean text blocks
│   ├── filters.py          remove contents pages
│   └── chunker.py          blocks -> chunks
├── retrieval/           chunks -> ranked results
│   ├── embedder.py         text -> vectors (the model)
│   ├── vector_index.py     search by meaning
│   ├── keyword_index.py    search by exact words (BM25)
│   ├── hybrid.py           combine both rankings (RRF)
│   ├── reranker.py         reorder the top results with a cross-encoder
│   └── searcher.py         the shared search interface
├── generation/          results -> cited answer
│   ├── env.py              read .env (API keys stay local)
│   ├── llm.py              Gemini, Claude or OpenAI, chosen in .env
│   ├── prompt.py           numbered sources + citation and refusal rules
│   └── answer.py           search, refuse if weak, ask the model
├── build_index.py       command: PDF -> saved index
├── evaluate.py          command: measure Recall@k and MRR
├── evaluate_answers.py  command: measure answers, refusals and citations
└── ask.py               command: ask a question, get a cited answer
```

`tests/` has the same folders. Shared fake pieces for tests are in `tests/fakes.py`.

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

Build an index (about 3–4 minutes on a laptop CPU). Table-of-contents text is
removed by default: blocks with dot leaders (`Phase A . . . . 23`), and whole
pages that are at least half contents lines.

```powershell
.venv\Scripts\python -m rag_lab.build_index data/raw/nasa_se_handbook.pdf data/index/structure
.venv\Scripts\python -m rag_lab.build_index data/raw/nasa_se_handbook.pdf data/index/fixed --strategy fixed
```

Add `--keep-contents` to build the baseline without this filter, and
`--min-words 0` to keep small chunks unmerged.

## Evaluation

[`data/eval/questions.jsonl`](data/eval/questions.jsonl) holds 36 questions with
the PDF pages that answer them, and 5 questions the handbook cannot answer. A
search result counts as a hit if its chunk covers one of the answer pages, so
both chunking strategies are judged on the same questions.

- **Recall@k:** share of questions with a hit in the top k results.
- **MRR@k:** average of 1 / rank of the first hit, so a hit at rank 1 scores
  1.0 and a hit at rank 2 scores 0.5.

Build the indexes, then run:

```powershell
.venv\Scripts\python -m rag_lab.evaluate data/eval/questions.jsonl data/index/fixed data/index/structure --k 5
```

## Results

Baseline with `bge-small-en-v1.5`, chunks of up to 300 words:

| | Fixed size | Structure-aware |
|---|---|---|
| Recall@1 | 42% | 56% |
| Recall@5 | 81% | 89% |
| Recall@10 | 89% | 97% |
| MRR@5 | 0.56 | 0.69 |
| Best score, questions with an answer | 0.760 | 0.774 |
| Best score, questions without one | 0.596 | 0.634 |

What the results show:

- Structure-aware chunks rank the answer higher at every k.
- Contents-page chunks displace real answers. For "When is the hardware built
  after the detailed design?" (Phase C), the top structure-aware results were
  contents lines.
- Questions with no answer still reach scores around 0.6, so a simple score
  cutoff will not reliably tell when to say "I don't know".

### Removing contents pages

The filter removed 38 blocks from PDF pages 3–7 (no dot leaders appear
elsewhere in the handbook).

| | Fixed | Fixed, no contents | Structure | Structure, no contents |
|---|---|---|---|---|
| Recall@1 | 42% | 47% | 56% | 58% |
| Recall@5 | 81% | 83% | 89% | 89% |
| Recall@10 | 89% | 92% | 97% | 97% |
| MRR@5 | 0.56 | 0.61 | 0.69 | 0.71 |

The change is small, within one or two questions, so it is a cleanup rather
than a proven gain. The Phase C question shows why: its answer moved from rank
9 to rank 7 but is still missed at k=5. The answer says "fabricate, code" while
the question says "built, coded", and a three-word chunk (`3.0 System
Description`) still scores higher. Removing contents fixed one of three causes.

### Merging small chunks

Structure-aware chunking left 24% of chunks under 50 words, some only a heading.
Chunks under 50 words are now joined to a neighbour: a chunk that starts with a
heading goes in front of the next chunk (so `3.0 System Description` becomes
context for `3.1 ...`), and any other small chunk joins the previous chunk of
its section. The 50-word threshold was chosen before measuring, so it is not
tuned to these questions.

| | Structure, no contents | + merged small chunks |
|---|---|---|
| Chunks | 698 | 566 |
| Median words | 192 | 234 |
| Chunks under 50 words | 24% | 0% |
| Recall@1 | 58% | 56% |
| Recall@5 | 89% | 92% |
| Recall@10 | 97% | 97% |
| MRR@5 | 0.71 | 0.70 |
| Best score, questions with an answer | 0.772 | 0.772 |
| Best score, questions without one | 0.636 | 0.605 |

Retrieval did not clearly change: one question was gained at k=5 and one lost
at k=1. The useful effect is on questions the handbook cannot answer. Their best
matches were often tiny chunks: "How much does a Falcon 9 launch cost?" matched
a 4-word chunk at 0.675, and after merging its best match scores 0.581. The gap
between answerable and unanswerable questions grew from 0.136 to 0.167, which
should help when deciding to answer "I don't know". It also means 19% fewer
chunks to embed and store. Merging is on by default (`--min-words 50`).

### Hybrid search

Keyword search uses BM25, written from scratch (`k1 = 1.5`, `b = 0.75`). Hybrid
search takes the top 50 results of vector and keyword search and combines them
with Reciprocal Rank Fusion (`rrf_k = 60`): each chunk scores
`1 / (60 + rank)` in each list, so ranks are combined, not the two searches'
incompatible scores. All settings are the common defaults, fixed before
measuring.

```powershell
.venv\Scripts\python -m rag_lab.evaluate data/eval/questions.jsonl data/index/structure-merged --modes vector keyword hybrid
```

On the structure-aware index with merged small chunks:

| | Vector | Keyword (BM25) | Hybrid |
|---|---|---|---|
| Recall@1 | 56% | 47% | 64% |
| Recall@5 | 92% | 61% | 89% |
| Recall@10 | 97% | 89% | 94% |
| MRR@5 | 0.70 | 0.53 | 0.75 |

Hybrid search puts the answer first more often (3 more questions at k=1) but
finds slightly fewer answers deeper in the list (1 fewer at k=5 and k=10). With
36 questions these are small differences, so neither mode is a clear winner.

What the individual questions show:

- **Exact words help.** "When is the hardware actually built and the software
  coded after the detailed design?" was missed by vector search (rank 7).
  Keyword search matched "hardware", "software" and "detailed design" (rank 2),
  and hybrid search ranked it 3rd.
- **Abbreviations were not a problem here.** "What is a KDP?" was rank 1 with
  vector search but rank 6 with keyword search: "KDP" appears in 14 chunks, and
  an acronym list ranked highest.
- **Fusion rewards agreement on the same chunk.** For "How can a project get
  relief from systems engineering requirements?", vector search ranked an
  answer 2nd and keyword search ranked one 1st, but they were different chunks
  of the same page. Neither got credit from both lists, and hybrid search
  ranked the answer 9th.

Limitations of this evaluation:

- 36 questions is small: one question changes recall by about 3 points, so
  differences of a few points are not meaningful.
- The questions and answer pages were written by the author of the system,
  after reading the pages, so their wording may be closer to the text than real
  users' questions.
- After the first run, the misses of both strategies were reviewed and 6
  questions got additional pages that also answer them. The same labels are
  used for both strategies.
- A page-level hit does not prove that the chunk contains the answer, and a
  chunk spanning two pages has two chances to match.

### Reranking

Embeddings compare a question and a chunk as two separate vectors. A
cross-encoder reads the question and one chunk together and scores how well the
chunk answers it, which is more accurate but slower. So it only reorders the
top 20 results of hybrid search instead of scoring all 566 chunks:

```text
question -> hybrid search -> top 20 -> cross-encoder scores each pair -> top k
```

Model: `Xenova/ms-marco-MiniLM-L-6-v2` (about 80 MB, Apache-2.0, runs on the CPU).
The number of candidates (20) was chosen before measuring and not tuned.

```powershell
python -m rag_lab.evaluate data/eval/questions.jsonl data/index/structure-merged --modes vector hybrid rerank
```

| | Vector | Hybrid | Hybrid + rerank |
|---|---|---|---|
| Recall@1 | 56% | 64% | **83%** |
| Recall@5 | 92% | 89% | **94%** |
| Recall@10 | 97% | 94% | 97% |
| MRR@5 | 0.70 | 0.75 | **0.87** |

What this shows:

- **The gain is in the ranking, not in finding more.** Recall@10 did not change
  (97%), but the right page moved up: Recall@1 went from 64% to 83%, which is
  7 of the 36 questions.
- **The reranker also separates unanswerable questions more clearly.** The mean
  top score is 4.6 for questions with an answer and -7.9 for the 5 without.
  Vector search gave 0.77 and 0.61. This suggests a refusal threshold could work,
  but it has not been tested yet.
- **Two questions are still missed at k=5** (q18, q31). The reranker can only
  reorder what hybrid search found, so a page missing from the top 20 stays missing.

Limits: only one reranker was tried, the evaluation has the same limitations as
above, and the extra time per question was not measured.

### Answer generation

```text
question -> hybrid + rerank -> top 5 chunks -> prompt -> LLM -> answer with [1] [2] citations
                                   |
                  best score too low -> refuse, no LLM call
```

- The prompt gives the model numbered sources with their pages and tells it to
  use only those sources, cite each claim, and reply with a fixed sentence when
  the answer is not there. Source text is marked as untrusted, so instructions
  inside the document are ignored.
- Two refusal layers: a score threshold before the model, and the model's own
  "not found" reply.
- Citations are checked automatically: a number that matches no source is reported.
- The provider is chosen in `.env` (Gemini, Claude or OpenAI), so the code does
  not change when the provider does. Copy `.env.example` to `.env`, fill in one
  key, and install that provider's package (`pip install -e ".[gemini]"`).

```powershell
python -m rag_lab.ask "What is a KDP?" data/index/structure-merged
python -m rag_lab.evaluate_answers data/eval/questions.jsonl data/index/structure-merged data/results/answers-gemini.jsonl
```

Measured on the 41 evaluation questions with `gemini-3.5-flash-lite`, top 5 sources
from hybrid search + reranking, **no score threshold** (so only the model's own
refusal was tested). Every answer is saved in `data/results/answers-gemini.jsonl`.

| Check | Result |
|---|---|
| Unanswerable questions refused (5) | **5 of 5** |
| Answerable questions wrongly refused (36) | **0 of 36** |
| Answers with a citation matching no source | 0 of 36 |
| Answers with no citation at all | 0 of 36 |
| Right page among the sources | 34 of 36 (misses: q18, q31) |

- **Retrieval limits the answer.** For q18 and q31 the right page was not among
  the sources, so the model answered from other pages of the handbook. The
  answers look reasonable and their citations are valid, but they do not come
  from the page the question was written for.
- **The scores separate the two groups here.** The lowest top rerank score of an
  answerable question is -0.4, the highest of an unanswerable one is -5.2, so a
  threshold between them would refuse the 5 without an LLM call. It is not the
  default: the model already refused all 5, and 5 examples are too few to trust a
  threshold chosen on the same questions.
- **Answer correctness is not scored automatically.** Citations only prove that
  an answer points at a real source, not that it is right. Answers are saved so
  they can be read and checked against the cited pages; an LLM judge was not used
  because it would add another unverified layer.
- One model and one run: results can change with the model or its version.

## Roadmap

- [x] Load paragraph text from the PDF
- [ ] Extract headings, lists and tables
- [x] Build fixed-size and structure-aware chunking
- [x] Build vector search from scratch
- [x] Run search on the handbook with a real embedding model
- [x] Create an evaluation set and record a baseline
- [x] Compare chunking strategies on retrieval quality
- [x] Remove contents-page chunks and measure the change
- [x] Merge very small chunks and measure the change
- [x] Add hybrid search (BM25 + vector) and measure the change
- [x] Add reranking and measure the change
- [x] Generate answers with citations and refusals
- [ ] Move vector search to pgvector
- [ ] Serve through an API with Docker
