# rag-eval-lab

A question-answering system over SEC 10-K filings, built to measure how each
RAG design choice affects answer quality.

> **Status:** In progress. Step 1: problem definition and project setup.

## Problem

Companies, institutions and governments publish long documents. Someone new to
them spends a lot of time and manual effort to find one specific answer. RAG can
shorten that search, but its answers cannot be trusted blindly. On an important
question, saying "I don't have the answer" is better than misleading the user.

This project uses SEC 10-K filings as the test case because they are long,
public, full of tables, and their answers can be verified.

## Why RAG?

- **Updating:** when documents change, they can be re-indexed without
  retraining the model.
- **Traceability:** answers can cite the passages they were based on.
- **Cost and focus:** sending a few relevant passages uses fewer tokens than
  sending every filing with every question.

RAG does not guarantee correct answers. Retrieval can miss the right passage,
and the model can misread a passage it was given.

## What will be measured

| Part | Question | Planned metrics |
|---|---|---|
| Retrieval | Did we find the right passage? | Recall@k, MRR |
| Generation | Is the answer correct and supported? | Correctness, faithfulness |
| Refusal | Does it decline when there is no answer? | Refusal accuracy |
| Operations | Is it practical to run? | Latency, cost per question |

## Roadmap

- [ ] Load and clean documents
- [ ] Compare chunking strategies
- [ ] Build vector search from scratch, then move to pgvector
- [ ] Create an evaluation set and record a baseline
- [ ] Add hybrid search and reranking, and measure the change
- [ ] Generate answers with citations and refusals
- [ ] Serve through an API with Docker

## Results

No results yet. They will be added after the baseline is measured.
