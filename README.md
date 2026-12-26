# Restaurant RAG Agent

A chatbot that works like a waiter: it searches the menu by meaning, answers practical questions and takes orders. It uses a Llama model through Groq.

## How it works

```mermaid
flowchart LR
    A[Customer] --> B[Llama model]
    B -- search_menu --> C[(48 dishes)]
    B -- search_faq --> D[(12 answers)]
    B -- place_order --> E[Order file]
    C --> B
    D --> B
    E --> B
    B --> F[Answer]
```

1. **Index.** Each dish and each FAQ answer is one passage. A multilingual embedding model turns it into a vector.
2. **Retrieve.** The question becomes a vector too, and the closest passages are returned. The model decides when to search and what to search for.
3. **Answer.** The model is told to talk only about what the tools returned.

With 60 passages, a NumPy dot product is enough, so there is no vector database.

### Allergens are never left to similarity

Vector search can rank a dish with peanuts first for "no peanuts". Diet, allergens and price are therefore exact filters on the menu data, applied before the ranking. The model still has to pass the allergen to the tool, so it is also told to send the customer to the staff.

## Run it

You need Python 3.10+ and a [Groq](https://console.groq.com) API key.

```bash
pip install -r requirements.txt
cp env.example .env             # then add your key
python -m restaurant_agent
```

The embedding model is downloaded the first time.

## Evaluation

```bash
python evaluate.py
```

This runs 25 questions in English and French and checks whether an expected passage is in the top 4. It compares semantic search with a keyword baseline.

| Search | Questions answered |
|---|---|
| Keyword baseline | 68% |
| Semantic search | not measured yet |

The tests need no key and no download:

```bash
python -m pytest
```

They check that an excluded allergen never appears, that orders are valid, and that a wrong tool call does not stop the chat.

## Limits

- The menu, the prices and the allergens are made up. Do not use them for real food advice.
- The evaluation measures the search only, not the quality of the answers.
- The conversation has not been tested with the live Groq API in this version.

## Background

The first version was an academic project at INSAT in 2025, made by a team of two: a waiter that called tools on a menu of 4 dishes. I rewrote it in December 2026 and added the retrieval, the filters, the evaluation and the tests.
