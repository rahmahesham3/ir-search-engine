# Academic Search Engine (IR course project)

A search engine over **397 English Wikipedia articles** about computer science, physics and related topics. It has three retrieval engines and an evaluation harness that measures how well each one works.

Built for the Information Retrieval course. It started as a tkinter desktop app and was rebuilt as a Streamlit web app.

**Try it live:** https://rahma-ir-search-engine.streamlit.app/

## The three engines

| engine | how it ranks |
|---|---|
| Keyword (TF-IDF + cosine) | `tf * idf` weight per word, cosine similarity between the query vector and each document vector. Optional phrase bonus and WordNet synonym expansion. |
| Semantic (LSA) | the TF-IDF matrix compressed with SVD to about 120 topics per document, cosine similarity in that smaller space |
| Hybrid | `w * keyword + (1 - w) * semantic`, both score lists min-max normalized to 0..1; the sidebar slider sets `w` |

## Measured results

24 test queries, k = 10, on the 397-document index:

| engine | Precision@10 | Recall@10 | MAP@10 | nDCG@10 |
|---|---|---|---|---|
| Keyword (TF-IDF) | 0.212 | 0.650 | 0.569 | 0.667 |
| Semantic (LSA) | 0.267 | 0.772 | 0.621 | 0.721 |
| **Hybrid (w = 0.2)** | **0.271** | **0.786** | **0.659** | **0.752** |

Hybrid wins on every metric. WordNet synonym expansion and `log(tf)` both made results worse, so both are off by default.

## How to run

```bash
cd ir_search_app
pip install -r requirements.txt
streamlit run app.py
```

The inverted index (SQLite, about 30 MB) ships in this repo as `3-academic_index.zip` at the root (GitHub's web upload limit is 25 MB, so it stays zipped). On the first run `app.py` finds the zip and unpacks it where you run the app, then builds the semantic index (`semantic_index.npz`) automatically; each takes under a minute. To rebuild the index from scratch instead, run `original_tkinter/ENGIN.ipynb`.

## Folder layout

```
ir_search_app/          Streamlit app (current version)
  app.py                the page: layout and widgets only
  search_engine.py      the three engines + the LSA builder
  evaluation.py         Precision@k, Recall@k, MAP@k, nDCG@k
  build_semantic_index.py
  test_queries.json     24 test queries and their relevant documents
  requirements.txt
  README.md             full write-up: design, results, discussion notes
3-academic_index.zip    the inverted index, zipped; app.py unpacks it on first run
original_tkinter/       the first version
  search_gui.py         the tkinter app (TF-IDF only)
  ENGIN.ipynb           the crawler and the index builder
```

The corpus was crawled from English Wikipedia, starting from pages such as Computer science, Algorithm and Artificial intelligence.
