# Academic Search Engine — Streamlit version

A rebuild of our tkinter search app for the Information Retrieval course.

The old version had one engine (TF-IDF) and a desktop window. This version keeps
the same index (`academic_index.db` from `ENGIN.ipynb`) and adds:

* a Streamlit web page instead of tkinter, in English
* **semantic search** (LSA) next to the old keyword search
* **hybrid search** that mixes the two
* **evaluation** with Precision, Recall, MAP and nDCG
* a **"Why this result?"** panel and a **compare** tab, so you can see *why*
  a document came first and *how much* each engine helped

---

## 1. How to run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put `academic_index.db` in the same folder as `app.py` (that is the default), or
type its full path in the sidebar, or upload it there.

The first time, click **"Build semantic index now"** in the sidebar. It takes
about 3 seconds on our index and saves a file called `semantic_index.npz`. You
only do it again if you rebuild the index with `ENGIN.ipynb`.

Optional: if `crawled_docs/` is next to `app.py`, every result gets a
"Read the full text" box. Without the folder everything still works, you just
see the snippet only.

---

## 2. The files

| file | what it does |
|---|---|
| `app.py` | the Streamlit page (only drawing, no search logic) |
| `search_engine.py` | the three engines + the LSA builder |
| `evaluation.py` | Precision@k, Recall@k, MAP@k, nDCG@k |
| `build_semantic_index.py` | builds `semantic_index.npz` from the command line |
| `test_queries.json` | the test queries and what counts as relevant |
| `requirements.txt` | what to install |

Our old `search_gui.py` is not touched. It still works the same way.

---

## 3. The three engines, in plain words

### Keyword search (TF-IDF + cosine)

Every document becomes a list of numbers: one number per word, equal to
`tf * idf`. `tf` is how often the word appears in the document, `idf` is how
rare the word is in the whole collection. Rare words get big weights because
they say more about the topic.

The query becomes a vector the same way. We then measure the angle between the
query vector and each document vector (cosine similarity): 1.0 means "same
direction", 0 means "nothing in common".

Two extra things from the old version are still there, both optional:

* **phrase bonus** — if two query words appear next to each other in the
  document (we check the stored word positions), the score is multiplied by 1.5
* **WordNet synonyms** — add a synonym of every query word with half weight

### Semantic search (LSA)

We take the whole TF-IDF matrix (documents × words) and compress it with SVD
into about 120 numbers per document. Those 120 numbers are "topics", not words.
A document about encryption and a query about *keeping secrets safe* end up
close together even though they share almost no words.

Cosine similarity works the same way in this smaller space.

### Hybrid search

TF-IDF scores and LSA scores are on different scales, so we first squash each
list into 0..1 (min-max). Then:

```
hybrid score = w * keyword score + (1 - w) * semantic score
```

The sidebar slider sets `w`. With `w = 0` you get pure semantic, with `w = 1`
pure keyword.

---

## 4. What we measured

24 test queries, k = 10, on our own index (397 documents):

| engine | Precision@10 | Recall@10 | MAP@10 | nDCG@10 |
|---|---|---|---|---|
| Keyword (TF-IDF) | 0.212 | 0.650 | 0.569 | 0.667 |
| Semantic (LSA) | 0.267 | 0.772 | 0.621 | 0.721 |
| **Hybrid (w = 0.2)** | **0.271** | **0.786** | **0.659** | **0.752** |

Things we learned by measuring instead of guessing:

* Semantic search is much better at *topic* queries ("keeping secrets safe"
  finds Encryption, Digital signature, Cryptographic hash function).
  Keyword search is better when the query is an exact name.
* Mixing the two was the best of both: hybrid wins on every metric.
* **WordNet synonyms made it worse** (MAP 0.57 → 0.54). WordNet's second
  meanings are often nonsense for a query ("cat" also means "guy"). We kept the
  option but it is off by default.
* Compressing with `log(tf)` instead of plain `tf` also made it worse, so we
  kept `tf`.
* The crawler saved some pages twice (`/wiki/Epistemology` and
  `/wiki/Epistemologist`, or a page and its redirect). The app now keeps only
  the best copy, otherwise the top 10 is full of twins.

---

## 5. What semantic search can and cannot do

LSA finds documents about the same **topic**. It does not know that "cat" and
"kitten" mean the same thing unless the two words appear in similar documents in
our collection.

So if you want the "cat finds kitten" demo, either:

* the collection must contain text about both cats and kittens (ours does not,
  it is computer science and physics), or
* turn on the WordNet synonyms box, which adds real synonyms with half weight
  (`car` → `auto`, `doctor` → `physician`).

Real semantic search that always knows cat = kitten needs a pre-trained
embedding model (word2vec, GloVe, sentence-transformers). That is a bigger
download and a slower build, and it needs the full text of every page from
`crawled_docs/`. It is a good "future work" paragraph in the report.

---

## 6. How to change the test set

Open `test_queries.json`. Every entry looks like this:

```json
{
  "query": "keeping secrets safe",
  "relevant_titles": ["cryptography", "encryption", "digital signature"]
}
```

A document counts as relevant when its title contains one of those phrases
(case does not matter). If you prefer to label by hand, use document ids:

```json
{ "query": "keeping secrets safe", "relevant_doc_ids": [37, 118, 204] }
```

Unjudged documents count as not relevant, which is why Precision@10 looks low.
That is normal for this kind of automatic judgement, and it is worth saying in
the report.

---

## 7. Questions you may get in the discussion

**Why lemmatize instead of stem?** Lemmatizing with WordNet turns "running" into
"run" and keeps real words, so the index is readable. Stemming (Porter) is
faster but produces stems like "runni".

**Why tf * idf and not just tf?** A word like "the" appears everywhere and says
nothing. IDF gives it almost no weight, so rare topic words decide the ranking.

**Why cosine and not Euclidean distance?** Cosine ignores document length. A
long page about quantum mechanics should still be a good match for the query
"quantum mechanics".

**Why SVD?** It finds the directions where the words vary together, which is
where the topics live. It also removes noise and lets two documents match even
when they use different words.

**Why MAP and not just Precision?** Precision@10 only looks at the first ten.
MAP also cares *where* the relevant documents are: one at rank 1 is worth more
than one at rank 9.

**Why nDCG too?** It is the same idea as MAP but normalized, so it stays between
0 and 1 even when a query has many relevant documents.

**Why did the synonym expansion hurt?** Because WordNet is a dictionary of
*all* meanings. "Cat" also means "guy", "computed tomography" and a plant. We
only take the first meaning now, but it still adds noise on a small collection.

**Why is the first search slow?** It was WordNet loading its database. The app
now loads it when it starts, so searches take milliseconds.

---

## 8. Ideas if you have time

* Add more seed URLs to `ENGIN.ipynb` and crawl more pages. Everything improves
  with more documents; 397 is small for LSA.
* Use pre-trained embeddings instead of LSA (see section 5).
* Add spelling correction for queries that return nothing.
* Save the evaluation table as CSV for the report (`st.download_button`).
