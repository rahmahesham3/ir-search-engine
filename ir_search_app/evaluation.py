"""
evaluation.py
-------------
How good is the search? This file answers that question with numbers.

The four metrics we use are the standard ones in Information Retrieval:

  Precision@k  - of the first k results, how many are relevant?
  Recall@k     - of all relevant documents, how many did we find in the first k?
  MAP@k        - Mean Average Precision: like precision, but it also cares
                 about where the relevant documents are placed in the list.
  nDCG@k       - Normalized Discounted Cumulative Gain: a relevant document
                 at position 1 is worth more than one at position 10.

To calculate them we need to know which documents are relevant for each test
query. test_queries.json can say that in two ways:

  "relevant_doc_ids": [12, 44, 51]
      exact document ids (use this after you label results by hand)

  "relevant_titles": ["Quantum mechanics", "Wave function"]
      every document whose title contains one of these phrases is relevant
      (good enough for a quick automatic evaluation)
"""

import math


# --- the four metrics --------------------------------------------------------

def precision_at_k(ranked_ids, relevant, k):
    if k <= 0:
        return 0.0
    top = ranked_ids[:k]
    if not top:
        return 0.0
    return len([d for d in top if d in relevant]) / float(len(top))


def recall_at_k(ranked_ids, relevant, k):
    if not relevant:
        return 0.0
    top = ranked_ids[:k]
    return len([d for d in top if d in relevant]) / float(len(relevant))


def average_precision(ranked_ids, relevant, k):
    """Average of the precision values at every place a relevant doc appears."""
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / float(i)
    return total / float(min(len(relevant), k))


def ndcg_at_k(ranked_ids, relevant, k):
    """Gain 1 for a relevant document, discounted by log2(position + 1)."""
    dcg = 0.0
    for i, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(i + 1)

    # The best possible list puts the relevant documents first.
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))
    if idcg == 0:
        return 0.0
    return dcg / idcg


# --- turning the test file into relevance judgements ------------------------

def find_relevant_ids(index, entry):
    """Work out the set of relevant doc_ids for one test query."""
    if "relevant_doc_ids" in entry:
        return set(int(x) for x in entry["relevant_doc_ids"])

    titles = entry.get("relevant_titles", [])
    if not titles:
        return set()

    # Look for the title phrases inside the title column of every document.
    # The crawler saved some pages twice, so we count a title only once.
    cur = index.conn.cursor()
    found = {}
    for phrase in titles:
        pattern = "%" + phrase.lower() + "%"
        for doc_id, title in cur.execute(
                "SELECT doc_id, title FROM documents WHERE lower(title) LIKE ?;", (pattern,)):
            found.setdefault((title or "").lower(), doc_id)
    return set(found.values())


def run_evaluation(index, semantic_index, test_queries, k=10, modes=None,
                   use_phrase=True, use_expansion=True, keyword_weight=0.5):
    """Run every test query in every mode and collect the metric values.

    Returns {mode: {"summary": {...}, "rows": [...]}} where rows are the
    per-query results, ready to be shown in a table.
    """
    from search_engine import run_search

    if modes is None:
        modes = ["keyword", "semantic", "hybrid"]

    out = {}
    for mode in modes:
        rows = []
        for entry in test_queries:
            query = entry["query"]
            relevant = find_relevant_ids(index, entry)
            if not relevant:
                continue  # nothing to judge against, skip this query

            results, _ = run_search(
                index, semantic_index, query, mode=mode, top_k=k,
                use_phrase=use_phrase, use_expansion=use_expansion,
                keyword_weight=keyword_weight,
            )
            ranked_ids = [r["doc_id"] for r in results]
            rows.append({
                "query": query,
                "relevant": len(relevant),
                "found": len([d for d in ranked_ids if d in relevant]),
                "P@k": precision_at_k(ranked_ids, relevant, k),
                "R@k": recall_at_k(ranked_ids, relevant, k),
                "AP@k": average_precision(ranked_ids, relevant, k),
                "nDCG@k": ndcg_at_k(ranked_ids, relevant, k),
            })

        if rows:
            summary = {
                "queries": len(rows),
                "P@k": sum(r["P@k"] for r in rows) / len(rows),
                "R@k": sum(r["R@k"] for r in rows) / len(rows),
                "MAP@k": sum(r["AP@k"] for r in rows) / len(rows),
                "nDCG@k": sum(r["nDCG@k"] for r in rows) / len(rows),
            }
        else:
            summary = {"queries": 0, "P@k": 0.0, "R@k": 0.0, "MAP@k": 0.0, "nDCG@k": 0.0}

        out[mode] = {"summary": summary, "rows": rows}

    return out
