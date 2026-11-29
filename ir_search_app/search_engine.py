"""
search_engine.py
----------------
All the search logic lives here, so app.py stays short and easy to read.

There are three ways to rank documents:

1. Keyword search   - TF-IDF + cosine similarity. This is the classic method,
                      and it is the same idea as our old tkinter program.
2. Semantic search  - Latent Semantic Analysis (LSA). We squeeze the TF-IDF
                      matrix with SVD, so documents that use different words
                      for the same idea end up near each other.
3. Hybrid search    - merges the two ranked lists with Reciprocal Rank Fusion.

All three read the SQLite file that ENGIN.ipynb builds (tables: documents,
postings, terms), so nothing has to be crawled or indexed again.
"""

import json
import math
import os
import sqlite3
import time
from collections import defaultdict

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# --- small settings ----------------------------------------------------------

PHRASE_BONUS = 0.5          # +50% when the query words sit next to each other
EXPANSION_WEIGHT = 0.5      # WordNet synonyms count half as much as typed words
PHRASE_CANDIDATE_CAP = 150  # only check word positions for the top 150 hits

# NLTK keeps its data in a separate folder. These are the packs we need.
_NLTK_PACKS = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}


def download_nltk_data_if_needed():
    """Download the NLTK packs, but only the ones that are missing."""
    for pack, path in _NLTK_PACKS.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pack, quiet=True)


def _placeholders(count):
    """Build '?,?,?' for an SQL IN (...) list."""
    return ",".join("?" for _ in range(count))


class SearchIndex:
    """Reads the inverted index (academic_index.db) and searches it."""

    def __init__(self, db_path):
        download_nltk_data_if_needed()
        self.db_path = db_path
        # check_same_thread=False lets Streamlit use the connection from its
        # worker threads. SQLite reads are safe here because we never write.
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("PRAGMA cache_size = -128000;")
        self.conn.execute("PRAGMA temp_store = MEMORY;")
        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words("english"))
        # Loading WordNet takes a few seconds the first time it is used.
        # Doing it here means the first search is not slow.
        wordnet.ensure_loaded()

    # --- basic info ----------------------------------------------------------

    def info(self):
        cur = self.conn.cursor()
        doc_count = cur.execute("SELECT COUNT(*) FROM documents;").fetchone()[0]
        term_count = cur.execute("SELECT COUNT(*) FROM terms;").fetchone()[0]
        size_mb = os.path.getsize(self.db_path) / (1024 ** 2)
        return {
            "documents": doc_count,
            "terms": term_count,
            "size_mb": size_mb,
            "path": self.db_path,
        }

    def close(self):
        try:
            self.conn.close()
        except Exception:
            pass

    # --- text processing -----------------------------------------------------

    def preprocess(self, text):
        """Lowercase -> tokenize -> drop stopwords -> lemmatize.

        The index was built with exactly these steps, so the query must use
        them too. Otherwise 'running' would never match 'run'.
        """
        tokens = [t for t in word_tokenize(text.lower()) if t.isalpha()]
        tokens = [t for t in tokens if t not in self.stopwords]
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def expand_query(self, tokens, max_synonyms=2):
        """Add a few WordNet synonyms for every query word.

        We only look at the first (most common) meaning of the word, because
        the other meanings are usually noise: 'cat' also means 'guy' in
        WordNet, and that is never what a user wants. Multi-word synonyms are
        skipped because the index only stores single words.
        """
        synonyms = []
        for t in tokens:
            found = {}
            synsets = wordnet.synsets(t)
            if not synsets:
                continue
            for lemma in synsets[0].lemmas():
                word = lemma.name().lower()
                if " " in word or "_" in word:
                    continue
                if word != t and word.isalpha() and word not in self.stopwords:
                    # lemma.count() is how often the word shows up in WordNet's
                    # example sentences, a rough "how common is it" score
                    found[word] = lemma.count()
            best = sorted(found.items(), key=lambda kv: -kv[1])
            synonyms.extend([word for word, _ in best[:max_synonyms]])
        return synonyms

    # --- small database helpers ---------------------------------------------

    def _idf_for(self, terms):
        """Look up the IDF of each term. Unknown terms simply get no entry."""
        terms = list(set(terms))
        out = {}
        cur = self.conn.cursor()
        for i in range(0, len(terms), 900):  # SQLite allows ~999 parameters
            chunk = terms[i:i + 900]
            sql = "SELECT term, idf FROM terms WHERE term IN (%s);" % _placeholders(len(chunk))
            out.update(dict(cur.execute(sql, chunk).fetchall()))
        return out

    def get_documents(self, doc_ids):
        """Return {doc_id: {title, url, snippet, norm}} for the ids we ask for."""
        doc_ids = list(doc_ids)
        out = {}
        cur = self.conn.cursor()
        for i in range(0, len(doc_ids), 900):
            chunk = doc_ids[i:i + 900]
            sql = ("SELECT doc_id, title, url, snippet, norm FROM documents "
                   "WHERE doc_id IN (%s);" % _placeholders(len(chunk)))
            for doc_id, title, url, snippet, norm in cur.execute(sql, chunk):
                out[doc_id] = {"title": title or "", "url": url or "",
                               "snippet": snippet or "", "norm": norm or 0.0}
        return out

    def term_weights(self, query, use_expansion=True):
        """Turn the query into {term: weight} using tf * idf, like the index."""
        tokens = self.preprocess(query)
        if not tokens:
            return {}
        idf = self._idf_for(tokens)
        weights = defaultdict(float)
        for t in tokens:
            weights[t] += idf.get(t, 0.0)
        if use_expansion:
            synonyms = self.expand_query(tokens)
            if synonyms:
                syn_idf = self._idf_for(synonyms)
                for s in synonyms:
                    weights[s] += EXPANSION_WEIGHT * syn_idf.get(s, 0.0)
        return {t: w for t, w in weights.items() if w > 0}

    # --- engine 1: keyword (TF-IDF cosine) ----------------------------------

    def keyword_search(self, query, top_k=20, use_phrase=True, use_expansion=True):
        """Classic vector space search: cosine similarity between the query
        vector and each document vector, both weighted by tf * idf."""
        tokens = self.preprocess(query)
        if not tokens:
            return []

        cur = self.conn.cursor()
        idf = self._idf_for(tokens)

        # Query vector. A word typed twice counts twice (tf).
        q_tf = defaultdict(int)
        for t in tokens:
            q_tf[t] += 1
        q_vec = {t: tf * idf[t] for t, tf in q_tf.items() if idf.get(t, 0.0) > 0}
        norm_q = math.sqrt(sum(w * w for w in q_vec.values()))

        # Dot product with every document that contains a query word.
        # We only need the postings of the query words, not the whole index.
        base_dots = defaultdict(float)
        if q_vec:
            sql = "SELECT term, doc_id, tf FROM postings WHERE term IN (%s);" % _placeholders(len(q_vec))
            for term, doc_id, tf in cur.execute(sql, list(q_vec)):
                base_dots[doc_id] += q_vec[term] * (tf * idf[term])

        # Same thing again for the WordNet synonyms, with a smaller weight.
        syn_dots = defaultdict(float)
        norm_syn = 0.0
        if use_expansion:
            synonyms = self.expand_query(tokens)
            if synonyms:
                syn_idf = self._idf_for(synonyms)
                syn_vec = {t: EXPANSION_WEIGHT * syn_idf[t]
                           for t in synonyms if syn_idf.get(t, 0.0) > 0}
                norm_syn = math.sqrt(sum(w * w for w in syn_vec.values()))
                if syn_vec and norm_syn > 0:
                    sql = "SELECT term, doc_id, tf FROM postings WHERE term IN (%s);" % _placeholders(len(syn_vec))
                    for term, doc_id, tf in cur.execute(sql, list(syn_vec)):
                        syn_dots[doc_id] += syn_vec[term] * (tf * syn_idf[term])

        candidate_ids = set(base_dots) | set(syn_dots)
        if not candidate_ids:
            return []

        doc_meta = self.get_documents(candidate_ids)

        prelim = []
        for doc_id in candidate_ids:
            meta = doc_meta.get(doc_id)
            if not meta or meta["norm"] == 0:
                continue
            base = (base_dots[doc_id] / (norm_q * meta["norm"])) if norm_q > 0 else 0.0
            extra = (syn_dots[doc_id] / (norm_syn * meta["norm"])) if norm_syn > 0 else 0.0
            prelim.append((base + extra, doc_id, base, extra))

        prelim.sort(key=lambda x: -x[0])
        shortlist = prelim[:max(top_k * 3, PHRASE_CANDIDATE_CAP)]

        # Phrase check: do two query words appear next to each other?
        # Positions are stored as JSON lists in the postings table.
        positions = defaultdict(dict)
        if use_phrase and len(tokens) >= 2 and shortlist and q_vec:
            short_ids = [item[1] for item in shortlist if item[2] > 0]
            if short_ids:
                sql = ("SELECT term, doc_id, positions FROM postings "
                       "WHERE term IN (%s) AND doc_id IN (%s);"
                       % (_placeholders(len(q_vec)), _placeholders(len(short_ids))))
                params = list(q_vec) + short_ids
                for term, doc_id, pos_json in cur.execute(sql, params):
                    positions[doc_id][term] = json.loads(pos_json)

        results = []
        for prelim_score, doc_id, base, extra in shortlist:
            has_phrase = False
            if use_phrase and base > 0 and doc_id in positions:
                for a, b in zip(tokens, tokens[1:]):
                    pos_a = positions[doc_id].get(a, [])
                    pos_b = set(positions[doc_id].get(b, []))
                    if any(p + 1 in pos_b for p in pos_a):
                        has_phrase = True
                        break

            score = prelim_score * (1 + PHRASE_BONUS) if has_phrase else prelim_score
            meta = doc_meta[doc_id]
            results.append({
                "doc_id": doc_id,
                "title": meta["title"],
                "url": meta["url"],
                "snippet": meta["snippet"],
                "score": score,
                "base": base,
                "expansion": extra,
                "phrase": has_phrase,
                "norm": meta["norm"],
            })

        results.sort(key=lambda x: -x["score"])
        results = results[:top_k]

        self._add_matched_terms(results, q_vec, idf, norm_q)
        for rank, r in enumerate(results, start=1):
            r["rank"] = rank
        return results

    def _add_matched_terms(self, results, q_vec, idf, norm_q):
        """For the explanation panel: which query words does each document
        contain, and how much did each one add to the score?"""
        if not results or not q_vec or norm_q == 0:
            return
        ids = [r["doc_id"] for r in results]
        by_id = {r["doc_id"]: r for r in results}
        sql = ("SELECT term, doc_id, tf FROM postings "
               "WHERE doc_id IN (%s) AND term IN (%s);"
               % (_placeholders(len(ids)), _placeholders(len(q_vec))))
        cur = self.conn.cursor()
        for term, doc_id, tf in cur.execute(sql, ids + list(q_vec)):
            r = by_id[doc_id]
            r.setdefault("matched", []).append({
                "term": term,
                "tf": tf,
                "contribution": q_vec[term] * tf * idf[term] / (norm_q * r["norm"]),
            })
        for r in results:
            r.setdefault("matched", [])
            r["matched"].sort(key=lambda m: -m["contribution"])

    # --- engine 2: semantic (LSA) -------------------------------------------

    def semantic_search(self, semantic_index, query, top_k=20, use_expansion=True):
        """Search with the LSA vectors instead of exact word matching."""
        weights = self.term_weights(query, use_expansion)
        if not weights:
            return []

        pairs = semantic_index.search(weights, top_k)
        if not pairs:
            return []

        docs = self.get_documents([doc_id for doc_id, _ in pairs])
        results = []
        for rank, (doc_id, score) in enumerate(pairs, start=1):
            meta = docs.get(doc_id)
            if not meta:
                continue
            results.append({
                "doc_id": doc_id,
                "title": meta["title"],
                "url": meta["url"],
                "snippet": meta["snippet"],
                "score": score,
                "sem_score": score,
                "rank": rank,
            })
        return results


class SemanticIndex:
    """The LSA vectors, loaded from semantic_index.npz.

    Each document becomes a short vector (about 120 numbers) that describes
    what the document is about. Two documents about the same topic have
    similar vectors even when they share no words.
    """

    def __init__(self, path):
        import numpy as np

        data = np.load(path, allow_pickle=False)
        self.doc_vectors = data["doc_vectors"]      # one row per document, unit length
        self.components = data["components"]        # maps words -> latent dimensions
        self.doc_ids = data["doc_ids"]              # which doc_id each row belongs to
        self.vocab = data["vocab"]                  # the word list, in column order
        self.vocab_index = {term: i for i, term in enumerate(self.vocab)}

    def search(self, weights, top_k=20):
        """Project the query into the same space and rank documents by cosine."""
        import numpy as np

        columns, values = [], []
        for term, weight in weights.items():
            col = self.vocab_index.get(term)
            if col is not None:
                columns.append(col)
                values.append(weight)
        if not columns:
            return []

        # The query as a row vector over the whole vocabulary.
        query = np.zeros((1, len(self.vocab)), dtype=np.float32)
        query[0, columns] = values
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        query /= norm

        # Same projection the documents went through: X * V
        latent = (query @ self.components.T).ravel()
        latent_norm = float(np.linalg.norm(latent))
        if latent_norm == 0:
            return []
        latent /= latent_norm

        scores = self.doc_vectors @ latent
        best = np.argsort(-scores)[:top_k]
        return [(int(self.doc_ids[i]), float(scores[i])) for i in best if scores[i] > 0]


def build_semantic_index(db_path, out_path="semantic_index.npz", n_components=120, verbose=True):
    """Build the LSA vectors once and save them to a file.

    Steps:
      1. read the postings table and rebuild the TF-IDF matrix
      2. normalise the rows (this is what makes cosine similarity work)
      3. run SVD to shrink the matrix from ~100k columns to ~120
      4. save the result, so the app can load it in a second
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize

    def say(msg):
        if verbose:
            print(msg, flush=True)

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    say("Reading vocabulary...")
    rows = cur.execute("SELECT term, idf FROM terms ORDER BY term;").fetchall()
    terms = [r[0] for r in rows]
    idf = [r[1] for r in rows]
    term_col = {t: i for i, t in enumerate(terms)}

    doc_ids = [r[0] for r in cur.execute("SELECT doc_id FROM documents ORDER BY doc_id;")]
    doc_row = {d: i for i, d in enumerate(doc_ids)}
    say("Vocabulary: %d terms, %d documents" % (len(terms), len(doc_ids)))

    say("Reading postings (this is the slow part)...")
    row_list, col_list, value_list = [], [], []
    cur.execute("SELECT term, doc_id, tf FROM postings;")
    seen = 0
    while True:
        batch = cur.fetchmany(200000)
        if not batch:
            break
        for term, doc_id, tf in batch:
            col = term_col.get(term)
            row = doc_row.get(doc_id)
            if col is None or row is None:
                continue
            row_list.append(row)
            col_list.append(col)
            # Same weight the keyword engine uses: tf * idf.
            # (We also tried log(tf) here. On our index it made the results
            # worse, so we kept the plain version.)
            value_list.append(tf * idf[col])
        seen += len(batch)
        say("  %d postings read" % seen)

    matrix = csr_matrix(
        (np.asarray(value_list, dtype=np.float32),
         (np.asarray(row_list, dtype=np.int32), np.asarray(col_list, dtype=np.int32))),
        shape=(len(doc_ids), len(terms)),
    )
    say("TF-IDF matrix: %d x %d, %d non-zero values" % (matrix.shape[0], matrix.shape[1], matrix.nnz))

    matrix = normalize(matrix)  # every row gets length 1

    max_components = min(matrix.shape) - 1
    k = max(2, min(n_components, max_components)) if max_components > 1 else 2
    say("Running SVD with %d components..." % k)
    svd = TruncatedSVD(n_components=k, random_state=42, n_iter=7)
    doc_vectors = svd.fit_transform(matrix)
    doc_vectors = normalize(doc_vectors)
    say("Explained variance: %.1f%%" % (svd.explained_variance_ratio_.sum() * 100))

    np.savez_compressed(
        out_path,
        doc_vectors=doc_vectors.astype(np.float32),
        components=svd.components_.astype(np.float32),
        doc_ids=np.asarray(doc_ids, dtype=np.int64),
        vocab=np.asarray(terms),
    )
    conn.close()
    say("Saved %s" % out_path)
    return out_path


# --- engine 3: hybrid --------------------------------------------------------

def normalise_scores(results):
    """Squash the scores of one list into 0..1 so the two engines can be added.

    TF-IDF scores are small (about 0.05 to 0.9) and LSA scores are different
    again, so we cannot just add them. Min-max scaling puts both on the same
    ruler: the best hit of a list becomes 1.0 and the worst becomes 0.0.
    """
    if not results:
        return {}
    scores = [r["score"] for r in results]
    low, high = min(scores), max(scores)
    if high == low:
        return {r["doc_id"]: 1.0 for r in results}
    return {r["doc_id"]: (r["score"] - low) / (high - low) for r in results}


def fuse_scores(keyword_results, semantic_results, keyword_weight=0.2, top_k=20):
    """Hybrid ranking: a weighted average of the two normalised scores.

    keyword_weight 0.0 means "only semantic", 1.0 means "only keyword".
    """
    keyword_norm = normalise_scores(keyword_results)
    semantic_norm = normalise_scores(semantic_results)
    semantic_weight = 1.0 - keyword_weight

    fused = {}
    for rank, item in enumerate(keyword_results, start=1):
        fused[item["doc_id"]] = {
            "doc_id": item["doc_id"],
            "score": keyword_weight * keyword_norm[item["doc_id"]],
            "keyword_rank": rank,
            "keyword": item,
        }
    for rank, item in enumerate(semantic_results, start=1):
        entry = fused.setdefault(item["doc_id"], {"doc_id": item["doc_id"], "score": 0.0})
        entry["score"] += semantic_weight * semantic_norm[item["doc_id"]]
        entry["semantic_rank"] = rank
        entry["semantic"] = item

    return sorted(fused.values(), key=lambda e: -e["score"])[:top_k]


def drop_duplicates(results, top_k):
    """The crawler sometimes saved the same page twice (for example
    /wiki/Epistemology and /wiki/Epistemologist, or a page and its redirect).
    Keep only the best copy of each page so the list is not full of twins."""
    seen = set()
    unique = []
    for result in results:
        key = (result.get("title") or "").strip().lower()
        if not key:
            key = (result.get("url") or "").strip().lower()
        if key in seen:
            continue
        seen.add(key)
        result["rank"] = len(unique) + 1
        unique.append(result)
        if len(unique) >= top_k:
            break
    return unique


def run_search(index, semantic_index, query, mode="hybrid", top_k=20,
               use_phrase=True, use_expansion=True, keyword_weight=0.5):
    """Run one of the three modes and return (results, seconds).

    Every result has the same shape, so app.py does not need to know which
    engine produced it. Extra keys (base, phrase, matched, keyword_rank, ...)
    are only used by the "Why this result?" panel.
    """
    start = time.perf_counter()
    candidate_k = max(top_k * 5, 50)
    fetch_k = top_k + 10  # a few extra, because duplicates get removed later

    if mode == "keyword":
        results = index.keyword_search(query, fetch_k, use_phrase, use_expansion)

    elif mode == "semantic":
        if semantic_index is None:
            raise RuntimeError("The semantic index is not built yet.")
        results = index.semantic_search(semantic_index, query, fetch_k, use_expansion)

    else:  # hybrid
        if semantic_index is None:
            raise RuntimeError("The semantic index is not built yet.")
        keyword_hits = index.keyword_search(query, candidate_k, use_phrase, use_expansion)
        semantic_hits = index.semantic_search(semantic_index, query, candidate_k, use_expansion)
        fused = fuse_scores(keyword_hits, semantic_hits, keyword_weight, fetch_k)

        results = []
        for rank, entry in enumerate(fused, start=1):
            source = entry.get("keyword") or entry.get("semantic")
            doc = dict(source)
            doc["doc_id"] = entry["doc_id"]
            doc["score"] = entry["score"]
            doc["rank"] = rank
            doc["keyword_rank"] = entry.get("keyword_rank")
            doc["semantic_rank"] = entry.get("semantic_rank")
            if "keyword" in entry:
                doc["base"] = entry["keyword"].get("base")
                doc["expansion"] = entry["keyword"].get("expansion")
                doc["phrase"] = entry["keyword"].get("phrase")
                doc["matched"] = entry["keyword"].get("matched", [])
            if "semantic" in entry:
                doc["sem_score"] = entry["semantic"].get("sem_score")
            results.append(doc)

    results = drop_duplicates(results, top_k)
    return results, time.perf_counter() - start
