"""
app.py
------
The Streamlit interface for our academic search engine.

Run it with:      streamlit run app.py

The app only draws the screen. All the search logic is in search_engine.py
and all the measuring is in evaluation.py, so this file stays easy to follow.
"""

import json
import os

import altair as alt
import pandas as pd
import streamlit as st

import evaluation
from search_engine import (SearchIndex, SemanticIndex, build_semantic_index,
                           run_search)

SEMANTIC_FILE = "semantic_index.npz"
TEST_QUERIES_FILE = "test_queries.json"

st.set_page_config(page_title="Academic Search Engine", page_icon="🔎", layout="wide")


# --- loading helpers ---------------------------------------------------------
# Streamlit reruns this whole file on every click. These two functions are
# cached, so the database is opened once and not on every rerun.

@st.cache_resource(show_spinner=False)
def load_index(db_path, _modified):
    return SearchIndex(db_path)


@st.cache_resource(show_spinner=False)
def load_semantic(semantic_path, _modified):
    return SemanticIndex(semantic_path)


def file_stamp(path):
    """Changes whenever the file changes, so the cache knows to reload."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0


def load_full_text(docs_dir, doc_id):
    """Read doc_0000123.json if the crawled_docs folder is next to the app."""
    path = os.path.join(docs_dir, "doc_%07d.json" % doc_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("text", "")
    except Exception:
        return None


# --- sidebar -----------------------------------------------------------------

st.sidebar.title("Settings")

db_path = st.sidebar.text_input("Index file (.db)", value="academic_index.db")
docs_dir = st.sidebar.text_input("Documents folder", value="crawled_docs")

uploaded_db = st.sidebar.file_uploader("...or upload the .db file", type=["db", "sqlite"])
if uploaded_db is not None:
    db_path = os.path.join(os.getcwd(), "uploaded_index.db")
    with open(db_path, "wb") as f:
        f.write(uploaded_db.getbuffer())
    st.sidebar.success("Database uploaded.")

st.sidebar.divider()

top_k = st.sidebar.slider("Results to show", 5, 50, 10, step=5)
use_phrase = st.sidebar.checkbox("Phrase bonus (+50% when words are neighbours)", value=True)
use_expansion = st.sidebar.checkbox(
    "WordNet synonyms for the query", value=False,
    help="Adds a synonym of every query word with half weight. It sounds like a good "
         "idea, but in our tests it lowered MAP from 0.57 to 0.54, so it is off by default.")
keyword_weight = st.sidebar.slider(
    "Hybrid: weight of keyword vs semantic", 0.0, 1.0, 0.2, step=0.1,
    help="0.0 = only semantic, 1.0 = only keyword")

st.sidebar.divider()
st.sidebar.caption("Made for the Information Retrieval course project.")


# --- open the index ----------------------------------------------------------

if not os.path.exists(db_path):
    st.title("Academic Search Engine")
    st.error("I could not find **%s**." % db_path)
    st.markdown(
        "Put `academic_index.db` in the same folder as `app.py`, or write its "
        "full path in the sidebar, or upload it there.")
    st.stop()

index = load_index(db_path, file_stamp(db_path))
info = index.info()

semantic_path = os.path.join(os.path.dirname(db_path) or ".", SEMANTIC_FILE)
semantic_index = load_semantic(semantic_path, file_stamp(semantic_path)) \
    if os.path.exists(semantic_path) else None


def build_semantic_now():
    """Build the LSA file, with a progress message in the sidebar."""
    with st.sidebar.status("Building semantic index...", expanded=True) as status:
        st.write("Reading the postings table and running SVD. This can take a "
                 "few minutes on a big index, but you only do it once.")
        build_semantic_index(db_path, semantic_path, verbose=False)
        status.update(label="Semantic index ready", state="complete")


if semantic_index is None:
    st.sidebar.warning("Semantic index not built yet.")
    if st.sidebar.button("Build semantic index now"):
        build_semantic_now()
        st.cache_resource.clear()
        st.rerun()

st.sidebar.caption("Index: %s · %s documents · %s terms · %.1f MB" % (
    os.path.basename(db_path), format(info["documents"], ","),
    format(info["terms"], ","), info["size_mb"]))


# --- small drawing helpers ---------------------------------------------------

MODE_NAMES = {
    "keyword": "Keyword (TF-IDF)",
    "semantic": "Semantic (LSA)",
    "hybrid": "Hybrid (TF-IDF + LSA)",
}


def score_badge(result, mode):
    if mode == "hybrid":
        return "hybrid %.3f" % result["score"]
    return "%.4f" % result["score"]


def show_explanation(result, mode):
    """The 'Why this result?' box: we show what each signal contributed."""
    if mode in ("keyword", "hybrid") and result.get("matched") is not None:
        st.markdown("**Matched query words**")
        matched = result.get("matched") or []
        if matched:
            st.dataframe(
                [{"word": m["term"], "times in document": m["tf"],
                  "added to score": round(m["contribution"], 4)} for m in matched],
                hide_index=True, width="stretch")
        else:
            st.write("No exact query word appears in this document.")
        st.caption(
            "Base cosine score %.4f · synonyms %.4f · phrase bonus %s" % (
                result.get("base") or 0.0, result.get("expansion") or 0.0,
                "yes (×1.5)" if result.get("phrase") else "no"))

app.py
------
The Streamlit interface for our academic search engine.

Run it with:      streamlit run app.py

The app only draws the screen. All the search logic is in search_engine.py
and all the measuring is in evaluation.py, so this file stays easy to follow.
"""

import json
import os

import altair as alt
import pandas as pd
import streamlit as st

import evaluation
from search_engine import (SearchIndex, SemanticIndex, build_semantic_index,
                           run_search)

SEMANTIC_FILE = "semantic_index.npz"
TEST_QUERIES_FILE = "test_queries.json"

st.set_page_config(page_title="Academic Search Engine", page_icon="🔎", layout="wide")


# --- loading helpers ---------------------------------------------------------
# Streamlit reruns this whole file on every click. These two functions are
# cached, so the database is opened once and not on every rerun.

@st.cache_resource(show_spinner=False)
def load_index(db_path, _modified):
    return SearchIndex(db_path)


@st.cache_resource(show_spinner=False)
def load_semantic(semantic_path, _modified):
    return SemanticIndex(semantic_path)


def file_stamp(path):
    """Changes whenever the file changes, so the cache knows to reload."""
    try:
        return os.path.getmtime(path)
    except OSError:
        return 0


def load_full_text(docs_dir, doc_id):
    """Read doc_0000123.json if the crawled_docs folder is next to the app."""
    path = os.path.join(docs_dir, "doc_%07d.json" % doc_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f).get("text", "")
    except Exception:
        return None


# --- sidebar -----------------------------------------------------------------

st.sidebar.title("Settings")

db_path = st.sidebar.text_input("Index file (.db)", value="academic_index.db")
docs_dir = st.sidebar.text_input("Documents folder", value="crawled_docs")

uploaded_db = st.sidebar.file_uploader("...or upload the .db file", type=["db", "sqlite"])
if uploaded_db is not None:
    db_path = os.path.join(os.getcwd(), "uploaded_index.db")
    with open(db_path, "wb") as f:
        f.write(uploaded_db.getbuffer())
    st.sidebar.success("Database uploaded.")

st.sidebar.divider()

top_k = st.sidebar.slider("Results to show", 5, 50, 10, step=5)
use_phrase = st.sidebar.checkbox("Phrase bonus (+50% when words are neighbours)", value=True)
use_expansion = st.sidebar.checkbox(
    "WordNet synonyms for the query", value=False,
    help="Adds a synonym of every query word with half weight. It sounds like a good "
         "idea, but in our tests it lowered MAP from 0.57 to 0.54, so it is off by default.")
keyword_weight = st.sidebar.slider(
    "Hybrid: weight of keyword vs semantic", 0.0, 1.0, 0.2, step=0.1,
    help="0.0 = only semantic, 1.0 = only keyword")

st.sidebar.divider()
st.sidebar.caption("Made for the Information Retrieval course project.")


# --- open the index ----------------------------------------------------------

# On Streamlit Cloud the index ships inside the repo as a zip (GitHub's web
# upload limit is 25 MB, and the .db is 30 MB). Unpack it once on startup.
if not os.path.exists(db_path):
    import glob
    import zipfile
    zips = sorted(glob.glob("*academic_index*.zip"))
    if zips:
        with zipfile.ZipFile(zips[0]) as zf:
            zf.extractall(os.path.dirname(db_path) or ".")

if not os.path.exists(db_path):
    st.title("Academic Search Engine")
    st.error("I could not find **%s**." % db_path)
    st.markdown(
        "Put `academic_index.db` in the same folder as `app.py`, or write its "
        "full path in the sidebar, or upload it there.")
    st.stop()

index = load_index(db_path, file_stamp(db_path))
info = index.info()

semantic_path = os.path.join(os.path.dirname(db_path) or ".", SEMANTIC_FILE)
semantic_index = load_semantic(semantic_path, file_stamp(semantic_path)) \
    if os.path.exists(semantic_path) else None


def build_semantic_now():
    """Build the LSA file, with a progress message in the sidebar."""
    with st.sidebar.status("Building semantic index...", expanded=True) as status:
        st.write("Reading the postings table and running SVD. This can take a "
                 "few minutes on a big index, but you only do it once.")
        build_semantic_index(db_path, semantic_path, verbose=False)
        status.update(label="Semantic index ready", state="complete")


if semantic_index is None:
    # Build the LSA index automatically the first time the app starts.
    build_semantic_now()
    st.cache_resource.clear()
    st.rerun()

st.sidebar.caption("Index: %s · %s documents · %s terms · %.1f MB" % (
    os.path.basename(db_path), format(info["documents"], ","),
    format(info["terms"], ","), info["size_mb"]))


# --- small drawing helpers ---------------------------------------------------

MODE_NAMES = {
    "keyword": "Keyword (TF-IDF)",
    "semantic": "Semantic (LSA)",
    "hybrid": "Hybrid (TF-IDF + LSA)",
}


def score_badge(result, mode):
    if mode == "hybrid":
        return "hybrid %.3f" % result["score"]
    return "%.4f" % result["score"]


def show_explanation(result, mode):
    """The 'Why this result?' box: we show what each signal contributed."""
    if mode in ("keyword", "hybrid") and result.get("matched") is not None:
        st.markdown("**Matched query words**")
        matched = result.get("matched") or []
        if matched:
            st.dataframe(
                [{"word": m["term"], "times in document": m["tf"],
                  "added to score": round(m["contribution"], 4)} for m in matched],
                hide_index=True, width="stretch")
        else:
            st.write("No exact query word appears in this document.")
        st.caption(
            "Base cosine score %.4f · synonyms %.4f · phrase bonus %s" % (
                result.get("base") or 0.0, result.get("expansion") or 0.0,
                "yes (×1.5)" if result.get("phrase") else "no"))

    if mode in ("semantic", "hybrid") and result.get("sem_score") is not None:
        st.markdown("**Meaning match**")
        st.write("LSA similarity %.4f — how close this document is to the query "
                 "in meaning, even where the words differ." % result["sem_score"])

    if mode == "hybrid":
        st.caption("Keyword rank: %s · Semantic rank: %s · hybrid score %.3f" % (
            result.get("keyword_rank") or "not in list",
            result.get("semantic_rank") or "not in list",
            result["score"]))


def show_result(result, mode):
    with st.container(border=True):
        left, right = st.columns([0.85, 0.15])
        with left:
            st.markdown("**%d. %s**" % (result["rank"], result["title"] or "Untitled document"))
        with right:
            st.caption(score_badge(result, mode))

        if result.get("url"):
            st.caption(result["url"])

        snippet = (result.get("snippet") or "").strip()
        if snippet:
            st.write(snippet[:420] + ("..." if len(snippet) > 420 else ""))

        with st.expander("Why this result?"):
            show_explanation(result, mode)

        full_text = load_full_text(docs_dir, result["doc_id"])
        if full_text:
            with st.expander("Read the full text"):
                st.write(full_text[:5000] + ("..." if len(full_text) > 5000 else ""))

        if result.get("url"):
            st.link_button("Open source page", result["url"])


def results_list(results, mode, empty_message="No results."):
    if not results:
        st.info(empty_message)
        return
    for result in results:
        show_result(result, mode)


# --- header ------------------------------------------------------------------

st.title("Academic Search Engine")
st.caption("%s documents · %s unique terms · three engines you can compare side by side" % (
    format(info["documents"], ","), format(info["terms"], ",")))

tab_search, tab_compare, tab_eval, tab_about = st.tabs(
    ["Search", "Compare the engines", "Evaluation", "How it works"])


# --- tab 1: search -----------------------------------------------------------

with tab_search:
    col_query, col_mode = st.columns([0.6, 0.4])
    query = col_query.text_input("Search", placeholder="e.g. how do machines learn")
    mode_label = col_mode.radio("Engine", list(MODE_NAMES.values()), horizontal=True)
    mode = [k for k, v in MODE_NAMES.items() if v == mode_label][0]

    if query.strip():
        if mode != "keyword" and semantic_index is None:
            st.warning("Build the semantic index first (button in the sidebar).")
        else:
            try:
                results, seconds = run_search(
                    index, semantic_index, query, mode=mode, top_k=top_k,
                    use_phrase=use_phrase, use_expansion=use_expansion,
                    keyword_weight=keyword_weight)
                st.caption("%d results in %.3f seconds · %s" % (
                    len(results), seconds, MODE_NAMES[mode]))
                results_list(results, mode, "Nothing matched. Try other words.")
            except RuntimeError as exc:
                st.warning(str(exc))
    else:
        st.info("Type a query above to start.")


# --- tab 2: compare ----------------------------------------------------------

with tab_compare:
    st.markdown("Run the same query through all three engines and see where "
                "the lists agree and where they differ.")
    compare_query = st.text_input("Query to compare", placeholder="e.g. limits of computation")

    if compare_query.strip():
        if semantic_index is None:
            st.warning("Build the semantic index first (button in the sidebar).")
        else:
            lists = {}
            for name in ["keyword", "semantic", "hybrid"]:
                lists[name], _ = run_search(
                    index, semantic_index, compare_query, mode=name, top_k=top_k,
                    use_phrase=use_phrase, use_expansion=use_expansion,
                    keyword_weight=keyword_weight)

            kw_ids = [r["doc_id"] for r in lists["keyword"]]
            sem_ids = [r["doc_id"] for r in lists["semantic"]]
            overlap = len(set(kw_ids) & set(sem_ids))

            a, b, c = st.columns(3)
            a.metric("Documents in both top lists", "%d / %d" % (overlap, top_k))
            b.metric("Found only by keyword", len(set(kw_ids) - set(sem_ids)))
            c.metric("Found only by meaning", len(set(sem_ids) - set(kw_ids)))

            columns = st.columns(3)
            for col, name in zip(columns, ["keyword", "semantic", "hybrid"]):
                with col:
                    st.subheader(MODE_NAMES[name])
                    if not lists[name]:
                        st.caption("No results.")
                    for r in lists[name]:
                        st.markdown("**%d.** %s" % (r["rank"], r["title"] or "Untitled"))
                        st.caption(score_badge(r, name))

            st.divider()
            st.markdown("**Rank movement** — how each document moved between the two lists")
            rows = []
            for doc_id in set(kw_ids) | set(sem_ids):
                rows.append({
                    "document": next((r["title"] for r in lists["keyword"] + lists["semantic"]
                                      if r["doc_id"] == doc_id), str(doc_id)),
                    "keyword rank": kw_ids.index(doc_id) + 1 if doc_id in kw_ids else None,
                    "semantic rank": sem_ids.index(doc_id) + 1 if doc_id in sem_ids else None,
                })
            rows.sort(key=lambda r: (r["keyword rank"] or 999))
            st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("Type a query above.")


# --- tab 3: evaluation -------------------------------------------------------

with tab_eval:
    st.markdown(
        "Each test query in `test_queries.json` has a list of relevant titles. "
        "A document counts as relevant when its title contains one of those "
        "phrases. Then we measure Precision@k, Recall@k, MAP@k and nDCG@k.")

    eval_k = st.slider("Cut-off k", 5, 30, 10, step=5)
    run_button = st.button("Run evaluation")

    if run_button:
        if semantic_index is None:
            st.warning("Build the semantic index first (button in the sidebar).")
        else:
            if not os.path.exists(TEST_QUERIES_FILE):
                st.error("test_queries.json is missing.")
                st.stop()
            with open(TEST_QUERIES_FILE, "r", encoding="utf-8") as f:
                test_queries = json.load(f)

            with st.spinner("Running every query through every engine..."):
                report = evaluation.run_evaluation(
                    index, semantic_index, test_queries, k=eval_k,
                    use_phrase=use_phrase, use_expansion=use_expansion,
                    keyword_weight=keyword_weight)

            summary_rows = []
            for name, data in report.items():
                s = data["summary"]
                summary_rows.append({
                    "engine": MODE_NAMES[name],
                    "queries": s["queries"],
                    "Precision@k": round(s["P@k"], 4),
                    "Recall@k": round(s["R@k"], 4),
                    "MAP@k": round(s["MAP@k"], 4),
                    "nDCG@k": round(s["nDCG@k"], 4),
                })
            st.subheader("Summary")
            st.dataframe(summary_rows, hide_index=True, width="stretch")

            chart_rows = []
            for row in summary_rows:
                for metric in ["Precision@k", "Recall@k", "MAP@k", "nDCG@k"]:
                    chart_rows.append({"engine": row["engine"], "metric": metric,
                                       "value": row[metric]})

            # Grouped bars (three bars per metric), so the engines can be
            # compared directly instead of being stacked on top of each other.
            order = list(MODE_NAMES.values())
            chart = (
                alt.Chart(pd.DataFrame(chart_rows))
                .mark_bar()
                .encode(
                    x=alt.X("metric:N", title=None,
                            sort=["MAP@k", "Precision@k", "Recall@k", "nDCG@k"]),
                    xOffset=alt.XOffset("engine:N", sort=order),
                    y=alt.Y("value:Q", title="score"),
                    color=alt.Color("engine:N", sort=order),
                )
            )
            st.altair_chart(chart)
            st.caption("Higher is better. All three engines are measured on the "
                       "same queries and the same relevance judgements.")

            st.subheader("Per query")
            for name, data in report.items():
                with st.expander(MODE_NAMES[name]):
                    st.dataframe(data["rows"], hide_index=True, width="stretch")

            st.caption("A document that no engine returned but that is relevant "
                       "still counts as a miss, which is why Recall is low when "
                       "the corpus has many relevant pages.")


# --- tab 4: about ------------------------------------------------------------

with tab_about:
    st.subheader("The three engines")
    st.markdown(
        """
**1. Keyword search (TF-IDF + cosine).**
Every document is a vector of word weights, `weight = tf * idf`. Words that
appear everywhere (the, of) get a small weight, rare words get a big one. We
compare the query vector with each document vector using cosine similarity.
A phrase bonus of +50% is added when two query words sit next to each other,
and WordNet synonyms are added with half weight.

**2. Semantic search (LSA).**
The TF-IDF matrix is compressed with SVD from about 100,000 columns to about
120 latent dimensions. Each document becomes a short vector of "topics" rather
than exact words, so a query about *machines learning* can find a page about
*artificial intelligence* even when the words are different.

**3. Hybrid search (weighted score fusion).**
TF-IDF scores and LSA scores live on different scales, so we first squash each
list into 0..1 (min-max). Then the hybrid score is
`w * keyword + (1 - w) * semantic`, and the slider in the sidebar sets `w`.
A document that both engines like rises to the top.
"""
    )

    st.subheader("Files")
    st.markdown(
        """
| file | what it does |
|---|---|
| `app.py` | the Streamlit screen |
| `search_engine.py` | the three search engines and the LSA builder |
| `evaluation.py` | Precision, Recall, MAP, nDCG |
| `build_semantic_index.py` | builds `semantic_index.npz` from the .db |
| `test_queries.json` | the test queries and their relevant titles |
| `requirements.txt` | what to install |
"""
    )

    st.subheader("Index details")
    st.json(info)
