import json
import math
import os
import sqlite3
import threading
import time
import tkinter as tk
import webbrowser
from collections import defaultdict
from tkinter import filedialog, messagebox, ttk

import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Only download NLTK packs if missing locally (avoids slow startup network checks)
_REQUIRED_NLTK = {
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}
for _pack, _path in _REQUIRED_NLTK.items():
    try:
        nltk.data.find(_path)
    except LookupError:
        try:
            nltk.download(_pack, quiet=True)
        except Exception:
            pass

PHRASE_BONUS = 0.5          # 1.5x multiplier for adjacent query terms
EXPANSION_WEIGHT = 0.5      # 0.5x weight for WordNet synonyms
PHRASE_CANDIDATE_CAP = 150  # Only parse positions for the top 150 TF-IDF hits


class AcademicSearchGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Smart Academic Search Engine")
        self.root.geometry("1050x700")
        self.root.minsize(850, 560)

        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.db_path = os.path.join(base_dir, "academic_index.db")
        self.docs_dir = os.path.join(base_dir, "crawled_docs")

        self.lemmatizer = WordNetLemmatizer()
        self.stopwords = set(stopwords.words("english"))
        self.results_cache = {}
        self.current_url = ""

        self.db_conn = None
        self.db_lock = threading.Lock()

        # Autocomplete state
        self.ac_after_id = None
        self.ac_visible = False

        self._setup_styles()
        self._build_ui()
        self._setup_autocomplete()
        self._connect_db()

        # Preload WordNet in background so the first search is instant
        threading.Thread(target=wordnet.ensure_loaded, daemon=True).start()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _setup_styles(self):
        style = ttk.Style()
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")

        style.configure("Header.TLabel", font=("Segoe UI", 15, "bold"))
        style.configure("Sub.TLabel", font=("Segoe UI", 9), foreground="#555555")
        style.configure("Treeview", font=("Segoe UI", 10), rowheight=26)
        style.configure("Treeview.Heading", font=("Segoe UI", 10, "bold"))

    def _build_ui(self):
        top_bar = ttk.Frame(self.root, padding=(14, 10, 14, 4))
        top_bar.pack(fill="x")

        title_box = ttk.Frame(top_bar)
        title_box.pack(side="left")
        ttk.Label(title_box, text="Smart Academic Search Engine", style="Header.TLabel").pack(anchor="w")
        self.db_info_var = tk.StringVar(value="Loading index...")
        ttk.Label(title_box, textvariable=self.db_info_var, style="Sub.TLabel").pack(anchor="w")

        ttk.Button(top_bar, text="Select Index (.db)...", command=self._choose_db).pack(side="right", padx=4)

        search_frame = ttk.Frame(self.root, padding=(14, 6, 14, 8))
        search_frame.pack(fill="x")

        self.query_var = tk.StringVar()
        self.query_entry = ttk.Entry(search_frame, textvariable=self.query_var, font=("Segoe UI", 11))
        self.query_entry.pack(side="left", fill="x", expand=True, ipady=4, padx=(0, 8))
        self.query_entry.focus_set()

        self.search_btn = ttk.Button(search_frame, text="Search", command=self.start_search)
        self.search_btn.pack(side="left", ipady=3, padx=(0, 8))

        ttk.Label(search_frame, text="Results:").pack(side="left", padx=(4, 4))
        self.topk_var = tk.IntVar(value=20)
        topk_box = ttk.Combobox(
            search_frame, textvariable=self.topk_var, values=[10, 20, 50, 100], width=5, state="readonly"
        )
        topk_box.pack(side="left")

        opts_frame = ttk.Frame(self.root, padding=(14, 0, 14, 8))
        opts_frame.pack(fill="x")

        self.phrase_var = tk.BooleanVar(value=True)
        self.expansion_var = tk.BooleanVar(value=True)

        ttk.Checkbutton(
            opts_frame, text="Phrase-aware boost (×1.5)", variable=self.phrase_var
        ).pack(side="left", padx=(0, 18))
        ttk.Checkbutton(
            opts_frame, text="WordNet synonym expansion (×0.5)", variable=self.expansion_var
        ).pack(side="left")

        paned = ttk.PanedWindow(self.root, orient="vertical")
        paned.pack(fill="both", expand=True, padx=14, pady=(0, 6))

        table_frame = ttk.Frame(paned)
        columns = ("rank", "filename", "score", "breakdown", "title")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")

        self.tree.heading("rank", text="#")
        self.tree.heading("filename", text="File Name")
        self.tree.heading("score", text="TF-IDF Score")
        self.tree.heading("breakdown", text="Score Details")
        self.tree.heading("title", text="Document Title")

        self.tree.column("rank", width=45, anchor="center", stretch=False)
        self.tree.column("filename", width=155, anchor="w", stretch=False)
        self.tree.column("score", width=105, anchor="center", stretch=False)
        self.tree.column("breakdown", width=210, anchor="w", stretch=False)
        self.tree.column("title", width=480, anchor="w", stretch=True)

        y_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=y_scroll.set)

        self.tree.pack(side="left", fill="both", expand=True)
        y_scroll.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self._on_select_result)

        paned.add(table_frame, weight=3)

        reader_frame = ttk.LabelFrame(paned, text="Document Preview (Click a result above to read)", padding=8)
        reader_header = ttk.Frame(reader_frame)
        reader_header.pack(fill="x", pady=(0, 6))

        self.doc_title_var = tk.StringVar(value="No document selected")
        ttk.Label(
            reader_header, textvariable=self.doc_title_var, font=("Segoe UI", 10, "bold")
        ).pack(side="left", fill="x", expand=True)

        self.open_url_btn = ttk.Button(
            reader_header, text="Open Source URL", command=self._open_url, state="disabled"
        )
        self.open_url_btn.pack(side="right")

        text_container = ttk.Frame(reader_frame)
        text_container.pack(fill="both", expand=True)

        self.preview_text = tk.Text(
            text_container, wrap="word", font=("Segoe UI", 10), bg="#ffffff", relief="flat", padx=8, pady=6
        )
        text_scroll = ttk.Scrollbar(text_container, orient="vertical", command=self.preview_text.yview)
        self.preview_text.configure(yscrollcommand=text_scroll.set, state="disabled")

        self.preview_text.pack(side="left", fill="both", expand=True)
        text_scroll.pack(side="right", fill="y")

        paned.add(reader_frame, weight=2)

        status_bar = ttk.Frame(self.root, padding=(14, 4, 14, 8))
        status_bar.pack(fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(status_bar, textvariable=self.status_var, style="Sub.TLabel").pack(side="left")

    # --- Autocomplete Popup & Event Handlers ----------------------------------

    def _setup_autocomplete(self):
        self.ac_popup = tk.Toplevel(self.root)
        self.ac_popup.withdraw()
        self.ac_popup.overrideredirect(True)
        self.ac_popup.attributes("-topmost", True)

        border = tk.Frame(self.ac_popup, bg="#b0b8c4", padx=1, pady=1)
        border.pack(fill="both", expand=True)

        self.ac_listbox = tk.Listbox(
            border,
            font=("Segoe UI", 10),
            bg="#ffffff",
            fg="#111827",
            selectbackground="#2563eb",
            selectforeground="#ffffff",
            activestyle="none",
            relief="flat",
            borderwidth=0,
            highlightthickness=0,
            exportselection=False,
        )
        self.ac_listbox.pack(fill="both", expand=True)

        # Keyboard & mouse bindings
        self.query_entry.bind("<KeyRelease>", self._on_key_release)
        self.query_entry.bind("<Down>", self._on_ac_down)
        self.query_entry.bind("<Up>", self._on_ac_up)
        self.query_entry.bind("<Tab>", self._on_ac_tab)
        self.query_entry.bind("<Return>", self._on_entry_return)
        self.query_entry.bind("<Escape>", lambda _: self._hide_autocomplete())
        self.query_entry.bind("<FocusOut>", self._on_entry_focus_out)

        self.ac_listbox.bind("<Button-1>", self._on_ac_click)
        self.ac_listbox.bind("<Motion>", self._on_ac_hover)
        self.root.bind("<Configure>", lambda _: self._hide_autocomplete())

    def _on_key_release(self, event):
        if event.keysym in ("Up", "Down", "Left", "Right", "Return", "Escape", "Tab", "Shift_L", "Shift_R", "Control_L", "Control_R"):
            return
        if self.ac_after_id is not None:
            self.root.after_cancel(self.ac_after_id)
        self.ac_after_id = self.root.after(100, self._update_autocomplete)

    def _update_autocomplete(self):
        self.ac_after_id = None
        if self.db_conn is None:
            return

        raw_text = self.query_var.get()
        if not raw_text or raw_text.endswith(" "):
            self._hide_autocomplete()
            return

        # Split so multi-word queries autocomplete the word currently being typed
        parts = raw_text.rsplit(" ", 1)
        if len(parts) == 2:
            prefix_context, current_word = parts[0] + " ", parts[1]
        else:
            prefix_context, current_word = "", parts[0]

        clean_prefix = "".join(c for c in current_word.lower() if c.isalpha())
        if len(clean_prefix) < 2:
            self._hide_autocomplete()
            return

        # Non-blocking lock check so typing never stalls while a search runs
        if not self.db_lock.acquire(blocking=False):
            return

        try:
            next_prefix = clean_prefix[:-1] + chr(ord(clean_prefix[-1]) + 1)
            cur = self.db_conn.cursor()
            cur.execute(
                "SELECT term, idf FROM terms WHERE term >= ? AND term < ? LIMIT 60;",
                (clean_prefix, next_prefix),
            )
            rows = cur.fetchall()
        except Exception:
            rows = []
        finally:
            self.db_lock.release()

        if not rows:
            self._hide_autocomplete()
            return

        # Lower IDF = higher document frequency (more common academic words first)
        rows.sort(key=lambda r: (r[1], len(r[0])))
        suggestions = [prefix_context + term for term, _ in rows[:8]]

        # Hide if the only suggestion is identical to what's already typed
        if len(suggestions) == 1 and suggestions[0].lower() == raw_text.lower():
            self._hide_autocomplete()
            return

        self._show_autocomplete(suggestions)

    def _show_autocomplete(self, suggestions):
        self.ac_listbox.delete(0, "end")
        for item in suggestions:
            self.ac_listbox.insert("end", item)

        self.query_entry.update_idletasks()
        x = self.query_entry.winfo_rootx()
        y = self.query_entry.winfo_rooty() + self.query_entry.winfo_height() + 2
        width = self.query_entry.winfo_width()
        row_h = 24
        height = min(len(suggestions), 8) * row_h + 4

        self.ac_popup.geometry(f"{width}x{height}+{x}+{y}")
        self.ac_popup.deiconify()
        self.ac_popup.lift()
        self.ac_visible = True

    def _hide_autocomplete(self):
        if self.ac_visible:
            self.ac_popup.withdraw()
            self.ac_visible = False

    def _on_entry_focus_out(self, _event):
        self.root.after(150, self._check_focus_and_hide)

    def _check_focus_and_hide(self):
        focused = self.root.focus_get()
        if focused not in (self.query_entry, self.ac_listbox):
            self._hide_autocomplete()

    def _on_ac_down(self, _event):
        if not self.ac_visible:
            return
        size = self.ac_listbox.size()
        if size == 0:
            return
        sel = self.ac_listbox.curselection()
        idx = 0 if not sel else min(sel[0] + 1, size - 1)
        self.ac_listbox.selection_clear(0, "end")
        self.ac_listbox.selection_set(idx)
        self.ac_listbox.activate(idx)
        return "break"

    def _on_ac_up(self, _event):
        if not self.ac_visible:
            return
        sel = self.ac_listbox.curselection()
        if not sel:
            return "break"
        idx = max(sel[0] - 1, 0)
        self.ac_listbox.selection_clear(0, "end")
        self.ac_listbox.selection_set(idx)
        self.ac_listbox.activate(idx)
        return "break"

    def _on_ac_hover(self, event):
        idx = self.ac_listbox.nearest(event.y)
        if 0 <= idx < self.ac_listbox.size():
            self.ac_listbox.selection_clear(0, "end")
            self.ac_listbox.selection_set(idx)

    def _on_ac_click(self, event):
        idx = self.ac_listbox.nearest(event.y)
        if 0 <= idx < self.ac_listbox.size():
            chosen = self.ac_listbox.get(idx)
            self._apply_autocomplete(chosen, run_search=True)
        return "break"

    def _on_ac_tab(self, _event):
        if not self.ac_visible or self.ac_listbox.size() == 0:
            return
        sel = self.ac_listbox.curselection()
        idx = sel[0] if sel else 0
        self._apply_autocomplete(self.ac_listbox.get(idx) + " ", run_search=False)
        return "break"

    def _on_entry_return(self, _event):
        if self.ac_visible:
            sel = self.ac_listbox.curselection()
            if sel:
                self._apply_autocomplete(self.ac_listbox.get(sel[0]), run_search=True)
                return "break"
        self._hide_autocomplete()
        self.start_search()
        return "break"

    def _apply_autocomplete(self, text, run_search=False):
        self._hide_autocomplete()
        self.query_var.set(text)
        self.query_entry.icursor("end")
        self.query_entry.focus_set()
        if run_search:
            self.start_search()

    # --- Database & Search Logic ----------------------------------------------

    def _connect_db(self):
        with self.db_lock:
            if self.db_conn is not None:
                try:
                    self.db_conn.close()
                except Exception:
                    pass
                self.db_conn = None

            if not os.path.exists(self.db_path):
                self.db_info_var.set(f"Index not found at: {self.db_path}")
                return

            try:
                conn = sqlite3.connect(self.db_path, check_same_thread=False)
                conn.execute("PRAGMA cache_size = -256000;")
                conn.execute("PRAGMA mmap_size = 1073741824;")
                conn.execute("PRAGMA temp_store = MEMORY;")
                self.db_conn = conn

                cur = conn.cursor()
                cur.execute("SELECT MAX(doc_id) FROM documents;")
                doc_count = cur.fetchone()[0] or 0
                cur.execute("SELECT COUNT(*) FROM terms;")
                term_count = cur.fetchone()[0] or 0

                size_mb = os.path.getsize(self.db_path) / (1024 ** 2)
                self.db_info_var.set(
                    f"Index: {os.path.basename(self.db_path)} ({size_mb:,.1f} MB)  |  "
                    f"~{doc_count:,} documents  |  {term_count:,} unique terms"
                )
            except Exception as exc:
                self.db_info_var.set(f"Error reading database: {exc}")

    def _choose_db(self):
        chosen = filedialog.askopenfilename(
            title="Select SQLite Inverted Index",
            filetypes=[("SQLite Database", "*.db"), ("All Files", "*.*")],
        )
        if chosen:
            self.db_path = chosen
            possible_docs = os.path.join(os.path.dirname(chosen), "crawled_docs")
            if os.path.isdir(possible_docs):
                self.docs_dir = possible_docs
            self._connect_db()

    def preprocess_query(self, text):
        tokens = [t for t in word_tokenize(text.lower()) if t.isalpha()]
        tokens = [t for t in tokens if t not in self.stopwords]
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def expand_query(self, query_tokens, max_synonyms=2):
        synonyms = []
        for t in query_tokens:
            found = set()
            for syn in wordnet.synsets(t):
                for lemma in syn.lemmas():
                    for w in lemma.name().lower().replace("_", " ").split():
                        if w.isalpha() and w != t and w not in self.stopwords:
                            found.add(w)
            synonyms.extend(sorted(found)[:max_synonyms])
        return synonyms

    def start_search(self):
        self._hide_autocomplete()
        query = self.query_var.get().strip()
        if not query:
            return
        if self.db_conn is None:
            messagebox.showerror("Missing Index", f"Could not open:\n{self.db_path}")
            return

        self.search_btn.configure(state="disabled")
        self.status_var.set(f'Searching for "{query}"...')

        thread = threading.Thread(
            target=self._run_search_worker,
            args=(query, self.topk_var.get(), self.phrase_var.get(), self.expansion_var.get()),
            daemon=True,
        )
        thread.start()

    def _run_search_worker(self, query, top_k, use_phrase, use_expansion):
        t0 = time.perf_counter()
        try:
            q_tokens = self.preprocess_query(query)
            if not q_tokens:
                self.root.after(0, self._display_results, [], 0.0)
                return

            with self.db_lock:
                cur = self.db_conn.cursor()

                unique_terms = list(set(q_tokens))
                cur.execute(
                    f"SELECT term, idf FROM terms WHERE term IN ({','.join('?' for _ in unique_terms)});",
                    unique_terms,
                )
                idf_local = dict(cur.fetchall())

                q_tf = defaultdict(int)
                for t in q_tokens:
                    q_tf[t] += 1
                q_vec = {t: tf * idf_local[t] for t, tf in q_tf.items() if idf_local.get(t, 0.0) > 0}
                norm_q = math.sqrt(sum(w * w for w in q_vec.values()))

                base_dots = defaultdict(float)
                if q_vec:
                    cur.execute(
                        f"SELECT term, doc_id, tf FROM postings WHERE term IN ({','.join('?' for _ in q_vec)});",
                        list(q_vec.keys()),
                    )
                    for term, doc_id, tf in cur.fetchall():
                        base_dots[doc_id] += q_vec[term] * (tf * idf_local[term])

                syn_dots = defaultdict(float)
                norm_syn = 0.0
                if use_expansion:
                    syn_tokens = self.expand_query(q_tokens)
                    if syn_tokens:
                        cur.execute(
                            f"SELECT term, idf FROM terms WHERE term IN ({','.join('?' for _ in set(syn_tokens))});",
                            list(set(syn_tokens)),
                        )
                        syn_idf = dict(cur.fetchall())
                        syn_vec = {
                            t: EXPANSION_WEIGHT * syn_idf[t]
                            for t in syn_tokens
                            if syn_idf.get(t, 0.0) > 0
                        }
                        norm_syn = math.sqrt(sum(w * w for w in syn_vec.values()))

                        if syn_vec and norm_syn > 0:
                            cur.execute(
                                f"SELECT term, doc_id, tf FROM postings WHERE term IN ({','.join('?' for _ in syn_vec)});",
                                list(syn_vec.keys()),
                            )
                            for term, doc_id, tf in cur.fetchall():
                                syn_dots[doc_id] += syn_vec[term] * (tf * syn_idf[term])

                candidate_ids = list(set(base_dots.keys()) | set(syn_dots.keys()))
                if not candidate_ids:
                    self.root.after(0, self._display_results, [], time.perf_counter() - t0)
                    return

                doc_meta = {}
                for i in range(0, len(candidate_ids), 900):
                    chunk = candidate_ids[i : i + 900]
                    cur.execute(
                        f"SELECT doc_id, title, url, snippet, norm FROM documents WHERE doc_id IN ({','.join('?' for _ in chunk)});",
                        chunk,
                    )
                    for row in cur.fetchall():
                        doc_meta[row[0]] = row

                prelim = []
                for doc_id in candidate_ids:
                    if doc_id not in doc_meta:
                        continue
                    _, title, url, snippet, norm_d = doc_meta[doc_id]
                    if norm_d == 0:
                        continue
                    base_score = (base_dots[doc_id] / (norm_q * norm_d)) if norm_q > 0 else 0.0
                    extra_score = (syn_dots[doc_id] / (norm_syn * norm_d)) if norm_syn > 0 else 0.0
                    prelim.append((base_score + extra_score, doc_id, title, url, snippet, base_score, extra_score))

                prelim.sort(key=lambda x: -x[0])
                shortlist = prelim[: max(top_k * 3, PHRASE_CANDIDATE_CAP)]

                doc_positions = defaultdict(dict)
                if use_phrase and len(q_tokens) >= 2 and shortlist:
                    short_ids = [item[1] for item in shortlist if item[5] > 0]
                    if short_ids:
                        t_placeholders = ",".join("?" for _ in q_vec)
                        d_placeholders = ",".join("?" for _ in short_ids)
                        cur.execute(
                            f"SELECT term, doc_id, positions FROM postings "
                            f"WHERE term IN ({t_placeholders}) AND doc_id IN ({d_placeholders});",
                            list(q_vec.keys()) + short_ids,
                        )
                        for term, doc_id, pos_json in cur.fetchall():
                            doc_positions[doc_id][term] = json.loads(pos_json)

            results = []
            for prelim_score, doc_id, title, url, snippet, base_score, extra_score in shortlist:
                has_phrase = False
                if use_phrase and base_score > 0 and doc_id in doc_positions:
                    for a, b in zip(q_tokens, q_tokens[1:]):
                        pos_a = doc_positions[doc_id].get(a, [])
                        pos_b = set(doc_positions[doc_id].get(b, []))
                        if any(p + 1 in pos_b for p in pos_a):
                            has_phrase = True
                            break

                total = prelim_score * (1 + PHRASE_BONUS) if has_phrase else prelim_score
                results.append({
                    "doc_id": doc_id,
                    "filename": f"doc_{doc_id:07d}.json",
                    "title": title,
                    "url": url,
                    "snippet": snippet,
                    "score": total,
                    "base": base_score,
                    "expansion": extra_score,
                    "phrase": has_phrase,
                })

            results.sort(key=lambda x: -x["score"])
            elapsed = time.perf_counter() - t0
            self.root.after(0, self._display_results, results[:top_k], elapsed)

        except Exception as exc:
            self.root.after(0, self._handle_search_error, str(exc))

    def _display_results(self, results, elapsed):
        self.search_btn.configure(state="normal")
        self.tree.delete(*self.tree.get_children())
        self.results_cache.clear()

        for rank, item in enumerate(results, start=1):
            iid = str(item["doc_id"])
            self.results_cache[iid] = item

            details = f"base {item['base']:.3f}"
            if item["expansion"] > 0:
                details += f" + syn {item['expansion']:.3f}"
            if item["phrase"]:
                details += " ×1.5"

            self.tree.insert(
                "",
                "end",
                iid=iid,
                values=(rank, item["filename"], f"{item['score']:.4f}", details, item["title"]),
            )

        self.status_var.set(f"Found {len(results)} results in {elapsed:.3f} seconds.")

        children = self.tree.get_children()
        if children:
            self.tree.selection_set(children[0])

    def _handle_search_error(self, msg):
        self.search_btn.configure(state="normal")
        self.status_var.set("Search error.")
        messagebox.showerror("Search Error", msg)

    def _on_select_result(self, _event):
        selected = self.tree.selection()
        if not selected:
            return
        item = self.results_cache.get(selected[0])
        if not item:
            return

        self.doc_title_var.set(f"{item['title']}  ({item['filename']})")
        self.current_url = item["url"] or ""
        self.open_url_btn.configure(state="normal" if self.current_url else "disabled")

        full_text = item["snippet"]
        json_path = os.path.join(self.docs_dir, item["filename"])
        if os.path.exists(json_path):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    doc_data = json.load(f)
                    raw = doc_data.get("text", full_text)
                    formatted = raw.replace(". ", ".\n\n")
                    if len(formatted) > 20000:
                        formatted = formatted[:20000] + "\n\n[... Preview truncated at 20,000 characters ...]"
                    full_text = formatted
            except Exception:
                pass

        self.preview_text.configure(state="normal")
        self.preview_text.delete("1.0", "end")
        if self.current_url:
            self.preview_text.insert("end", f"Source: {self.current_url}\n" + "-" * 70 + "\n\n")
        self.preview_text.insert("end", full_text)
        self.preview_text.configure(state="disabled")

    def _open_url(self):
        if self.current_url:
            webbrowser.open(self.current_url)

    def _on_close(self):
        with self.db_lock:
            if self.db_conn is not None:
                try:
                    self.db_conn.close()
                except Exception:
                    pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = AcademicSearchGUI(root)
    root.mainloop()
