"""
build_semantic_index.py
-----------------------
Run this once to build the LSA vectors:

    python build_semantic_index.py

It reads academic_index.db and writes semantic_index.npz next to it.
The app can also build it for you from the sidebar button, so this script is
only here in case you prefer the command line.

You only need to run it again if you rebuild the index with ENGIN.ipynb.
"""

import argparse

from search_engine import build_semantic_index

parser = argparse.ArgumentParser(description="Build the LSA vectors for semantic search.")
parser.add_argument("--db", default="academic_index.db", help="path to the SQLite index")
parser.add_argument("--out", default="semantic_index.npz", help="where to save the vectors")
parser.add_argument("--components", type=int, default=120,
                    help="number of latent dimensions (more = finer, slower)")
args = parser.parse_args()

build_semantic_index(args.db, args.out, n_components=args.components)
