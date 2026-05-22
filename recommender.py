"""
recommender.py
--------------
Core AI recommendation engine.
Uses TF-IDF vectorization + Cosine Similarity on book metadata
(title, genre, description, author) to find similar books.
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os


# ── Load & clean dataset ──────────────────────────────────────────────────────

def load_books(csv_path: str = "data/books.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.fillna("", inplace=True)
    # Combine relevant fields into one "soup" for TF-IDF
    df["soup"] = (
        df["title"] + " " +
        df["author"] + " " +
        df["genre"] + " " +
        df["description"]
    )
    return df


# ── Build TF-IDF matrix ───────────────────────────────────────────────────────

def build_model(df: pd.DataFrame):
    tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_matrix = tfidf.fit_transform(df["soup"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df["title"].str.lower())
    return cosine_sim, indices


# ── Recommend by title ────────────────────────────────────────────────────────

def recommend_by_title(title: str, df: pd.DataFrame, cosine_sim, indices, top_n: int = 6):
    title_lower = title.strip().lower()

    # Fuzzy match if exact not found
    if title_lower not in indices:
        matches = [t for t in indices.index if title_lower in t]
        if not matches:
            return []
        title_lower = matches[0]

    idx = indices[title_lower]
    if isinstance(idx, pd.Series):
        idx = idx.iloc[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [s for s in sim_scores if s[0] != idx][:top_n]

    book_indices = [s[0] for s in sim_scores]
    scores = [round(float(s[1]), 3) for s in sim_scores]

    results = df.iloc[book_indices][["title", "author", "genre", "year", "rating", "description"]].copy()
    results["similarity"] = scores
    return results.to_dict(orient="records")


# ── Recommend by genre ────────────────────────────────────────────────────────

def recommend_by_genre(genre: str, df: pd.DataFrame, top_n: int = 8):
    genre_lower = genre.strip().lower()
    filtered = df[df["genre"].str.lower().str.contains(genre_lower)]
    filtered = filtered.sort_values("rating", ascending=False).head(top_n)
    return filtered[["title", "author", "genre", "year", "rating", "description"]].to_dict(orient="records")


# ── Search books ──────────────────────────────────────────────────────────────

def search_books(query: str, df: pd.DataFrame, top_n: int = 8):
    query_lower = query.strip().lower()
    mask = (
        df["title"].str.lower().str.contains(query_lower) |
        df["author"].str.lower().str.contains(query_lower) |
        df["genre"].str.lower().str.contains(query_lower)
    )
    results = df[mask].head(top_n)
    return results[["title", "author", "genre", "year", "rating", "description"]].to_dict(orient="records")


# ── Singleton model ───────────────────────────────────────────────────────────

_df = None
_cosine_sim = None
_indices = None


def get_model():
    global _df, _cosine_sim, _indices
    if _df is None:
        _df = load_books()
        _cosine_sim, _indices = build_model(_df)
    return _df, _cosine_sim, _indices