"""
RAG retriever for the WhatsApp Lead Triage Agent.

Two backends are available:

  - "tfidf"  (default): scikit-learn TF-IDF + cosine similarity.
             No model downloads required, works fully offline.
             Good enough for a small, well-described listings dataset
             where queries share vocabulary with the listing text
             (prices, locations, bedroom counts, amenities).

  - "chroma": ChromaDB + Sentence Transformers semantic embeddings.
             Higher quality semantic matching (handles paraphrasing,
             synonyms), but requires downloading the embedding model
             from huggingface.co on first run - needs internet access.

Switch backends via the RETRIEVER_BACKEND env var or the `backend`
argument to search_listings(). Defaults to "tfidf" so the project
runs out of the box in restricted/offline environments, while still
demonstrating the semantic-embedding pipeline for environments that
support it (e.g. local dev, Streamlit Cloud, GitHub Actions).
"""

import json
import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

LISTINGS_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "listings", "listings.json"
)
CHROMA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "chroma_db")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULT_BACKEND = os.environ.get("RETRIEVER_BACKEND", "tfidf")


def _listing_to_document(listing: dict) -> str:
    amenities = ", ".join(listing["amenities"])
    return (
        f"{listing['title']}. Type: {listing['type']}. "
        f"Bedrooms: {listing['bedrooms']}, Bathrooms: {listing['bathrooms']}, "
        f"Size: {listing['size_sqft']} sqft. "
        f"Price: AED {listing['price_aed']:,}. "
        f"Location: {listing['location']}. "
        f"Status: {listing['status']}. "
        f"Amenities: {amenities}. "
        f"Payment plan: {listing['payment_plan']}. "
        f"Service charge: AED {listing['service_charge_aed_per_year']:,} per year. "
        f"Description: {listing['description']}"
    )


def _load_listings() -> list[dict]:
    with open(LISTINGS_PATH, "r") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# TF-IDF backend (default, no downloads)
# ---------------------------------------------------------------------------

_tfidf_cache = {}


def _build_tfidf_index():
    if "vectorizer" in _tfidf_cache:
        return _tfidf_cache

    listings = _load_listings()
    documents = [_listing_to_document(listing) for listing in listings]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents)

    _tfidf_cache.update(
        {
            "vectorizer": vectorizer,
            "matrix": matrix,
            "listings": listings,
            "documents": documents,
        }
    )
    return _tfidf_cache


def _search_tfidf(query: str, n_results: int) -> list[dict]:
    cache = _build_tfidf_index()
    query_vec = cache["vectorizer"].transform([query])
    similarities = cosine_similarity(query_vec, cache["matrix"])[0]

    ranked_indices = similarities.argsort()[::-1][:n_results]

    matches = []
    for idx in ranked_indices:
        listing = cache["listings"][idx]
        matches.append(
            {
                "id": listing["id"],
                "document": cache["documents"][idx],
                "metadata": {
                    "title": listing["title"],
                    "price_aed": listing["price_aed"],
                    "location": listing["location"],
                    "status": listing["status"],
                },
                "distance": float(1 - similarities[idx]),
            }
        )
    return matches


# ---------------------------------------------------------------------------
# ChromaDB + Sentence Transformers backend (requires internet on first run)
# ---------------------------------------------------------------------------


def _build_chroma_index(force_rebuild: bool = False):
    import chromadb
    from chromadb.utils import embedding_functions

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    collection_name = "listings"

    if force_rebuild:
        try:
            client.delete_collection(collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name, embedding_function=embedding_fn
    )

    if collection.count() == 0:
        listings = _load_listings()
        documents = [_listing_to_document(listing) for listing in listings]
        ids = [listing["id"] for listing in listings]
        metadatas = [
            {
                "title": listing["title"],
                "price_aed": listing["price_aed"],
                "location": listing["location"],
                "status": listing["status"],
            }
            for listing in listings
        ]
        collection.add(documents=documents, ids=ids, metadatas=metadatas)

    return collection


def _search_chroma(query: str, n_results: int) -> list[dict]:
    collection = _build_chroma_index()
    results = collection.query(query_texts=[query], n_results=n_results)

    matches = []
    for i in range(len(results["ids"][0])):
        matches.append(
            {
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )
    return matches


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------


def search_listings(query: str, n_results: int = 2, backend: str = None) -> list[dict]:
    """
    Searches the listings dataset for the most relevant entries given a
    free-text query (typically derived from the lead's message).

    Returns a list of dicts with: id, document, metadata, distance
    (lower distance = better match), sorted best-first.
    """
    backend = backend or DEFAULT_BACKEND

    if backend == "chroma":
        return _search_chroma(query, n_results)
    elif backend == "tfidf":
        return _search_tfidf(query, n_results)
    else:
        raise ValueError(f"Unknown retriever backend: {backend}")


def get_listing_by_id(listing_id: str) -> dict | None:
    for listing in _load_listings():
        if listing["id"] == listing_id:
            return listing
    return None


if __name__ == "__main__":
    print(f"Using retriever backend: {DEFAULT_BACKEND}\n")

    test_queries = [
        "2 bedroom apartment with sea view in Marina",
        "cheap studio near downtown",
        "villa with private pool and garden",
    ]
    for q in test_queries:
        print(f"Query: {q}")
        for match in search_listings(q, n_results=2):
            print(
                f"  -> {match['metadata']['title']} "
                f"(AED {match['metadata']['price_aed']:,}, distance={match['distance']:.3f})"
            )
        print()
