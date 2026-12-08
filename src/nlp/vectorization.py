"""
NLP Text Vectorization Module for CropGuard AI.

Computers cannot understand raw text directly, so we convert agriculture
sentences into numbers (vectors). This module demonstrates 6 core
text vectorization concepts using Scikit-learn.
"""

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def _validate_documents(documents: list[str]) -> list[str]:
    """
    Validate a list of sentences and remove empty or whitespace-only entries.

    Returns an empty list if input is None or contains no usable text.
    """
    if documents is None:
        return []
    if not isinstance(documents, (list, tuple)):
        raise TypeError(
            f"Expected documents as a list or tuple of strings, got {type(documents).__name__}."
        )
    return [doc.strip() for doc in documents if isinstance(doc, str) and doc.strip()]


def _fit_vectorizer(documents: list[str], vectorizer_class):
    """
    Shared helper that fits a Scikit-learn vectorizer on valid documents.

    Returns (fitted_vectorizer, sparse_matrix) or (None, None) if input is empty.
    """
    valid_docs = _validate_documents(documents)
    if not valid_docs:
        return None, None

    vectorizer = vectorizer_class()
    matrix = vectorizer.fit_transform(valid_docs)
    return vectorizer, matrix


# ---------------------------------------------------------------------------
# 1. Bag of Words using CountVectorizer
# ---------------------------------------------------------------------------
def create_bag_of_words(documents: list[str]):
    """
    Build a Bag of Words (BoW) model using CountVectorizer.

    Why: Counts how many times each word appears in each sentence, turning
    text into simple word-count numbers.
    """
    try:
        return _fit_vectorizer(documents, CountVectorizer)
    except Exception as error:
        print(f"[Error in create_bag_of_words]: {error}")
        return None, None


# ---------------------------------------------------------------------------
# 2. TF-IDF using TfidfVectorizer
# ---------------------------------------------------------------------------
def create_tfidf(documents: list[str]):
    """
    Build a TF-IDF (Term Frequency-Inverse Document Frequency) model.

    Why: Gives higher scores to important, specific words (like 'irrigation'
    or 'blight') and lower scores to very common words (like 'need' or 'for').
    """
    try:
        return _fit_vectorizer(documents, TfidfVectorizer)
    except Exception as error:
        print(f"[Error in create_tfidf]: {error}")
        return None, None


# ---------------------------------------------------------------------------
# 3. Vocabulary Extraction
# ---------------------------------------------------------------------------
def extract_vocabulary(vectorizer) -> dict[str, int]:
    """
    Extract the learned word-to-column-index dictionary from a fitted vectorizer.

    Example: {'affect': 0, 'crops': 5, ...} where each number is the word's
    column position in the matrix.
    """
    try:
        if vectorizer is None or not hasattr(vectorizer, "vocabulary_"):
            return {}
        # Sort alphabetically so the output is easy for beginners to read.
        return dict(sorted(vectorizer.vocabulary_.items()))
    except Exception as error:
        print(f"[Error in extract_vocabulary]: {error}")
        return {}


# ---------------------------------------------------------------------------
# 4. Document-Term Matrix
# ---------------------------------------------------------------------------
def get_document_term_matrix(matrix) -> np.ndarray:
    """
    Convert a sparse Scikit-learn matrix into a readable 2D NumPy table.

    Rows represent sentences (documents), and columns represent words (terms).
    """
    try:
        if matrix is None:
            return np.array([])
        return matrix.toarray()
    except Exception as error:
        print(f"[Error in get_document_term_matrix]: {error}")
        return np.array([])


# ---------------------------------------------------------------------------
# 5. Feature Extraction
# ---------------------------------------------------------------------------
def extract_features(vectorizer) -> list[str]:
    """
    Extract the ordered list of feature names (all unique words learned).

    Why: Each feature name matches one column in the document-term matrix.
    """
    try:
        if vectorizer is None or not hasattr(vectorizer, "get_feature_names_out"):
            return []
        return vectorizer.get_feature_names_out().tolist()
    except Exception as error:
        print(f"[Error in extract_features]: {error}")
        return []


# ---------------------------------------------------------------------------
# 6. Transform New Farmer Queries into Vectors
# ---------------------------------------------------------------------------
def transform_query(vectorizer, query: str) -> np.ndarray:
    """
    Convert a brand-new farmer question into a numeric vector using an
    already-fitted vectorizer (without refitting/changing the vocabulary).

    Why: Machine learning models need new user questions in the exact same
    column format used during training.
    """
    try:
        if vectorizer is None or not hasattr(vectorizer, "transform"):
            return np.array([])
        if query is None or not isinstance(query, str) or not query.strip():
            return np.array([])

        # transform() expects a list of strings, so we wrap [query].
        query_sparse = vectorizer.transform([query.strip()])
        return query_sparse.toarray()[0]
    except Exception as error:
        print(f"[Error in transform_query]: {error}")
        return np.array([])


def main() -> None:
    """Run all 6 NLP vectorization demonstrations on agriculture sentences."""
    # 10 agriculture-related sentences for CropGuard AI
    agriculture_sentences = [
        "Farmers need water for healthy crops.",
        "Tomato plants need proper irrigation.",
        "Crop diseases affect plant growth.",
        "Nitrogen fertilizer improves soil fertility.",
        "Leaf blight causes brown spots on tomato leaves.",
        "Pesticides protect wheat crops from insects.",
        "Rice fields require steady monsoon rainfall.",
        "Organic compost enriches soil nutrients naturally.",
        "Fungal infection damages potato leaves quickly.",
        "Good soil moisture supports strong seed germination.",
    ]

    print("=" * 75)
    print("CropGuard AI - NLP Text Vectorization Practicals")
    print("=" * 75)
    print("Agriculture Corpus (10 sentences):")
    for idx, sentence in enumerate(agriculture_sentences, start=1):
        print(f"  {idx:2d}. {sentence}")
    print()

    # 1. Bag of Words
    bow_vectorizer, bow_sparse = create_bag_of_words(agriculture_sentences)
    bow_matrix = get_document_term_matrix(bow_sparse)

    # 2. TF-IDF
    tfidf_vectorizer, tfidf_sparse = create_tfidf(agriculture_sentences)
    tfidf_matrix = get_document_term_matrix(tfidf_sparse)

    # 3. Vocabulary Extraction
    vocabulary = extract_vocabulary(bow_vectorizer)
    print(f"1 & 3. Vocabulary Extracted ({len(vocabulary)} unique words):")
    print(f"  {vocabulary}\n")

    # 4. Feature Extraction
    feature_names = extract_features(bow_vectorizer)
    print(f"5. Feature Names ({len(feature_names)} features):")
    print(f"  {feature_names}\n")

    # 5. Document-Term Matrix (Bag of Words)
    print(f"4a. Bag of Words Document-Term Matrix (shape: {bow_matrix.shape}):")
    print(bow_matrix)
    print()

    # 6. Document-Term Matrix (TF-IDF)
    print(f"2 & 4b. TF-IDF Document-Term Matrix (shape: {tfidf_matrix.shape}, rounded):")
    print(np.round(tfidf_matrix, 3))
    print()

    # 7. Transform a new farmer query into vectors
    farmer_query = "My tomato plants have leaf diseases and need water."
    print("-" * 75)
    print(f"6. Transforming New Farmer Query:\n  Query: \"{farmer_query}\"\n")

    bow_query_vec = transform_query(bow_vectorizer, farmer_query)
    tfidf_query_vec = transform_query(tfidf_vectorizer, farmer_query)

    print(f"  BoW Query Vector (shape: {bow_query_vec.shape}):")
    print(f"  {bow_query_vec}\n")

    print(f"  TF-IDF Query Vector (shape: {tfidf_query_vec.shape}, rounded):")
    print(f"  {np.round(tfidf_query_vec, 3)}\n")

    # Show which learned words appeared in the farmer query
    matched_bow = {
        word: int(val)
        for word, val in zip(feature_names, bow_query_vec)
        if val > 0
    }
    matched_tfidf = {
        word: round(float(val), 3)
        for word, val in zip(feature_names, tfidf_query_vec)
        if val > 0
    }
    print(f"  Matched Query Words (BoW counts):    {matched_bow}")
    print(f"  Matched Query Words (TF-IDF scores): {matched_tfidf}\n")

    # Empty input handling check
    print("-" * 75)
    print("Empty Input Handling Check:")
    empty_vec, empty_mat = create_bag_of_words([])
    print(f"  create_bag_of_words([])             -> vectorizer={empty_vec}, matrix={empty_mat}")
    print(f"  extract_vocabulary(None)            -> {extract_vocabulary(None)}")
    print(f"  extract_features(None)              -> {extract_features(None)}")
    print(f"  transform_query(bow_vectorizer, '') -> {transform_query(bow_vectorizer, '')}")
    print("=" * 75)


if __name__ == "__main__":
    main()
