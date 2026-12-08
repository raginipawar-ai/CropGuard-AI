"""
Intelligent NLP Farmer Assistant Module for CropGuard AI.

This module integrates all five CropGuard AI NLP components:
  1. text_preprocessing.py    -> Cleans and normalizes farmer questions
  2. vectorization.py         -> Extracts matched TF-IDF query keywords
  3. intent_classifier.py     -> Predicts the farmer's query intent (reuses saved model)
  4. sentiment_analysis.py    -> Analyzes farmer feedback sentiment (reuses saved model)
  5. information_retrieval.py -> Finds the best matching agriculture FAQ & answer
"""

from pathlib import Path
import sys

import joblib

# Ensure the CropGuard-AI root folder is on sys.path so running
# `python src\nlp\farmer_assistant.py` works directly on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.information_retrieval import (
    DEFAULT_SIMILARITY_THRESHOLD,
    build_faq_index,
    search_answer,
)
from src.nlp.intent_classifier import (
    MODEL_PATH as INTENT_MODEL_PATH,
    VECTORIZER_PATH as INTENT_VECTORIZER_PATH,
    predict_intent,
)
from src.nlp.sentiment_analysis import (
    MODEL_PATH as SENTIMENT_MODEL_PATH,
    VECTORIZER_PATH as SENTIMENT_VECTORIZER_PATH,
    analyze_sentiment,
)
from src.nlp.text_preprocessing import (
    apply_lemmatization,
    clean_text,
    remove_punctuation,
    remove_stopwords,
    to_lowercase,
    tokenize_words,
)
from src.nlp.vectorization import extract_features, transform_query

# Cache loaded models and the FAQ index so repeated queries run fast
# without re-loading files or training duplicate models.
_RESOURCES_CACHE: dict | None = None


def _load_assistant_resources() -> dict:
    """
    Load pre-trained joblib models from models/ and build the FAQ search index once.

    Raises no crashes if a saved model is missing; instead records a warning.
    """
    global _RESOURCES_CACHE
    if _RESOURCES_CACHE is not None:
        return _RESOURCES_CACHE

    resources = {
        "intent_model": None,
        "intent_vectorizer": None,
        "sentiment_model": None,
        "sentiment_vectorizer": None,
        "faq_index": build_faq_index(),
        "warnings": [],
    }

    if INTENT_MODEL_PATH.exists() and INTENT_VECTORIZER_PATH.exists():
        resources["intent_model"] = joblib.load(INTENT_MODEL_PATH)
        resources["intent_vectorizer"] = joblib.load(INTENT_VECTORIZER_PATH)
    else:
        resources["warnings"].append(
            "Saved intent model/vectorizer not found in models/. "
            "Run src/nlp/intent_classifier.py first."
        )

    if SENTIMENT_MODEL_PATH.exists() and SENTIMENT_VECTORIZER_PATH.exists():
        resources["sentiment_model"] = joblib.load(SENTIMENT_MODEL_PATH)
        resources["sentiment_vectorizer"] = joblib.load(SENTIMENT_VECTORIZER_PATH)
    else:
        resources["warnings"].append(
            "Saved sentiment model/vectorizer not found in models/. "
            "Run src/nlp/sentiment_analysis.py first."
        )

    _RESOURCES_CACHE = resources
    return resources


def preprocess_farmer_question(query: str) -> str:
    """
    Clean and preprocess a farmer's question using text_preprocessing.py.

    Steps: lowercase -> clean -> remove punctuation -> tokenize ->
           remove stopwords -> lemmatize -> join words.
    """
    if query is None or not isinstance(query, str) or not query.strip():
        return ""

    lowercased = to_lowercase(query)
    cleaned = clean_text(lowercased)
    no_punct = remove_punctuation(cleaned)
    tokens = tokenize_words(no_punct)
    filtered_tokens = remove_stopwords(tokens)
    lemmatized_tokens = apply_lemmatization(filtered_tokens)
    return " ".join(lemmatized_tokens).strip()


def _get_matched_keywords(faq_vectorizer, processed_text: str) -> list[str]:
    """
    Use vectorization.py helpers to list which known FAQ words/phrases
    appeared in the farmer's preprocessed query.
    """
    if not processed_text or faq_vectorizer is None:
        return []

    query_vector = transform_query(faq_vectorizer, processed_text)
    if query_vector.size == 0:
        return []

    feature_names = extract_features(faq_vectorizer)
    return [
        feature
        for feature, weight in zip(feature_names, query_vector)
        if weight > 0
    ]


def farmer_assistant(
    query: str,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> dict:
    """
    Process a farmer's question end-to-end and return structured NLP insights.

    Steps:
      1. Validate input (reject empty or non-string queries safely)
      2. Clean and preprocess the question
      3. Extract matched TF-IDF vocabulary features
      4. Predict query intent using the saved intent model
      5. Analyze sentiment using the saved sentiment model
      6. Retrieve the most relevant FAQ answer (or state clearly if none matches)
    """
    # Step 1: Handle invalid or empty input safely.
    if query is None or not isinstance(query, str):
        return {
            "valid": False,
            "query": query,
            "preprocessed_query": "",
            "matched_keywords": [],
            "intent": None,
            "intent_confidence": 0.0,
            "sentiment": None,
            "sentiment_confidence": 0.0,
            "faq_found": False,
            "faq_category": None,
            "matched_question": None,
            "similarity_score": 0.0,
            "answer": None,
            "message": "Invalid input: please enter your question as plain text.",
        }

    if not query.strip():
        return {
            "valid": False,
            "query": query,
            "preprocessed_query": "",
            "matched_keywords": [],
            "intent": None,
            "intent_confidence": 0.0,
            "sentiment": None,
            "sentiment_confidence": 0.0,
            "faq_found": False,
            "faq_category": None,
            "matched_question": None,
            "similarity_score": 0.0,
            "answer": None,
            "message": "Empty input: please type an agriculture question.",
        }

    # Step 2: Clean and preprocess the question.
    preprocessed = preprocess_farmer_question(query)
    if not preprocessed:
        return {
            "valid": False,
            "query": query,
            "preprocessed_query": "",
            "matched_keywords": [],
            "intent": None,
            "intent_confidence": 0.0,
            "sentiment": None,
            "sentiment_confidence": 0.0,
            "faq_found": False,
            "faq_category": None,
            "matched_question": None,
            "similarity_score": 0.0,
            "answer": None,
            "message": "No meaningful words found. Please ask a clear farming question.",
        }

    resources = _load_assistant_resources()

    # Step 3: Extract matched TF-IDF features from the FAQ vectorizer.
    faq_index = resources["faq_index"]
    matched_keywords = _get_matched_keywords(faq_index["vectorizer"], preprocessed)

    # Step 4: Predict farmer query intent using existing saved model.
    intent_result = predict_intent(
        query,
        model=resources["intent_model"],
        vectorizer=resources["intent_vectorizer"],
    )

    # Step 5: Analyze farmer sentiment using existing saved model.
    sentiment_result = analyze_sentiment(
        query,
        model=resources["sentiment_model"],
        vectorizer=resources["sentiment_vectorizer"],
    )

    # Step 6: Search the agriculture FAQ knowledge base.
    faq_result = search_answer(
        query,
        threshold=similarity_threshold,
        faq_index=faq_index,
    )

    if faq_result["found"]:
        answer_text = faq_result["answer"]
        status_message = "Relevant agriculture FAQ answer retrieved."
    else:
        # Unknown or out-of-scope query: do NOT guess or invent unsafe advice.
        answer_text = (
            "No relevant answer was found in the CropGuard AI FAQ knowledge base. "
            "Please try rephrasing with specific crop, soil, water, pest, or weather "
            "details, or consult a certified local agricultural extension officer."
        )
        status_message = faq_result["message"]

    return {
        "valid": True,
        "query": query.strip(),
        "preprocessed_query": preprocessed,
        "matched_keywords": matched_keywords,
        "intent": intent_result.get("intent"),
        "intent_confidence": intent_result.get("confidence", 0.0),
        "sentiment": sentiment_result.get("sentiment"),
        "sentiment_confidence": sentiment_result.get("confidence", 0.0),
        "faq_found": faq_result["found"],
        "faq_category": faq_result.get("category"),
        "matched_question": faq_result.get("matched_question"),
        "similarity_score": faq_result.get("similarity_score", 0.0),
        "answer": answer_text,
        "message": status_message,
    }


def display_response(response: dict) -> None:
    """Print the assistant's structured response in a beginner-friendly layout."""
    if not response["valid"]:
        print(f"  Input           : {response['query']!r}")
        print(f"  Notice          : {response['message']}\n")
        return

    intent_display = (
        f"{response['intent']} ({response['intent_confidence']:.2%})"
        if response["intent"]
        else "Unknown (no trained vocabulary match)"
    )
    sentiment_display = (
        f"{response['sentiment']} ({response['sentiment_confidence']:.2%})"
        if response["sentiment"]
        else "Unknown"
    )

    print(f"  Farmer Question : {response['query']}")
    print(f"  Preprocessed    : {response['preprocessed_query']}")
    print(f"  Matched Words   : {response['matched_keywords']}")
    print(f"  Predicted Intent: {intent_display}")
    print(f"  Sentiment       : {sentiment_display}")
    print(f"  Similarity Score: {response['similarity_score']:.4f}")

    if response["faq_found"]:
        print(f"  FAQ Category    : {response['faq_category']}")
        print(f"  Matched FAQ     : {response['matched_question']}")
    else:
        print("  Matched FAQ     : None (below similarity threshold)")

    print(f"  Answer          : {response['answer']}\n")


def run_sample_queries() -> None:
    """Run 12 sample farmer questions (including unknown and empty edge cases)."""
    sample_questions = [
        "Dark brown spots and yellow rings are spreading on my tomato leaves!",
        "When is the best time of day to irrigate crops to save water?",
        "What do the N, P, and K numbers mean on a fertilizer bag?",
        "How should I collect a soil sample from my field for lab testing?",
        "Which crops grow best in areas with low rainfall or drought?",
        "Should I avoid spraying pesticides when strong winds are blowing?",
        "How can I manage aphids attacking my vegetable plants?",
        "Why is white salt crust forming on my irrigated soil surface?",
        "What happens if I apply too much nitrogen fertilizer to my crop?",
        "How can I protect young seedlings from sudden frost at night?",
        # Unknown / out-of-domain question (should NOT guess unsafe advice):
        "How do I install graphics drivers on a gaming laptop?",
        # Empty input check:
        "   ",
    ]

    print("-" * 75)
    print("Sample Farmer Questions Demonstration (12 Test Cases):")
    print("-" * 75)
    for idx, question in enumerate(sample_questions, start=1):
        print(f"[Sample {idx:2d}]")
        result = farmer_assistant(question)
        display_response(result)


def start_interactive_cli() -> None:
    """Start an interactive command-line chat loop for farmers."""
    print("-" * 75)
    print("Interactive Mode - Type your farming question below (or 'exit' to quit).")
    print("-" * 75)

    while True:
        try:
            user_input = input("\nFarmer > ")
        except (EOFError, KeyboardInterrupt):
            print("\nExiting CropGuard AI Farmer Assistant. Happy farming!")
            break

        if user_input.strip().lower() in {"exit", "quit", "q"}:
            print("Goodbye! Wishing you a healthy harvest.")
            break

        result = farmer_assistant(user_input)
        print()
        display_response(result)


def main() -> None:
    """Welcome the user, load models once, run sample tests, and launch CLI."""
    print("=" * 75)
    print("Welcome to CropGuard AI Farmer Assistant!")
    print("=" * 75)

    # Pre-load saved models and FAQ index once before processing queries.
    resources = _load_assistant_resources()
    for warning in resources["warnings"]:
        print(f"[Warning] {warning}")

    # Run built-in sample questions so beginners can immediately see real outputs.
    run_sample_queries()

    # Launch interactive CLI for live farmer questions.
    start_interactive_cli()


if __name__ == "__main__":
    main()
