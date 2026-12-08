"""
Text Preprocessing Module for CropGuard AI.

This module teaches and implements 11 foundational Natural Language Processing
(NLP) concepts using simple, beginner-friendly functions that work on Windows.
"""

from collections import Counter
import re
import string

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize
from nltk.util import ngrams


# Minimal built-in fallback stopwords used only if NLTK's stopwords corpus
# cannot be loaded (for example, when running completely offline).
_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "some", "that", "the", "this", "to",
    "was", "were", "with",
}


def _ensure_nltk_resource(resource_path: str, package_name: str) -> bool:
    """
    Check if an NLTK resource already exists locally before downloading it.

    This avoids unnecessary external downloads when the resource is already
    present and handles download errors safely.
    """
    try:
        # Look for the resource on disk first.
        nltk.data.find(resource_path)
        return True
    except LookupError:
        try:
            # Download only the specific missing package quietly.
            return bool(nltk.download(package_name, quiet=True))
        except Exception as error:
            print(f"[Warning] Could not download NLTK resource '{package_name}': {error}")
            return False


def _validate_text(text: str) -> str:
    """Validate string input and safely handle None or empty text."""
    if text is None:
        return ""
    if not isinstance(text, str):
        raise TypeError(f"Expected text as a string (str), got {type(text).__name__}.")
    return text


def _validate_tokens(tokens: list[str]) -> list[str]:
    """Validate token list input and safely handle None or empty lists."""
    if tokens is None:
        return []
    if not isinstance(tokens, (list, tuple)):
        raise TypeError(f"Expected tokens as a list or tuple, got {type(tokens).__name__}.")
    # Keep only non-empty string tokens.
    return [str(token) for token in tokens if isinstance(token, str) and token.strip()]


# ---------------------------------------------------------------------------
# 1. Lowercase Conversion
# ---------------------------------------------------------------------------
def to_lowercase(text: str) -> str:
    """
    Convert all uppercase letters in the text to lowercase.

    Why: Computers treat 'Farmers' and 'farmers' as two different words unless
    we convert everything to lowercase first.
    """
    try:
        valid_text = _validate_text(text)
        if not valid_text.strip():
            return ""
        return valid_text.lower()
    except Exception as error:
        print(f"[Error in to_lowercase]: {error}")
        return ""


# ---------------------------------------------------------------------------
# 2. Text Cleaning
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """
    Clean raw text by removing URLs, HTML tags, numbers, and extra spaces.

    Why: Real-world messages often contain web links, extra spaces, or numbers
    that do not help an NLP model understand the main meaning.
    """
    try:
        valid_text = _validate_text(text)
        if not valid_text.strip():
            return ""

        # Remove website links (http://... or www....).
        cleaned = re.sub(r"http\S+|www\.\S+", " ", valid_text)
        # Remove HTML tags such as <br> or <p>.
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        # Remove numeric digits (0-9).
        cleaned = re.sub(r"\d+", " ", cleaned)
        # Replace multiple spaces, tabs, or newlines with a single space.
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned
    except Exception as error:
        print(f"[Error in clean_text]: {error}")
        return ""


# ---------------------------------------------------------------------------
# 3. Punctuation Removal
# ---------------------------------------------------------------------------
def remove_punctuation(text: str) -> str:
    """
    Remove punctuation symbols (like '.', ',', '!', '?') from the text.

    Why: Punctuation marks attached to words (e.g., 'diseases.') can stop
    matching with the plain word ('diseases').
    """
    try:
        valid_text = _validate_text(text)
        if not valid_text.strip():
            return ""

        # Build a translation table that deletes every character in string.punctuation.
        translator = str.maketrans("", "", string.punctuation)
        no_punct = valid_text.translate(translator)
        # Normalize any extra spaces left behind.
        return re.sub(r"\s+", " ", no_punct).strip()
    except Exception as error:
        print(f"[Error in remove_punctuation]: {error}")
        return ""


# ---------------------------------------------------------------------------
# 4. Word Tokenization
# ---------------------------------------------------------------------------
def tokenize_words(text: str) -> list[str]:
    """
    Split a sentence into a list of individual words (called tokens).

    Why: NLP algorithms analyze text word by word rather than as one long string.
    """
    try:
        valid_text = _validate_text(text)
        if not valid_text.strip():
            return []

        # NLTK >= 3.9 uses 'punkt_tab' for word_tokenize; fall back to regex if unavailable.
        has_punkt = _ensure_nltk_resource("tokenizers/punkt_tab", "punkt_tab")
        if has_punkt:
            return word_tokenize(valid_text)

        # Fallback regex tokenizer if NLTK data cannot be downloaded offline.
        return re.findall(r"\b\w+\b", valid_text)
    except Exception as error:
        print(f"[Error in tokenize_words]: {error}")
        return []


# ---------------------------------------------------------------------------
# 5. Stopword Removal
# ---------------------------------------------------------------------------
def remove_stopwords(tokens: list[str], language: str = "english") -> list[str]:
    """
    Remove common helper words ('are', 'by', 'some', etc.) that carry little topic meaning.

    Why: Removing filler words helps the model focus on key agriculture terms
    like 'farmers', 'tomato', 'leaf', and 'diseases'.
    """
    try:
        valid_tokens = _validate_tokens(tokens)
        if not valid_tokens:
            return []

        if _ensure_nltk_resource("corpora/stopwords", "stopwords"):
            stop_words = set(stopwords.words(language))
        else:
            stop_words = _FALLBACK_STOPWORDS

        # Keep only words that are not in the stopword set (case-insensitive check).
        return [token for token in valid_tokens if token.lower() not in stop_words]
    except Exception as error:
        print(f"[Error in remove_stopwords]: {error}")
        return []


# ---------------------------------------------------------------------------
# 6. Porter Stemming
# ---------------------------------------------------------------------------
def apply_porter_stemming(tokens: list[str]) -> list[str]:
    """
    Reduce words to their rough root form (stem) by chopping off word endings.

    Example: 'growing' -> 'grow', 'plants' -> 'plant', 'diseases' -> 'diseas'.
    Note: A stem is not always a real dictionary word, and that is normal!
    """
    try:
        valid_tokens = _validate_tokens(tokens)
        if not valid_tokens:
            return []

        stemmer = PorterStemmer()
        return [stemmer.stem(token) for token in valid_tokens]
    except Exception as error:
        print(f"[Error in apply_porter_stemming]: {error}")
        return []


# ---------------------------------------------------------------------------
# 7. Lemmatization
# ---------------------------------------------------------------------------
def apply_lemmatization(tokens: list[str]) -> list[str]:
    """
    Convert words to their proper dictionary base form (lemma).

    Example: 'plants' -> 'plant', 'diseases' -> 'disease'.
    Why: Unlike stemming, lemmatization returns valid dictionary words.
    """
    try:
        valid_tokens = _validate_tokens(tokens)
        if not valid_tokens:
            return []

        if not _ensure_nltk_resource("corpora/wordnet", "wordnet"):
            print("[Warning] WordNet unavailable; returning original tokens.")
            return valid_tokens

        lemmatizer = WordNetLemmatizer()
        # Default part-of-speech is noun ('n'), which turns plurals into singular words.
        return [lemmatizer.lemmatize(token) for token in valid_tokens]
    except Exception as error:
        print(f"[Error in apply_lemmatization]: {error}")
        return []


# ---------------------------------------------------------------------------
# Shared N-gram Helper (used by Unigram, Bigram, and Trigram functions)
# ---------------------------------------------------------------------------
def _extract_ngrams(tokens: list[str], n: int) -> list[tuple[str, ...]]:
    """Generate n-grams of size n safely from a list of word tokens."""
    valid_tokens = _validate_tokens(tokens)
    if not valid_tokens or len(valid_tokens) < n:
        return []
    return list(ngrams(valid_tokens, n))


# ---------------------------------------------------------------------------
# 8. Unigram Extraction
# ---------------------------------------------------------------------------
def extract_unigrams(tokens: list[str]) -> list[tuple[str, ...]]:
    """
    Extract unigrams (single-word groups, N=1) from the token list.

    Example: [('farmers',), ('growing',), ...]
    """
    try:
        return _extract_ngrams(tokens, 1)
    except Exception as error:
        print(f"[Error in extract_unigrams]: {error}")
        return []


# ---------------------------------------------------------------------------
# 9. Bigram Extraction
# ---------------------------------------------------------------------------
def extract_bigrams(tokens: list[str]) -> list[tuple[str, ...]]:
    """
    Extract bigrams (two consecutive words, N=2) from the token list.

    Example: ('tomato', 'plants'), ('leaf', 'diseases')
    Why: Bigrams preserve local context like 'leaf diseases'.
    """
    try:
        return _extract_ngrams(tokens, 2)
    except Exception as error:
        print(f"[Error in extract_bigrams]: {error}")
        return []


# ---------------------------------------------------------------------------
# 10. Trigram Extraction
# ---------------------------------------------------------------------------
def extract_trigrams(tokens: list[str]) -> list[tuple[str, ...]]:
    """
    Extract trigrams (three consecutive words, N=3) from the token list.

    Example: ('healthy', 'tomato', 'plants')
    Why: Trigrams capture longer multi-word phrases in farmer queries.
    """
    try:
        return _extract_ngrams(tokens, 3)
    except Exception as error:
        print(f"[Error in extract_trigrams]: {error}")
        return []


# ---------------------------------------------------------------------------
# 11. Word Frequency Calculation
# ---------------------------------------------------------------------------
def calculate_word_frequency(tokens: list[str]) -> Counter:
    """
    Count how many times each word appears in the token list.

    Why: Word frequency highlights important repeated terms (such as 'plant').
    """
    try:
        valid_tokens = _validate_tokens(tokens)
        if not valid_tokens:
            return Counter()
        return Counter(valid_tokens)
    except Exception as error:
        print(f"[Error in calculate_word_frequency]: {error}")
        return Counter()


def main() -> None:
    """Run all 11 NLP text preprocessing practicals step-by-step."""
    sample_text = (
        "Farmers are growing healthy tomato plants "
        "but some plants are affected by leaf diseases."
    )

    print("=" * 70)
    print("CropGuard AI - NLP Text Preprocessing Practicals")
    print("=" * 70)
    print(f"Original Text:\n  {sample_text}\n")

    # 1. Lowercase conversion
    lowercased = to_lowercase(sample_text)
    print(f"1. Lowercase Conversion:\n  {lowercased}\n")

    # 2. Text cleaning
    cleaned = clean_text(lowercased)
    print(f"2. Text Cleaning:\n  {cleaned}\n")

    # 3. Punctuation removal
    no_punctuation = remove_punctuation(cleaned)
    print(f"3. Punctuation Removal:\n  {no_punctuation}\n")

    # 4. Word tokenization
    tokens = tokenize_words(no_punctuation)
    print(f"4. Word Tokenization ({len(tokens)} tokens):\n  {tokens}\n")

    # 5. Stopword removal
    filtered_tokens = remove_stopwords(tokens)
    print(f"5. Stopword Removal ({len(filtered_tokens)} tokens):\n  {filtered_tokens}\n")

    # 6. Porter stemming
    stemmed_tokens = apply_porter_stemming(filtered_tokens)
    print(f"6. Porter Stemming:\n  {stemmed_tokens}\n")

    # 7. Lemmatization
    lemmatized_tokens = apply_lemmatization(filtered_tokens)
    print(f"7. Lemmatization:\n  {lemmatized_tokens}\n")

    # 8. Unigram extraction (using lemmatized tokens)
    unigrams = extract_unigrams(lemmatized_tokens)
    print(f"8. Unigram Extraction ({len(unigrams)} unigrams):\n  {unigrams}\n")

    # 9. Bigram extraction
    bigrams = extract_bigrams(lemmatized_tokens)
    print(f"9. Bigram Extraction ({len(bigrams)} bigrams):\n  {bigrams}\n")

    # 10. Trigram extraction
    trigrams = extract_trigrams(lemmatized_tokens)
    print(f"10. Trigram Extraction ({len(trigrams)} trigrams):\n  {trigrams}\n")

    # 11. Word frequency calculation
    word_freq = calculate_word_frequency(lemmatized_tokens)
    print(f"11. Word Frequency Calculation:\n  {dict(word_freq)}\n")

    # Edge-case check: empty text handling
    print("-" * 70)
    print("Empty Text Handling Check:")
    empty_input = "   "
    print(f"  to_lowercase('   ')          -> {to_lowercase(empty_input)!r}")
    print(f"  tokenize_words('')           -> {tokenize_words('')}")
    print(f"  remove_stopwords([])         -> {remove_stopwords([])}")
    print(f"  calculate_word_frequency([]) -> {dict(calculate_word_frequency([]))}")
    print("=" * 70)


if __name__ == "__main__":
    main()
