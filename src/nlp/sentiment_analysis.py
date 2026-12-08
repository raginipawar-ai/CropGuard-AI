"""
Farmer Feedback Sentiment Analysis Module for CropGuard AI.

This module uses NLP and Machine Learning (TF-IDF + Logistic Regression)
to classify farmer feedback into three sentiment categories:
  1. Positive
  2. Negative
  3. Neutral
"""

from pathlib import Path
import sys

import joblib
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Ensure the project root is on sys.path so `python src\nlp\sentiment_analysis.py`
# works directly from the CropGuard-AI folder on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.text_preprocessing import (
    _ensure_nltk_resource,
    apply_lemmatization,
    clean_text,
    remove_punctuation,
    to_lowercase,
    tokenize_words,
)

# Paths for saving the trained model and TF-IDF vectorizer inside models/
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "sentiment_classifier.joblib"
VECTORIZER_PATH = MODELS_DIR / "sentiment_tfidf_vectorizer.joblib"

SENTIMENT_LABELS = ["Positive", "Negative", "Neutral"]

# Keep negation words during sentiment preprocessing because words like "not"
# or "never" flip the meaning (e.g., "not helpful" vs "helpful").
_NEGATION_WORDS = {
    "no", "not", "nor", "never", "neither", "none", "nothing", "nowhere",
    "hardly", "barely", "scarcely", "without", "dont", "didnt", "doesnt",
    "isnt", "wasnt", "werent", "wont", "cant", "cannot", "couldnt",
}

_FALLBACK_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "hers", "him", "his",
    "i", "if", "in", "into", "is", "it", "its", "me", "my", "of", "on", "or",
    "our", "ours", "she", "so", "that", "the", "their", "them", "they", "this",
    "to", "us", "was", "we", "were", "what", "when", "where", "which", "who",
    "will", "with", "you", "your",
}


def get_sentiment_dataset() -> tuple[list[str], list[str]]:
    """
    Create a diverse agriculture feedback dataset with 120 examples (40 per class).

    Returns:
        texts:  List of farmer feedback strings.
        labels: Matching list of sentiment labels ('Positive', 'Negative', 'Neutral').
    """
    dataset_by_sentiment = {
        "Positive": [
            "The leaf disease detection was very accurate and saved my tomato crop.",
            "Very helpful app, the fertilizer recommendation improved my wheat yield.",
            "I am happy with the irrigation advice, it worked well and saved water.",
            "Great experience using CropGuard AI, the guidance was clear and useful.",
            "The timely weather alert saved our harvested rice before heavy rain.",
            "Soil health suggestions worked great, my plants look healthy and strong.",
            "Easy to use and accurate disease results, really helped our small farm.",
            "Good crop recommendation for sandy soil, chickpeas gave a great harvest.",
            "The organic compost tips improved soil fertility and plant growth.",
            "Thank you for the frost warning, it saved all my young chili seedlings.",
            "Very useful fertilizer schedule, balanced NPK improved my banana crop.",
            "Clear and practical answers from the farmer assistant, worked well for me.",
            "Accurate diagnosis of powdery mildew saved money on extra sprays.",
            "I like how simple and helpful the irrigation timing guide is.",
            "Great tool for farmers, the urea dosage advice improved corn growth.",
            "Very satisfied with the prompt pest advice, kept my brinjal plants healthy.",
            "The crop rotation suggestion worked well and improved our field soil.",
            "Reliable weather alerts helped us protect mango blossoms from storm damage.",
            "Good experience checking potato leaf spots, the treatment worked quickly.",
            "Helpful app with clear steps that improved my vegetable garden harvest.",
            "The soil pH correction advice was accurate and improved seed germination.",
            "Happy with the rice blast guidance, my paddy recovered and grew strong.",
            "Useful and easy to follow advice on drip watering for summer melons.",
            "Great fertilizer tips improved onion size and boosted our farm profit.",
            "The disease scanner is fast, accurate, and very helpful in the field.",
            "I appreciate the clear wind alert, it saved us from wasting spray.",
            "Good results with the zinc deficiency advice, rice leaves turned healthy green.",
            "Very helpful crop planner, soybean grew strong in our medium loam soil.",
            "Simple and useful tool, it saved time and improved my cotton yield.",
            "Happy with the organic pest control steps, worked great without harsh chemicals.",
            "The assistant gave clear and accurate answers about tomato leaf curl.",
            "Great advice on rainwater irrigation, helped keep our orchard healthy.",
            "Useful soil moisture tips improved germination across all wheat plots.",
            "I am satisfied with the accurate rust detection on my wheat leaves.",
            "Very good recommendations for dryland millet, yield improved this season.",
            "Clear weather updates and helpful farm tips make planning much easier.",
            "The potassium advice worked well and improved fruit quality in citrus.",
            "Helpful and reliable app, saved my potato crop from early blight.",
            "Great support for beginner farmers, easy steps and good crop results.",
            "Happy with the overall guidance, my farm yield improved noticeably.",
        ],
        "Negative": [
            "The disease detection was inaccurate and wasted my money on wrong spray.",
            "Not helpful at all, the irrigation advice left my tomato plants dry.",
            "Terrible experience, the fertilizer dosage burned my young seedlings.",
            "The weather alert arrived late and storm rain damaged my harvested wheat.",
            "Poor crop recommendation, the suggested seeds failed to grow in clay soil.",
            "Disappointed with the farmer assistant, it gave unclear and useless answers.",
            "The suggested treatment failed and fungal rot ruined my potato leaves.",
            "Bad experience using this app, the disease prediction was completely wrong.",
            "Not satisfied with the soil advice, drainage is still poor and waterlogged.",
            "Confusing instructions and inaccurate results made my harvest worse.",
            "Waste of time, none of the recommended sprays stopped powdery mildew.",
            "Very poor guidance on watering onions, too much water caused bulb rot.",
            "The app was slow and gave wrong predictions on healthy chili leaves.",
            "Not good for local farming conditions, the crop failed in winter frost.",
            "I regret following the fertilizer advice, it caused poor fruit growth.",
            "Inaccurate weather forecast missed the heatwave and stressed my corn.",
            "Frustrating errors and confusing terms made the soil report useless.",
            "Terrible support, the assistant could not answer my simple pest question.",
            "The disease scanner failed to detect bacterial wilt before plants died.",
            "Poor yield this season after trusting the wrong NPK ratio suggestion.",
            "Not useful for small farmers, the advice was too technical and unclear.",
            "Bad fertilizer timing ruined my rice leaves and increased farm costs.",
            "Disappointing results, the recommended treatment did not control aphids.",
            "The weather module gave wrong rain predictions and spoiled my spray plan.",
            "Very unsatisfied with the crop planner, seeds failed to sprout properly.",
            "Unclear irrigation steps wasted groundwater and stressed my vegetable beds.",
            "The app froze repeatedly and failed when I needed urgent blight help.",
            "Useless advice on salty soil, white crust kept spreading across the field.",
            "Wrong disease label led to buying expensive fungicide that never worked.",
            "Not reliable at all, my cotton crop suffered poor growth after following it.",
            "Terrible soil pH suggestion did not fix acidity and hurt germination.",
            "Disappointed that the hail warning came too late to protect mango trees.",
            "Poor accuracy on yellow mosaic leaves, missed the disease completely.",
            "Frustrating experience, the guidance was generic and not helpful.",
            "Bad crop match for dryland soil, sorghum wilted and failed to yield.",
            "The assistant gave wrong spacing numbers and confused my planting plan.",
            "Very poor experience overall, nothing worked as promised on my farm.",
            "Inaccurate moisture advice caused root rot in my young brinjal crop.",
            "Not happy with the app, predictions are unreliable and hard to trust.",
            "Wasted time checking recommendations that failed on our district soil.",
        ],
        "Neutral": [
            "I checked the daily weather forecast and temperature for tomorrow.",
            "Tested the leaf scanner on a tomato plant sample from my backyard.",
            "The soil section lists a pH range between 6.0 and 7.0 for wheat.",
            "Read the fertilizer schedule and NPK chart for sugarcane cultivation.",
            "Opened the crop recommendation page to view kharif crop options.",
            "Checked the standard irrigation interval listed for summer vegetables.",
            "Entered soil nitrogen and rainfall values into the crop form today.",
            "Viewed the confusion matrix and evaluation numbers printed by the tool.",
            "Looked up normal seed spacing for planting onions in sandy loam.",
            "The weather module displays humidity, wind speed, and rain probability.",
            "Compared urea and DAP nutrient percentages shown in the guide.",
            "Saved my field observation notes inside the application history log.",
            "Uploaded a potato leaf photo to see what the classifier outputs.",
            "Read the instructions on collecting soil samples from five spots.",
            "Checked how much water per acre is listed for sunflower fields.",
            "The app contains tabs for disease detection, soil, and weather alerts.",
            "Asked the farmer assistant about standard sowing months for mustard.",
            "Noted down the foliar spray timing mentioned in the cauliflower guide.",
            "Reviewed the list of pulse crops displayed on the recommendation screen.",
            "Checked average rainfall requirements listed for lowland paddy farming.",
            "Installed the application today and browsed through the main menu.",
            "Viewed the table showing nitrogen, phosphorus, and potassium ratios.",
            "Tested typing a sample query about leaf spots into the chat box.",
            "Read the summary explaining how compost mixes into topsoil.",
            "Saw a scheduled weather update listing afternoon wind speed.",
            "Checked whether sorghum or millet is listed under dryland crops.",
            "Looked at the storage humidity guidelines for harvested wheat grain.",
            "Tried opening the weather alert tab to check weekly rainfall figures.",
            "Read the basic steps for preparing furrow rows before planting maize.",
            "Checked the unit conversion table from hectares to acres in the notes.",
            "Tested the sentiment script with sample sentences from farmers.",
            "Observed the list of six query categories supported by the assistant.",
            "Reviewed the recommended soil temperature range for cotton sowing.",
            "Checked the germination days listed for groundnut seeds in the guide.",
            "Looked through the glossary of common agricultural terms in the app.",
            "Entered today's temperature reading into the local weather panel.",
            "Read the description of drip irrigation components on the info page.",
            "Checked the standard harvest window listed for winter chickpea crops.",
            "Browsed the knowledge base articles about cereal crop care.",
            "Viewed the sample output chart for seasonal rainfall distribution.",
        ],
    }

    texts: list[str] = []
    labels: list[str] = []
    for sentiment, examples in dataset_by_sentiment.items():
        for example in examples:
            texts.append(example)
            labels.append(sentiment)

    return texts, labels


def preprocess_feedback(text: str) -> str:
    """
    Clean and preprocess farmer feedback text for sentiment analysis.

    Reuses CropGuard AI's preprocessing helpers while preserving negation words
    ('not', 'no', 'never') so negative feedback keeps its true meaning.
    """
    if text is None or not isinstance(text, str) or not text.strip():
        return ""

    lowercased = to_lowercase(text)
    cleaned = clean_text(lowercased)
    no_punct = remove_punctuation(cleaned)
    tokens = tokenize_words(no_punct)

    # Load English stopwords and remove negation words from the exclusion list.
    if _ensure_nltk_resource("corpora/stopwords", "stopwords"):
        stop_words = set(stopwords.words("english")) - _NEGATION_WORDS
    else:
        stop_words = _FALLBACK_STOPWORDS - _NEGATION_WORDS

    filtered_tokens = [token for token in tokens if token.lower() not in stop_words]
    lemmatized_tokens = apply_lemmatization(filtered_tokens)
    return " ".join(lemmatized_tokens).strip()


def train_and_evaluate(
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict:
    """
    Train TF-IDF + Logistic Regression on farmer feedback and evaluate it.

    Uses reproducible splitting (random_state=42) and stratified sampling so all
    3 sentiment classes are balanced in training and testing sets.
    """
    # 1. Load agriculture feedback dataset
    raw_feedback, labels = get_sentiment_dataset()

    # 2. Clean and preprocess every feedback sentence
    processed_feedback = [preprocess_feedback(item) for item in raw_feedback]

    # 3. Reproducible train-test split (80% train, 20% test)
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        processed_feedback,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    # 4. Convert text to numerical features using TfidfVectorizer (fit on train only)
    # min_df=2 ignores words/bigrams that appear only once in training data.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # 5. Train Logistic Regression classifier
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train_tfidf, y_train)

    # 6. Evaluate on the unseen test split
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=SENTIMENT_LABELS)
    report = classification_report(
        y_test, y_pred, labels=SENTIMENT_LABELS, zero_division=0
    )

    # 7. Save model and TF-IDF vectorizer separately inside models/
    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)

    return {
        "model": model,
        "vectorizer": vectorizer,
        "dataset_size": len(raw_feedback),
        "train_size": len(X_train_text),
        "test_size": len(X_test_text),
        "vocab_size": len(vectorizer.vocabulary_),
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "confusion_matrix": conf_matrix,
        "classification_report": report,
    }


def analyze_sentiment(
    text: str,
    model=None,
    vectorizer=None,
) -> dict:
    """
    Predict the sentiment ('Positive', 'Negative', or 'Neutral') of farmer feedback.

    Handles empty or invalid inputs safely and loads saved artifacts from
    models/ automatically if they are not passed in.
    """
    if text is None or not isinstance(text, str):
        return {
            "feedback": text,
            "sentiment": None,
            "confidence": 0.0,
            "error": "Invalid input: feedback must be a non-empty text string.",
        }

    if not text.strip():
        return {
            "feedback": text,
            "sentiment": None,
            "confidence": 0.0,
            "error": "Empty input: please enter farmer feedback text.",
        }

    processed = preprocess_feedback(text)
    if not processed:
        return {
            "feedback": text,
            "sentiment": None,
            "confidence": 0.0,
            "error": "Feedback contains no meaningful words after preprocessing.",
        }

    try:
        if model is None:
            if not MODEL_PATH.exists():
                return {
                    "feedback": text,
                    "sentiment": None,
                    "confidence": 0.0,
                    "error": f"Saved model not found at {MODEL_PATH}.",
                }
            model = joblib.load(MODEL_PATH)

        if vectorizer is None:
            if not VECTORIZER_PATH.exists():
                return {
                    "feedback": text,
                    "sentiment": None,
                    "confidence": 0.0,
                    "error": f"Saved vectorizer not found at {VECTORIZER_PATH}.",
                }
            vectorizer = joblib.load(VECTORIZER_PATH)

        text_vector = vectorizer.transform([processed])
        if text_vector.nnz == 0:
            return {
                "feedback": text,
                "sentiment": "Neutral",
                "confidence": 0.0,
                "error": "No words matched the trained vocabulary; defaulted safely to Neutral.",
            }

        predicted_sentiment = str(model.predict(text_vector)[0])
        probabilities = model.predict_proba(text_vector)[0]
        confidence = float(max(probabilities))

        return {
            "feedback": text,
            "sentiment": predicted_sentiment,
            "confidence": round(confidence, 4),
            "error": None,
        }
    except Exception as error:
        return {
            "feedback": text,
            "sentiment": None,
            "confidence": 0.0,
            "error": f"Sentiment analysis failed: {error}",
        }


def main() -> None:
    """Train, evaluate, save, and test the farmer sentiment analyzer."""
    print("=" * 75)
    print("CropGuard AI - Farmer Feedback Sentiment Analysis")
    print("=" * 75)

    # Train and evaluate on the 120-example agriculture feedback dataset
    results = train_and_evaluate()

    print(f"Total Dataset Examples : {results['dataset_size']}")
    print(f"Training Set Size      : {results['train_size']}")
    print(f"Testing Set Size       : {results['test_size']}")
    print(f"TF-IDF Vocabulary Size : {results['vocab_size']} features\n")

    print("-" * 75)
    print("Model Evaluation Results (on unseen test set):")
    print(f"  Accuracy  : {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1-score  : {results['f1_score']:.4f}\n")

    print("Detailed Classification Report:")
    print(results["classification_report"])

    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(f"Labels order: {SENTIMENT_LABELS}")
    print(results["confusion_matrix"])
    print()

    print("-" * 75)
    print("Saved Model Artifacts:")
    print(f"  Sentiment Model  : {MODEL_PATH}")
    print(f"  TF-IDF Vectorizer: {VECTORIZER_PATH}\n")

    # Test with 12 diverse sample farmer feedback sentences + empty input checks
    sample_feedback_list = [
        "The app helped me detect tomato blight early and saved my whole harvest!",
        "Very happy with the fertilizer schedule, my wheat crop looks super healthy.",
        "Timely storm alert protected our harvested rice from getting soaked.",
        "Not helpful at all, the irrigation advice dried out my vegetable beds.",
        "Terrible disease prediction wasted money on the wrong fungicide spray.",
        "Disappointed because the assistant gave confusing steps for soil testing.",
        "I checked the daily weather forecast and humidity level for my village.",
        "Uploaded a chili leaf image to test what the scanner shows today.",
        "The crop recommendation screen lists maize, soybean, and groundnut.",
        "Great soil pH advice fixed acidity and improved seed germination!",
        "Poor yield this season after following the wrong fertilizer ratio.",
        "Read the standard spacing guide for planting potatoes in clay loam.",
        # Empty / invalid edge cases:
        "",
        "   ",
    ]

    print("-" * 75)
    print("Sentiment Predictions on Sample Farmer Feedback (loaded from models/):")
    for feedback in sample_feedback_list:
        prediction = analyze_sentiment(feedback)
        if prediction["error"] and prediction["sentiment"] is None:
            print(f"  Original Feedback  : {feedback!r}")
            print(f"  Handled Safely     : {prediction['error']}\n")
        else:
            print(f"  Original Feedback  : \"{prediction['feedback']}\"")
            print(
                f"  Predicted Sentiment: {prediction['sentiment']} "
                f"(confidence: {prediction['confidence']:.2%})\n"
            )
    print("=" * 75)


if __name__ == "__main__":
    main()
