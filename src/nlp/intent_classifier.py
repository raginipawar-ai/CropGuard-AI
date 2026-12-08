"""
Farmer Query Intent Classification Module for CropGuard AI.

This module builds a machine learning NLP pipeline that classifies a farmer's
question into one of six agriculture intents:
  1. crop_disease
  2. irrigation
  3. fertilizer
  4. soil_health
  5. crop_recommendation
  6. weather
"""

from pathlib import Path
import sys

import joblib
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

# Make sure the CropGuard-AI project root is on sys.path so imports work even
# when running `python src\nlp\intent_classifier.py` directly on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.text_preprocessing import (
    apply_lemmatization,
    clean_text,
    remove_punctuation,
    remove_stopwords,
    to_lowercase,
    tokenize_words,
)

# Paths where the trained model and TF-IDF vectorizer will be saved.
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "intent_classifier.joblib"
VECTORIZER_PATH = MODELS_DIR / "intent_tfidf_vectorizer.joblib"

INTENT_LABELS = [
    "crop_disease",
    "irrigation",
    "fertilizer",
    "soil_health",
    "crop_recommendation",
    "weather",
]


def get_agriculture_dataset() -> tuple[list[str], list[str]]:
    """
    Create a labeled dataset of 144 varied farmer queries (24 per intent).

    Returns:
        queries: List of raw farmer query strings.
        labels:  Matching list of intent category labels.
    """
    dataset_by_intent = {
        "crop_disease": [
            "My tomato leaves have dark brown spots and are curling.",
            "White powder is spreading across my squash and pumpkin leaves.",
            "How do I treat early blight on potato foliage?",
            "Why are yellow patches appearing on my rice crop leaves?",
            "There is rust fungus growing under the wheat leaves.",
            "My chili plants are wilting suddenly even in moist soil.",
            "Black lesions are ruining the tomatoes before they ripen.",
            "What fungicide helps control powdery mildew on grapes?",
            "Small holes and mosaic patterns showed up on okra leaves.",
            "The stem near the ground is rotting on my seedlings.",
            "Can bacterial wilt spread from one eggplant bush to another?",
            "My cotton bolls have fungal rot after humid nights.",
            "How can I save mango trees affected by anthracnose?",
            "Orange pustules appeared on corn stalks this week.",
            "What causes leaf curl virus in pepper plants?",
            "Grey mold is covering the strawberry fruits in my field.",
            "My banana leaves are turning yellow from the edges inward.",
            "How do I stop downy mildew in cucumber vines?",
            "Are sticky aphids transmitting disease to my mustard crop?",
            "Brown streaks on sugarcane leaves look like red rot.",
            "Why do my apple tree leaves have scabs and drop early?",
            "How should I manage blast disease in paddy fields?",
            "Root rot is killing my soybean plants patch by patch.",
            "Silver streaks and necrotic spots appeared on onion leaves.",
        ],
        "irrigation": [
            "How often should I water tomato plants during flowering?",
            "Is drip irrigation better than flood irrigation for sugarcane?",
            "When is the best time of day to irrigate wheat fields?",
            "My sandy field dries out fast, how much water does it need?",
            "How many days should I wait between irrigations for corn?",
            "Should I stop watering onions before harvesting them?",
            "How do I install a low-cost sprinkler system for vegetables?",
            "Water is pooling in my potato rows, how much is too much?",
            "What is the water requirement of rice at the tillering stage?",
            "Does drip watering reduce weed growth around chili plants?",
            "How much moisture do soybean pods need while filling?",
            "Should I irrigate mustard at branching or pod formation?",
            "How can I save groundwater while irrigating my orchard?",
            "Morning or evening watering, which prevents evaporation better?",
            "My chickpea crop gets stressed easily, when should it be watered?",
            "How deep should irrigation water soak for fruit tree roots?",
            "Can rainwater harvesting supply enough water for a small greenhouse?",
            "Why do cotton flowers drop right after heavy flood irrigation?",
            "How do I schedule watering using soil moisture sensors?",
            "What irrigation interval works best for summer melons?",
            "Should I water newly transplanted cabbage seedlings daily?",
            "How do I prevent waterlogging in clay paddy plots?",
            "Is furrow irrigation suitable for row-planted maize?",
            "How much water per acre does sunflower need in summer?",
        ],
        "fertilizer": [
            "How much urea should I apply per acre for wheat?",
            "What NPK ratio works best for fruiting tomato plants?",
            "When should I do top dressing with nitrogen in rice?",
            "My maize leaves look pale green, do they need nitrogen?",
            "Is DAP or SSP better as a basal fertilizer for pulses?",
            "How much potash should I give to banana plants for sweet fruit?",
            "Can I mix vermicompost with chemical NPK fertilizer?",
            "What micronutrient fixes zinc deficiency in paddy crops?",
            "When should phosphorus be applied during potato planting?",
            "How do I apply foliar spray of boron on cauliflower?",
            "Too much nitrogen made my plants tall with very few fruits.",
            "What organic fertilizer boosts flowering in brinjal?",
            "How many split doses of urea are recommended for corn?",
            "Which fertilizer improves tuber size in onion and garlic?",
            "Is bone meal a good phosphorus source for organic farming?",
            "My citrus trees show yellow veins, do they lack iron?",
            "How much compost and manure should go into one acre of land?",
            "What is the right dosage of calcium nitrate for bell peppers?",
            "Can liquid seaweed fertilizer help crops recover from stress?",
            "Should I apply fertilizer before or after watering the field?",
            "What nutrient schedule suits sugarcane ratoon crops?",
            "How do I calculate NPK quantities from a bag label?",
            "Why are the lower leaves turning purple in young corn?",
            "Which biofertilizer helps fix nitrogen in groundnut roots?",
        ],
        "soil_health": [
            "My soil pH test reads 5.2, how can I reduce acidity?",
            "How do I test soil organic carbon and nutrient levels at home?",
            "What is the ideal soil pH range for growing wheat and barley?",
            "How can I loosen hard compacted clay soil on my farm?",
            "Why is white salt crust forming on top of my field soil?",
            "Does growing green manure like sunhemp improve soil structure?",
            "How do I reclaim alkaline soil with high sodium content?",
            "Where should I collect soil samples from before lab testing?",
            "Can earthworms and mulching restore depleted topsoil?",
            "Why does my field lose water quickly and hold no nutrients?",
            "How does crop rotation with legumes build soil fertility?",
            "Should I add gypsum to treat sodic soil conditions?",
            "What causes poor drainage and foul smell in wet soil?",
            "How much agricultural lime is needed to raise low soil pH?",
            "Is deep summer ploughing good for soil aeration?",
            "How can I increase beneficial microbes in sandy farmland?",
            "What does dark, crumbly soil texture tell me about fertility?",
            "How often should farmers get their field soil tested?",
            "Does burning crop residue harm long-term soil biology?",
            "How can cover crops stop topsoil erosion during heavy rain?",
            "Why is my topsoil turning hard and crusty after irrigation?",
            "What pH meter gives reliable readings for garden soil?",
            "How do biochar and compost affect soil water retention?",
            "Can continuous monocropping exhaust soil micronutrients?",
        ],
        "crop_recommendation": [
            "Which crop grows best in black cotton soil during kharif?",
            "What should I plant after harvesting rice in November?",
            "Suggest profitable vegetables for sandy loam soil in summer.",
            "Which drought-tolerant crop suits low rainfall areas?",
            "What crops thrive in slightly acidic hill soil?",
            "Can I grow chickpeas and mustard together as intercrops?",
            "Which short-duration crop fits between wheat and paddy?",
            "What high-value spice crops do well in humid tropical weather?",
            "Recommend a suitable grain crop for saline coastal soil.",
            "Which oilseed crop is easiest to cultivate in dryland areas?",
            "What fruit orchard trees grow well in warm semi-arid regions?",
            "Should I sow maize or sorghum on gravelly upland soil?",
            "Which leafy greens give fast returns in a polyhouse?",
            "What winter crops perform well under limited irrigation?",
            "Can soybeans grow well in medium clay loam with good drainage?",
            "Suggest nitrogen-fixing pulse crops to rotate with wheat.",
            "Which millet varieties are best suited for poor fertility soil?",
            "What cash crop can replace water-heavy sugarcane on my farm?",
            "Which cold-hardy crops survive frost in northern plains?",
            "Recommend crops for a region with 1200 mm annual rainfall.",
            "What medicinal herbs grow successfully under partial shade?",
            "Which fodder crop provides quick green feed for dairy cattle?",
            "Should I plant groundnut or sesame in red sandy soil?",
            "What vegetables are ideal for cool weather around 18 degrees?",
        ],
        "weather": [
            "Will it rain heavily in my district over the next three days?",
            "How do I protect young tomato seedlings from tonight's frost?",
            "Is a heatwave expected this week during wheat grain filling?",
            "Should I delay pesticide spraying if strong winds are forecast?",
            "When is the monsoon expected to arrive in central farming belts?",
            "Could high humidity tomorrow trigger fungal blight in potatoes?",
            "Will hailstorms damage standing mango blossoms this weekend?",
            "Is dry sunny weather coming soon so I can harvest paddy?",
            "How do sudden temperature drops affect flowering mustard?",
            "Are cyclone warnings issued for coastal rice farms?",
            "What is the minimum night temperature forecast for this week?",
            "Will morning fog and dew last long enough to delay threshing?",
            "Should I sow seeds today if heavy thunderstorms are predicted?",
            "How does prolonged drought weather affect maize pollination?",
            "Is wind speed safe for drone spraying tomorrow morning?",
            "Will cold wave conditions harm banana bunches this month?",
            "How much rainfall is predicted for the upcoming planting week?",
            "Can unseasonal April showers spoil harvested wheat bundles?",
            "Are nighttime temperatures warm enough for cotton germination?",
            "How do I prepare drainage channels ahead of a storm warning?",
            "Will cloudy skies all week slow down chili fruit ripening?",
            "Is relative humidity expected to rise above eighty percent?",
            "When will the dry spell break with seasonal rain showers?",
            "Do high daytime winds increase evaporation from open fields?",
        ],
    }

    queries: list[str] = []
    labels: list[str] = []
    for intent, examples in dataset_by_intent.items():
        for example in examples:
            queries.append(example)
            labels.append(intent)

    return queries, labels


def preprocess_query(text: str) -> str:
    """
    Preprocess a farmer query using CropGuard AI's NLP pipeline.

    Steps: lowercase -> clean text -> remove punctuation -> tokenize ->
           remove stopwords -> lemmatize -> join back into a clean string.
    """
    if text is None or not isinstance(text, str) or not text.strip():
        return ""

    lowercased = to_lowercase(text)
    cleaned = clean_text(lowercased)
    no_punct = remove_punctuation(cleaned)
    tokens = tokenize_words(no_punct)
    filtered_tokens = remove_stopwords(tokens)
    lemmatized_tokens = apply_lemmatization(filtered_tokens)

    # Keep only alphabetic/alphanumeric words joined by single spaces for TF-IDF.
    return " ".join(lemmatized_tokens).strip()


def train_and_evaluate(
    test_size: float = 0.2,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict:
    """
    Train the TF-IDF + Logistic Regression intent classifier and evaluate it.

    Returns a dictionary containing the trained model, vectorizer, and metrics.
    """
    # 1. Load dataset
    raw_queries, labels = get_agriculture_dataset()

    # 2. Preprocess every query in the dataset
    processed_queries = [preprocess_query(query) for query in raw_queries]

    # 3. Split dataset into training (80%) and testing (20%) sets
    # stratify=labels keeps the same proportion of all 6 intents in train and test.
    X_train_text, X_test_text, y_train, y_test = train_test_split(
        processed_queries,
        labels,
        test_size=test_size,
        random_state=random_state,
        stratify=labels,
    )

    # 4. Convert preprocessed text into numerical TF-IDF features
    # Fit ONLY on training data so test data remains truly unseen!
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_test_tfidf = vectorizer.transform(X_test_text)

    # 5. Train Logistic Regression classifier
    model = LogisticRegression(max_iter=1000, random_state=random_state)
    model.fit(X_train_tfidf, y_train)

    # 6. Predict on the unseen test set and calculate real evaluation metrics
    y_pred = model.predict(X_test_tfidf)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_pred, labels=INTENT_LABELS)
    report = classification_report(
        y_test, y_pred, labels=INTENT_LABELS, zero_division=0
    )

    # 7. Save the trained model and TF-IDF vectorizer separately using joblib
    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, MODEL_PATH)
        joblib.dump(vectorizer, VECTORIZER_PATH)

    return {
        "model": model,
        "vectorizer": vectorizer,
        "dataset_size": len(raw_queries),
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


def predict_intent(
    query: str,
    model=None,
    vectorizer=None,
) -> dict:
    """
    Predict the intent of a single farmer query safely.

    If model or vectorizer are not passed in, this function automatically loads
    the saved joblib files from the models/ folder.
    """
    # Validate input type and handle empty/whitespace-only queries.
    if query is None or not isinstance(query, str):
        return {
            "query": query,
            "intent": None,
            "confidence": 0.0,
            "error": "Invalid input: query must be a non-empty text string.",
        }

    if not query.strip():
        return {
            "query": query,
            "intent": None,
            "confidence": 0.0,
            "error": "Empty query: please enter a farming question.",
        }

    # Preprocess the incoming query.
    processed = preprocess_query(query)
    if not processed:
        return {
            "query": query,
            "intent": None,
            "confidence": 0.0,
            "error": "Query contains no meaningful words after preprocessing.",
        }

    # Load saved model and vectorizer from models/ if not already provided.
    try:
        if model is None:
            if not MODEL_PATH.exists():
                return {
                    "query": query,
                    "intent": None,
                    "confidence": 0.0,
                    "error": f"Model file not found at {MODEL_PATH}. Train the model first.",
                }
            model = joblib.load(MODEL_PATH)

        if vectorizer is None:
            if not VECTORIZER_PATH.exists():
                return {
                    "query": query,
                    "intent": None,
                    "confidence": 0.0,
                    "error": f"Vectorizer file not found at {VECTORIZER_PATH}. Train the model first.",
                }
            vectorizer = joblib.load(VECTORIZER_PATH)

        # Transform the preprocessed query into a TF-IDF vector and predict.
        query_vector = vectorizer.transform([processed])
        if query_vector.nnz == 0:
            return {
                "query": query,
                "intent": None,
                "confidence": 0.0,
                "error": "None of the query words match the trained agriculture vocabulary.",
            }

        predicted_label = str(model.predict(query_vector)[0])
        probabilities = model.predict_proba(query_vector)[0]
        confidence = float(max(probabilities))

        return {
            "query": query,
            "intent": predicted_label,
            "confidence": round(confidence, 4),
            "error": None,
        }
    except Exception as error:
        return {
            "query": query,
            "intent": None,
            "confidence": 0.0,
            "error": f"Prediction failed: {error}",
        }


def main() -> None:
    """Train, evaluate, save, and test the CropGuard AI intent classifier."""
    print("=" * 75)
    print("CropGuard AI - Farmer Query Intent Classification")
    print("=" * 75)

    # Train and evaluate on the 144-query agriculture dataset
    results = train_and_evaluate()

    print(f"Total Dataset Examples : {results['dataset_size']}")
    print(f"Training Set Size      : {results['train_size']}")
    print(f"Testing Set Size       : {results['test_size']}")
    print(f"TF-IDF Vocabulary Size : {results['vocab_size']} features\n")

    print("-" * 75)
    print("Model Evaluation Metrics (on unseen test set):")
    print(f"  Accuracy  : {results['accuracy']:.4f} ({results['accuracy'] * 100:.2f}%)")
    print(f"  Precision : {results['precision']:.4f}")
    print(f"  Recall    : {results['recall']:.4f}")
    print(f"  F1-score  : {results['f1_score']:.4f}\n")

    print("Detailed Classification Report:")
    print(results["classification_report"])

    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(f"Labels order: {INTENT_LABELS}")
    print(results["confusion_matrix"])
    print()

    print("-" * 75)
    print("Saved Model Artifacts:")
    print(f"  Classifier Model : {MODEL_PATH}")
    print(f"  TF-IDF Vectorizer: {VECTORIZER_PATH}\n")

    # Test predict_intent() by loading directly from the saved joblib files
    sample_queries = [
        "Yellow spots and white mold are spreading on my tomato leaves.",
        "How many times per week should I drip irrigate chili crops?",
        "How much urea and potash fertilizer should I give rice?",
        "My field soil pH is too acidic, should I add agricultural lime?",
        "Which crop grows best in sandy soil during hot summer months?",
        "Will heavy rain and strong wind hit our farms this weekend?",
        # Edge cases to verify safe error handling:
        "",
        "   ",
        "???",
        12345,
    ]

    print("-" * 75)
    print("Predictions on New Farmer Queries (loaded from saved models/):")
    for query in sample_queries:
        prediction = predict_intent(query)
        if prediction["error"]:
            print(f"  Query: {query!r}")
            print(f"    -> Handled Safely: {prediction['error']}\n")
        else:
            print(f"  Query: \"{prediction['query']}\"")
            print(
                f"    -> Predicted Intent: {prediction['intent']} "
                f"(confidence: {prediction['confidence']:.2%})\n"
            )
    print("=" * 75)


if __name__ == "__main__":
    main()
