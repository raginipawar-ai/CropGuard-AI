"""
Agriculture FAQ Information Retrieval System for CropGuard AI.

This module helps farmers find answers to common farming questions using:
  1. A structured Pandas FAQ dataset (42 general agriculture FAQs)
  2. NLP text preprocessing
  3. TF-IDF vectorization (Scikit-learn TfidfVectorizer)
  4. Cosine similarity matching with a configurable threshold
"""

from pathlib import Path
import sys

import pandas as pd
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Ensure the project root is on sys.path so `python src\nlp\information_retrieval.py`
# works directly from the CropGuard-AI folder on Windows.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.nlp.text_preprocessing import (
    _ensure_nltk_resource,
    clean_text,
    remove_punctuation,
    remove_stopwords,
    to_lowercase,
    tokenize_words,
)

# Configurable minimum similarity score (between 0.0 and 1.0).
# If the best FAQ match scores below this threshold, we do not guess an answer.
DEFAULT_SIMILARITY_THRESHOLD = 0.18

# Cache the default built index so repeated calls to search_answer() stay fast.
_CACHED_FAQ_INDEX: dict | None = None


def load_faq_data() -> pd.DataFrame:
    """
    Create and return a structured Pandas DataFrame of 42 agriculture FAQs.

    Covers 7 key topics (6 FAQs each):
      - Plant diseases
      - Irrigation
      - Fertilizers
      - Soil health
      - Crop selection
      - Weather
      - Pest management
    """
    faq_records = [
        # --- 1. Plant Diseases (6) ---
        {
            "category": "Plant diseases",
            "question": "Why are dark brown spots and yellow rings appearing on tomato leaves?",
            "answer": (
                "Dark brown spots with rings on older tomato leaves are commonly linked to "
                "fungal leaf spot or early blight. Remove heavily affected lower leaves, "
                "avoid wetting foliage when watering, improve plant spacing for airflow, "
                "and consult a local agricultural extension officer if spots continue spreading."
            ),
        },
        {
            "category": "Plant diseases",
            "question": "What causes white powdery coating on squash, cucumber, or pumpkin leaves?",
            "answer": (
                "A white, flour-like coating on leaf surfaces is typically powdery mildew, "
                "a fungal infection favored by warm days and humid nights. Prune crowded leaves "
                "to improve air circulation, water at the soil level rather than overhead, "
                "and avoid excess nitrogen fertilizer."
            ),
        },
        {
            "category": "Plant diseases",
            "question": "How can I prevent fungal root rot in seedlings and vegetable crops?",
            "answer": (
                "Root rot usually develops in soggy, poorly drained soil. Use well-draining "
                "soil or raised beds, avoid overwatering, sanitize pots or tools before planting, "
                "and practice crop rotation instead of replanting in the same infected spot."
            ),
        },
        {
            "category": "Plant diseases",
            "question": "Why are my plant leaves curling and turning yellow even when soil is moist?",
            "answer": (
                "Leaf curling and yellowing in moist soil can result from viral infections "
                "spread by sap-sucking insects, vascular wilt, or root damage. Inspect the "
                "underside of leaves for aphids or whiteflies, isolate severely infected plants, "
                "and check roots for browning or mushiness."
            ),
        },
        {
            "category": "Plant diseases",
            "question": "What should I do when orange or brown rust powder appears under wheat leaves?",
            "answer": (
                "Orange or reddish-brown powdery pustules on cereal leaves indicate rust disease. "
                "Grow rust-resistant varieties in future seasons, remove volunteer host plants "
                "after harvest, and seek local extension advice promptly if infection spreads."
            ),
        },
        {
            "category": "Plant diseases",
            "question": "How does crop rotation help reduce plant diseases in the field?",
            "answer": (
                "Many plant pathogens survive in crop residue and soil for one or more seasons. "
                "Rotating to a non-host crop family breaks the disease life cycle and lowers "
                "infection pressure naturally."
            ),
        },
        # --- 2. Irrigation (6) ---
        {
            "category": "Irrigation",
            "question": "What is the best time of day to irrigate crops to reduce water loss?",
            "answer": (
                "Early morning is generally the best time to irrigate because cooler air and "
                "calmer winds reduce evaporation, and leaves dry quickly in sunlight, which "
                "also lowers the risk of leaf diseases."
            ),
        },
        {
            "category": "Irrigation",
            "question": "Why is drip irrigation more water-efficient than flood irrigation?",
            "answer": (
                "Drip irrigation delivers water slowly and directly to the plant root zone, "
                "minimizing evaporation, surface runoff, and weed growth between crop rows."
            ),
        },
        {
            "category": "Irrigation",
            "question": "How can farmers check soil moisture before deciding when to water?",
            "answer": (
                "Check moisture a few inches below the soil surface by hand or with a soil "
                "moisture sensor. Water only when the root zone begins to feel dry rather than "
                "watering on a rigid calendar schedule."
            ),
        },
        {
            "category": "Irrigation",
            "question": "What problems are caused by overwatering and waterlogging in fields?",
            "answer": (
                "Waterlogging pushes oxygen out of the soil pores, suffocating plant roots, "
                "slowing nutrient uptake, and encouraging root rot and fungal diseases."
            ),
        },
        {
            "category": "Irrigation",
            "question": "How does mulching help conserve irrigation water around plants?",
            "answer": (
                "Applying organic mulch such as straw or dried leaves over soil shields the "
                "surface from direct sun and wind, keeping soil cooler and reducing moisture "
                "evaporation."
            ),
        },
        {
            "category": "Irrigation",
            "question": "Why do sandy soils need more frequent irrigation than clay soils?",
            "answer": (
                "Sandy soils have large pore spaces so water drains quickly, meaning they need "
                "lighter, more frequent irrigation, whereas clay soils hold water longer but "
                "require careful drainage."
            ),
        },
        # --- 3. Fertilizers (6) ---
        {
            "category": "Fertilizers",
            "question": "What do the three numbers N, P, and K mean on a fertilizer bag?",
            "answer": (
                "N-P-K stands for Nitrogen (N) for leafy green growth, Phosphorus (P) for "
                "strong root and flower development, and Potassium (K) for overall plant vigor, "
                "water regulation, and disease resilience."
            ),
        },
        {
            "category": "Fertilizers",
            "question": "Why do older lower plant leaves turn pale yellow when nitrogen is low?",
            "answer": (
                "Nitrogen is mobile inside plants, so when soil nitrogen is deficient, the plant "
                "moves nitrogen from older lower leaves to new upper growth, turning the lower "
                "leaves pale yellow."
            ),
        },
        {
            "category": "Fertilizers",
            "question": "Why is split nitrogen application better than applying all urea at once?",
            "answer": (
                "Applying nitrogen in split doses aligned with crop growth stages reduces nutrient "
                "loss through leaching or runoff and helps plants absorb fertilizer more efficiently."
            ),
        },
        {
            "category": "Fertilizers",
            "question": "What happens if farmers apply too much nitrogen fertilizer to crops?",
            "answer": (
                "Excess nitrogen causes overly tall, soft leafy growth with fewer flowers or "
                "fruits, attracts sap-sucking pests, increases lodging risk, and can burn roots "
                "or pollute groundwater."
            ),
        },
        {
            "category": "Fertilizers",
            "question": "How do organic compost and farmyard manure complement chemical fertilizers?",
            "answer": (
                "Compost and well-rotted manure release nutrients slowly while adding organic "
                "matter that improves soil structure, water retention, and beneficial microbial life."
            ),
        },
        {
            "category": "Fertilizers",
            "question": "Should fertilizer be applied based on a soil test report?",
            "answer": (
                "Yes. Soil testing reveals which nutrients are already sufficient and which are "
                "deficient, helping farmers avoid wasted expense and balanced-nutrient mistakes."
            ),
        },
        # --- 4. Soil Health (6) ---
        {
            "category": "Soil health",
            "question": "Why is soil pH important for plant nutrient availability?",
            "answer": (
                "Soil pH controls how easily plant roots can absorb nutrients. Most field crops "
                "grow best in slightly acidic to neutral soil (around pH 6.0 to 7.0), because "
                "extreme acidity or alkalinity locks up key nutrients."
            ),
        },
        {
            "category": "Soil health",
            "question": "How should farmers collect a representative soil sample for testing?",
            "answer": (
                "Collect small soil cores from several random spots across a uniform field at "
                "root depth (avoiding edges, compost piles, or wet patches), mix them cleanly "
                "in a bucket, and send a composite sample to a soil lab."
            ),
        },
        {
            "category": "Soil health",
            "question": "How can farmers improve hard, compacted clay soil naturally?",
            "answer": (
                "Add organic matter such as compost or cover crops, avoid working or driving on "
                "soil when it is soaking wet, and use deep-rooted cover crops to break up "
                "compacted layers over time."
            ),
        },
        {
            "category": "Soil health",
            "question": "What causes white salt crust on the surface of irrigated farmland?",
            "answer": (
                "White surface crusts usually indicate soil salinity from dissolved salts left "
                "behind as irrigation water evaporates. Improving drainage, flushing salts with "
                "good-quality water, and adding organic matter can help manage salinity."
            ),
        },
        {
            "category": "Soil health",
            "question": "How do legumes and green manure crops enrich soil fertility?",
            "answer": (
                "Legumes such as chickpeas, soybeans, and sunhemp host nitrogen-fixing bacteria "
                "in their root nodules, naturally adding nitrogen and organic matter when "
                "incorporated or rotated."
            ),
        },
        {
            "category": "Soil health",
            "question": "Why should farmers avoid burning leftover crop residue in the field?",
            "answer": (
                "Burning crop residue destroys valuable organic matter, kills beneficial soil "
                "microbes, dries out the topsoil, and creates air pollution. Composting or "
                "incorporating residue protects long-term soil fertility."
            ),
        },
        # --- 5. Crop Selection (6) ---
        {
            "category": "Crop selection",
            "question": "What factors should a farmer consider before selecting a crop to plant?",
            "answer": (
                "Key factors include local climate and seasonal rainfall, soil type and pH, "
                "irrigation water availability, crop duration, pest history, and local market demand."
            ),
        },
        {
            "category": "Crop selection",
            "question": "Which types of crops are suitable for regions with low rainfall or drought risk?",
            "answer": (
                "Drought-tolerant crops such as millets (pearl millet, finger millet), sorghum, "
                "chickpea, sesame, and pigeon pea generally perform better under low or erratic "
                "rainfall than water-intensive crops."
            ),
        },
        {
            "category": "Crop selection",
            "question": "Why is choosing certified disease-resistant seed varieties recommended?",
            "answer": (
                "Certified seeds offer reliable germination, genetic purity, and built-in "
                "tolerance to common local diseases, reducing crop failure and pesticide costs."
            ),
        },
        {
            "category": "Crop selection",
            "question": "What is intercropping and how does it benefit small farms?",
            "answer": (
                "Intercropping means growing two or more complementary crops together in the same "
                "field—such as a cereal with a nitrogen-fixing legume—to maximize land use, "
                "suppress weeds, and reduce total crop failure risk."
            ),
        },
        {
            "category": "Crop selection",
            "question": "Why should wheat or cereal crops be rotated with pulses or oilseeds?",
            "answer": (
                "Rotating cereals with pulses improves soil nitrogen levels, disrupts cereal-specific "
                "weeds and pests, and supports healthier yields over multiple seasons."
            ),
        },
        {
            "category": "Crop selection",
            "question": "How does soil drainage affect choosing between rice and upland crops?",
            "answer": (
                "Low-lying heavy soils that hold standing water suit paddy rice, while well-drained "
                "loamy soils are better for maize, vegetables, pulses, and oilseeds."
            ),
        },
        # --- 6. Weather (6) ---
        {
            "category": "Weather",
            "question": "How can farmers protect young seedlings from sudden frost or cold nights?",
            "answer": (
                "Cover sensitive seedlings overnight with breathable cloth or row covers, apply "
                "light mulch around roots, and water soil lightly before a frost event because "
                "moist soil holds and releases heat better than dry soil."
            ),
        },
        {
            "category": "Weather",
            "question": "Why should pesticide or foliar fertilizer spraying be avoided during strong winds?",
            "answer": (
                "Spraying in strong winds causes spray drift onto unintended areas, wastes product, "
                "reduces leaf coverage, and creates health and environmental hazards."
            ),
        },
        {
            "category": "Weather",
            "question": "How does prolonged high humidity affect standing crops?",
            "answer": (
                "Extended high humidity keeps leaf surfaces wet for long periods, creating ideal "
                "conditions for fungal and bacterial diseases such as blight, mildew, and blast."
            ),
        },
        {
            "category": "Weather",
            "question": "What precautions help crops cope with an unexpected heatwave?",
            "answer": (
                "Irrigate during cool early morning hours, maintain organic mulch to lower soil "
                "temperature, avoid heavy pruning during peak heat, and delay transplanting "
                "sensitive seedlings until temperatures moderate."
            ),
        },
        {
            "category": "Weather",
            "question": "How should farmers prepare fields ahead of heavy rain or storm warnings?",
            "answer": (
                "Clear surface drainage channels so excess water can exit quickly, harvest mature "
                "produce if possible, stake tall plants, and store harvested grain in dry, raised "
                "areas."
            ),
        },
        {
            "category": "Weather",
            "question": "Why is dry sunny weather important during grain harvesting and storage?",
            "answer": (
                "Dry weather allows grain to dry properly before storage, preventing mold growth, "
                "sprouting, and post-harvest spoilage."
            ),
        },
        # --- 7. Pest Management (6) ---
        {
            "category": "Pest management",
            "question": "What is Integrated Pest Management (IPM) in agriculture?",
            "answer": (
                "Integrated Pest Management combines regular field scouting, resistant crop "
                "varieties, beneficial natural predators, clean field hygiene, and targeted "
                "treatments only when pest levels cross damaging thresholds."
            ),
        },
        {
            "category": "Pest management",
            "question": "How can farmers identify and manage aphid infestations on vegetable crops?",
            "answer": (
                "Aphids cluster on tender shoots and leaf undersides, causing curled leaves and "
                "sticky honeydew. Inspect plants regularly, encourage natural predators like "
                "ladybugs, rinse light clusters with water, or use mild neem-based or "
                "extension-recommended options."
            ),
        },
        {
            "category": "Pest management",
            "question": "Why is it important to protect beneficial insects like ladybugs and bees?",
            "answer": (
                "Pollinators such as bees boost fruit and seed set, while predatory insects like "
                "ladybugs and lacewings naturally eat crop pests like aphids and mites."
            ),
        },
        {
            "category": "Pest management",
            "question": "How do pheromone traps and yellow sticky traps help in pest control?",
            "answer": (
                "Traps help farmers detect pest arrival early, monitor population levels, and "
                "reduce adult flying pests such as whiteflies, fruit flies, or moths without "
                "blanket spraying."
            ),
        },
        {
            "category": "Pest management",
            "question": "Why should weeds be controlled early in a crop's growth stage?",
            "answer": (
                "Young crops face intense competition from weeds for sunlight, water, and soil "
                "nutrients, and weeds can also shelter crop pests and diseases."
            ),
        },
        {
            "category": "Pest management",
            "question": "What safety steps should farmers follow before using any crop protection spray?",
            "answer": (
                "Confirm the exact pest or disease first, read the product label instructions, "
                "wear protective gloves and mask, avoid spraying near water sources or flowering "
                "pollinators, and follow recommended pre-harvest waiting periods."
            ),
        },
    ]

    faq_df = pd.DataFrame(faq_records)
    faq_df.insert(0, "faq_id", range(1, len(faq_df) + 1))
    return faq_df


def preprocess_query(query: str) -> str:
    """
    Preprocess an FAQ question or farmer query for TF-IDF matching.

    Steps: lowercase -> clean -> remove punctuation -> tokenize ->
           remove stopwords -> noun & verb lemmatization -> join back as text.
    """
    if query is None or not isinstance(query, str) or not query.strip():
        return ""

    lowercased = to_lowercase(query)
    cleaned = clean_text(lowercased)
    no_punct = remove_punctuation(cleaned)
    tokens = tokenize_words(no_punct)
    filtered_tokens = remove_stopwords(tokens)

    # Lemmatize nouns first ('leaves' -> 'leaf'), then verbs ('spraying' -> 'spray')
    # so different word forms match cleanly during FAQ search.
    if _ensure_nltk_resource("corpora/wordnet", "wordnet"):
        lemmatizer = WordNetLemmatizer()
        lemmatized_tokens = [
            lemmatizer.lemmatize(lemmatizer.lemmatize(tok, pos="n"), pos="v")
            for tok in filtered_tokens
        ]
    else:
        lemmatized_tokens = filtered_tokens

    return " ".join(lemmatized_tokens).strip()


def build_faq_index(faq_df: pd.DataFrame | None = None) -> dict:
    """
    Preprocess all FAQ questions and build a TF-IDF search index.

    Returns a dictionary containing:
      - faq_df:     DataFrame of FAQs with preprocessed questions
      - vectorizer: Fitted TfidfVectorizer
      - matrix:     TF-IDF matrix of all FAQ questions
    """
    if faq_df is None:
        faq_df = load_faq_data()

    if faq_df.empty or "question" not in faq_df.columns:
        raise ValueError("FAQ DataFrame is empty or missing the 'question' column.")

    indexed_df = faq_df.copy()
    indexed_df["processed_question"] = indexed_df["question"].apply(preprocess_query)

    # Use unigrams + bigrams so short phrases like "soil ph" or "drip irrigation"
    # match accurately against incoming farmer questions.
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    faq_matrix = vectorizer.fit_transform(indexed_df["processed_question"])

    return {
        "faq_df": indexed_df,
        "vectorizer": vectorizer,
        "matrix": faq_matrix,
    }


def _get_default_faq_index() -> dict:
    """Build and cache the default FAQ index once for fast repeated searches."""
    global _CACHED_FAQ_INDEX
    if _CACHED_FAQ_INDEX is None:
        _CACHED_FAQ_INDEX = build_faq_index()
    return _CACHED_FAQ_INDEX


def search_answer(
    query: str,
    threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    faq_index: dict | None = None,
) -> dict:
    """
    Search the agriculture FAQ index for the most relevant answer using cosine similarity.

    Args:
        query:     Farmer's natural-language question.
        threshold: Minimum cosine similarity score (0.0 to 1.0) required to accept a match.
        faq_index: Optional pre-built index dictionary from build_faq_index().

    Returns:
        A dictionary containing matched status, category, matched question,
        answer, similarity score, and any handling message.
    """
    # Validate threshold range cleanly.
    if not isinstance(threshold, (int, float)) or not (0.0 <= float(threshold) <= 1.0):
        return {
            "query": query,
            "found": False,
            "category": None,
            "matched_question": None,
            "answer": None,
            "similarity_score": 0.0,
            "message": "Invalid similarity threshold: must be between 0.0 and 1.0.",
        }

    # Handle empty or non-string queries safely.
    if query is None or not isinstance(query, str):
        return {
            "query": query,
            "found": False,
            "category": None,
            "matched_question": None,
            "answer": None,
            "similarity_score": 0.0,
            "message": "Invalid input: please provide your question as text.",
        }

    if not query.strip():
        return {
            "query": query,
            "found": False,
            "category": None,
            "matched_question": None,
            "answer": None,
            "similarity_score": 0.0,
            "message": "Empty query: please type an agriculture question.",
        }

    processed_query = preprocess_query(query)
    if not processed_query:
        return {
            "query": query,
            "found": False,
            "category": None,
            "matched_question": None,
            "answer": None,
            "similarity_score": 0.0,
            "message": "No meaningful words remained after preprocessing your question.",
        }

    try:
        index = faq_index if faq_index is not None else _get_default_faq_index()
        vectorizer = index["vectorizer"]
        faq_matrix = index["matrix"]
        faq_df = index["faq_df"]

        # Convert the farmer's query into a TF-IDF vector using the fitted vocabulary.
        query_vector = vectorizer.transform([processed_query])

        # Compute cosine similarity between the query vector and every FAQ question.
        similarity_scores = cosine_similarity(query_vector, faq_matrix)[0]
        best_idx = int(similarity_scores.argmax())
        best_score = float(similarity_scores[best_idx])

        # Do NOT guess an answer if the similarity score is below the threshold.
        if best_score < float(threshold):
            return {
                "query": query,
                "found": False,
                "category": None,
                "matched_question": None,
                "answer": None,
                "similarity_score": round(best_score, 4),
                "message": (
                    f"No relevant answer was found (best similarity {best_score:.4f} "
                    f"is below threshold {threshold:.2f}). Please rephrase your "
                    "agriculture question."
                ),
            }

        best_row = faq_df.iloc[best_idx]
        return {
            "query": query,
            "found": True,
            "category": str(best_row["category"]),
            "matched_question": str(best_row["question"]),
            "answer": str(best_row["answer"]),
            "similarity_score": round(best_score, 4),
            "message": "Match found.",
        }
    except Exception as error:
        return {
            "query": query,
            "found": False,
            "category": None,
            "matched_question": None,
            "answer": None,
            "similarity_score": 0.0,
            "message": f"Search failed: {error}",
        }


def main() -> None:
    """Build the FAQ index and demonstrate retrieval on 12 sample queries."""
    print("=" * 75)
    print("CropGuard AI - Agriculture FAQ Information Retrieval System")
    print("=" * 75)

    # 1. Load structured FAQ dataset and build TF-IDF index
    faq_df = load_faq_data()
    faq_index = build_faq_index(faq_df)

    print(f"Total FAQs Loaded    : {len(faq_df)}")
    print(f"Categories Covered   : {list(faq_df['category'].unique())}")
    print(f"TF-IDF Features      : {len(faq_index['vectorizer'].vocabulary_)}")
    print(f"Similarity Threshold : {DEFAULT_SIMILARITY_THRESHOLD:.2f}\n")

    # 2. Test 10+ sample questions (including agriculture queries + out-of-scope + empty)
    sample_queries = [
        "My tomato leaves have brown spots with yellow rings, what is wrong?",
        "When is the best time of day to water crops?",
        "What do the N, P, and K numbers mean on a fertilizer bag?",
        "How do I collect soil samples from my field for testing?",
        "Which crops grow well in low rainfall or drought conditions?",
        "Why shouldn't I spray pesticides when it is windy outside?",
        "How can I control aphids on my vegetable plants?",
        "Why is white salt crust forming on top of my irrigated soil?",
        "How does crop rotation help prevent plant diseases?",
        "What happens if I apply too much nitrogen fertilizer?",
        # Unrelated question to test threshold (should NOT guess):
        "How do I fix a flat tire on a motorcycle?",
        # Empty query to test safe handling:
        "   ",
    ]

    print("-" * 75)
    for idx, query in enumerate(sample_queries, start=1):
        result = search_answer(
            query,
            threshold=DEFAULT_SIMILARITY_THRESHOLD,
            faq_index=faq_index,
        )
        print(f"Query {idx:2d}: {query!r}")
        print(f"  Similarity Score : {result['similarity_score']:.4f}")
        if result["found"]:
            print(f"  Category         : {result['category']}")
            print(f"  Matched Question : {result['matched_question']}")
            print(f"  Relevant Answer  : {result['answer']}\n")
        else:
            print(f"  Result           : {result['message']}\n")

    print("=" * 75)


if __name__ == "__main__":
    main()
