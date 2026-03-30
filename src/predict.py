import pickle
from preprocess import clean_text

# ─────────────────────────────────────────────
# Load saved model and vectorizer
# ─────────────────────────────────────────────
def load_model():
    with open("models/fake_news_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("models/tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer


# ─────────────────────────────────────────────
# Predict a single article
# ─────────────────────────────────────────────
def predict_news(text, model, vectorizer):
    """
    Takes a raw news article string.
    Returns 'REAL' or 'FAKE' with confidence score.
    """
    # Clean the text the same way we cleaned during training
    cleaned = clean_text(text)
    
    # Convert to TF-IDF numbers using the SAME vectorizer
    vectorized = vectorizer.transform([cleaned])
    
    # Predict
    prediction = model.predict(vectorized)[0]
    
    # Get confidence (decision function score)
    score = model.decision_function(vectorized)[0]
    confidence = round(abs(score) / (abs(score) + 1) * 100, 2)
    
    label = "REAL" if prediction == 1 else "FAKE"
    return label, confidence


# ─────────────────────────────────────────────
# Main — test with sample articles
# ─────────────────────────────────────────────
if __name__ == "__main__":
    model, vectorizer = load_model()
    print("Model loaded successfully!\n")
    
    # Sample articles to test
    test_articles = [
        # {
        #     "title": "Test Article 1",
        #     "text": (
        #         "The president signed a new bill today that will increase funding "
        #         "for public schools across the country. The legislation passed with "
        #         "bipartisan support in both the Senate and the House."
        #     )
        # },
        # {
        #     "title": "Test Article 2",
        #     "text": (
        #         "SHOCKING: Government secretly putting microchips in vaccines!! "
        #         "Anonymous sources reveal the deep state plan to control citizens. "
        #         "Share this before they delete it!! 100% PROOF inside."
        #     )
        # },
        {
            "title": "Test Article 3 — Enter your own",
            "text": input("Paste your own news article text (or press Enter to skip): ") or "skip"
        }
    ]
    
    print("=" * 55)
    for article in test_articles:
        if article["text"] == "skip":
            continue
        label, confidence = predict_news(article["text"], model, vectorizer)
        icon = "✓" if label == "REAL" else "✗"
        print(f"\n{article['title']}")
        print(f"  Result     : {icon} {label}")
        print(f"  Confidence : {confidence}%")
        print(f"  Preview    : {article['text'][:80]}...")
        print("-" * 55)
