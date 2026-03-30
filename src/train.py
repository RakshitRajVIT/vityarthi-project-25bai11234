import os
import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

from preprocess import clean_text

# ─────────────────────────────────────────────
# STEP 1: Load and merge the two CSV files
# ─────────────────────────────────────────────
print("Loading datasets...")
fake = pd.read_csv("data/Fake.csv")
true = pd.read_csv("data/True.csv")

# STEP 2: Add labels — 0 = Fake, 1 = Real
fake["label"] = 0
true["label"] = 1

# Merge and shuffle
df = pd.concat([fake, true], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Total articles: {len(df)}")
print(f"Fake: {len(fake)}  |  Real: {len(true)}")

# ─────────────────────────────────────────────
# STEP 3: Clean the text
# ─────────────────────────────────────────────
print("\nCleaning text...")
df["clean_text"] = df["text"].apply(clean_text)
print("Cleaning done!")

# ─────────────────────────────────────────────
# STEP 4: TF-IDF Vectorization
# ─────────────────────────────────────────────
print("\nApplying TF-IDF vectorization...")
vectorizer = TfidfVectorizer(max_features=5000)

X = vectorizer.fit_transform(df["clean_text"])
y = df["label"]

print(f"Feature matrix shape: {X.shape}")

# ─────────────────────────────────────────────
# STEP 5: Train / Test Split (80% / 20%)
# ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples : {X_train.shape[0]}")
print(f"Testing samples  : {X_test.shape[0]}")

# ─────────────────────────────────────────────
# STEP 6: Train the Model
# ─────────────────────────────────────────────
print("\nTraining model...")
model = PassiveAggressiveClassifier(max_iter=50)
model.fit(X_train, y_train)
print("Training complete!")

# ─────────────────────────────────────────────
# STEP 7: Evaluate the Model
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n{'='*40}")
print(f"  Accuracy : {accuracy * 100:.2f}%")
print(f"{'='*40}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Fake", "Real"]))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"              Predicted")
print(f"              Fake   Real")
print(f"Actual Fake  [ {cm[0][0]:5d}  {cm[0][1]:5d} ]")
print(f"Actual Real  [ {cm[1][0]:5d}  {cm[1][1]:5d} ]")

# ─────────────────────────────────────────────
# STEP 8: Save the Model and Vectorizer
# ─────────────────────────────────────────────
os.makedirs("models", exist_ok=True)

with open("models/fake_news_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("\nModel saved  →  models/fake_news_model.pkl")
print("Vectorizer saved  →  models/tfidf_vectorizer.pkl")
print("\nDone! Run predict.py to test on new articles.")
