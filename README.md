# Student Details:
 ## Name: Rakshit Raj
 ## Registration number: 25BAI11234
 ## Course Code: CSA2001

# Fake News Detection using NLP

A machine learning project that classifies news articles as **REAL** or **FAKE** using Natural Language Processing (NLP) and a Passive Aggressive Classifier.

---

## Project Structure

```
fake-news-detection/
├── data/
│   ├── Fake.csv
│   └── True.csv
├── models/
│   ├── fake_news_model.pkl       ← created after training
│   └── tfidf_vectorizer.pkl      ← created after training
├── src/
│   ├── preprocess.py             ← text cleaning functions
│   ├── train.py                  ← train and save the model
│   └── predict.py                ← load model and predict
├── requirements.txt
└── README.md
```

---

## Dataset

- Source: [Kaggle - Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
- `Fake.csv` — ~23,500 fake news articles (label = 0)
- `True.csv` — ~21,400 real news articles (label = 1)
- Columns used: `text`

---

## How It Works

1. **Load data** — merge Fake.csv and True.csv, add labels
2. **Clean text** — lowercase, remove URLs/numbers/punctuation/stopwords
3. **TF-IDF** — convert text into numerical feature vectors (top 5000 words)
4. **Split** — 80% training, 20% testing
5. **Train** — Passive Aggressive Classifier
6. **Evaluate** — accuracy, confusion matrix, classification report
7. **Save** — model and vectorizer saved as `.pkl` files
8. **Predict** — load saved files and classify new articles

---

## Setup and Usage

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add dataset
Place `Fake.csv` and `True.csv` inside the `data/` folder.

### 3. Train the model
```bash
cd fake-news-detection
python src/train.py
```

### 4. Predict on new articles
```bash
python src/predict.py
```

---

## Results

| Metric   | Score  |
|----------|--------|
| Accuracy | ~89%   |
| Model    | Passive Aggressive Classifier |
| Features | TF-IDF (5000 features) |

---

## Tech Stack

- Python 3.13+
- pandas, numpy
- scikit-learn
- NLTK
