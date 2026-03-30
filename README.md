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
- **pandas** — data manipulation and loading
- **numpy** — numerical computations
- **scikit-learn** — machine learning (Passive Aggressive Classifier, TF-IDF, metrics)
- **NLTK** — natural language processing (stopwords, tokenization)

---

## Example Usage

### Training a new model
```bash
python src/train.py
```
Expected output:
```
Accuracy: 0.8956
Classification Report:
              precision    recall  f1-score   support
           0       0.90      0.89      0.89      4687
           1       0.89      0.90      0.90      4573
```

### Making predictions
```bash
python src/predict.py
```
Enter a news article snippet:
```
Input: "The government announced new economic policies..."
Prediction: REAL (confidence: 0.92)
```

---

## Model Details

- **Algorithm**: Passive Aggressive Classifier
- **Vector size**: 5000 TF-IDF features
- **F1-Score**: ~0.89 for both real and fake classes
- **Training time**: ~2-3 minutes on average hardware

---

## Limitations

- Model is trained only on English news articles
- Performs best on news article format (may struggle with social media)
- Does not explain *why* an article is classified as fake
- Cannot detect deepfakes or manipulated images
- Performance drops on articles outside the dataset domain

---

## Future Improvements

- Add LSTM/transformer models (BERT, RoBERTa) for better accuracy
- Implement explainability (LIME, SHAP) to show key features
- Extend to multilingual datasets
- Real-time API endpoint for predictions
- GUI interface for non-technical users
- Detect satire and opinion articles separately

---

## Installation Issues

**ModuleNotFoundError**: Ensure all packages are installed
```bash
pip install --upgrade -r requirements.txt
```

**Memory issues**: If working with large datasets, increase available RAM or reduce dataset sample

---

## Author

- **Name**: Rakshit Raj
- **Registration**: 25BAI11234
- **Course**: CSA2001
