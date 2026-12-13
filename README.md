# Restaurant Review Sentiment Analysis

Classifies restaurant reviews as **positive** or **negative** with a Bag-of-Words + Naive Bayes NLP pipeline, then uses the saved model to score a fresh batch of unseen reviews — the kind of signal a restaurant can use to track customer satisfaction.

<!-- live:start -->
[![Live demo](https://img.shields.io/badge/Live%20demo-sumitdendage--projects.netlify.app%2Fsentiment--analysis-00C7B7?style=for-the-badge&logo=netlify&logoColor=white)](https://sumitdendage-projects.netlify.app/sentiment-analysis/)
[![CI](https://github.com/SumitDendage/Sentiment_Analysis/actions/workflows/ci.yml/badge.svg)](https://github.com/SumitDendage/Sentiment_Analysis/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live demo: [sumitdendage-projects.netlify.app/sentiment-analysis](https://sumitdendage-projects.netlify.app/sentiment-analysis/)**

[![Screenshot of the live site](docs/screenshot.jpg)](https://sumitdendage-projects.netlify.app/sentiment-analysis/)
<!-- live:end -->

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Naive%20Bayes-F7931E?logo=scikitlearn&logoColor=white)
![NLTK](https://img.shields.io/badge/NLTK-stopwords%20%7C%20stemming-154F5B)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)

## Pipeline

```text
historic reviews (900 labelled) ─> clean text ─> Bag of Words (1,420 features) ─> Gaussian Naive Bayes ─> saved model
fresh reviews (100 unlabelled) ─> same cleaning ─> saved BoW ─> saved classifier ─> predicted sentiments (.tsv)
```

1. **Cleaning** – keep letters only, lower-case, remove English stop words (keeping *not*, which flips sentiment) and apply Porter stemming.
2. **Features** – `CountVectorizer(max_features=1420)` turns each review into a word-count vector.
3. **Model** – Gaussian Naive Bayes trained on an 80/20 split.
4. **Persistence** – the vectoriser (`pickle`) and classifier (`joblib`) are saved so the predictor notebook can reuse them without retraining.

## Results

| Metric | Value |
|---|---|
| Test accuracy | **72.8 %** |
| Confusion matrix (test, 180 reviews) | TN 67 · FP 11 · FN 38 · TP 64 |

The model is cautious with positives (38 false negatives). Multinomial/Bernoulli Naive Bayes, logistic regression or TF-IDF features are natural next experiments.

## Files

| File | Purpose |
|---|---|
| `a1_RestaurantReviews_HistoricDump.tsv` | 900 labelled reviews used for training |
| `a2_RestaurantReviews_FreshDump.tsv` | 100 new reviews to score |
| `b1_Sentiment_Analysis_Model.ipynb` | Cleaning, feature extraction, training and evaluation |
| `b2_Sentiment_Predictor.ipynb` | Loads the saved model and predicts the fresh reviews |
| `c1_BoW_Sentiment_Model.pkl` | Saved Bag-of-Words vectoriser |
| `c2_Classifier_Sentiment_Model` | Saved Naive Bayes classifier |
| `c3_Predicted_Sentiments_Fresh_Dump.tsv` | Fresh reviews with predicted labels (1 = positive, 0 = negative) |

## In-browser demo

`demo/` holds a JavaScript port of the trained model that powers the live demo page:

| File | Purpose |
|---|---|
| `demo/export_model.py` | Exports the saved vectoriser and classifier to `demo/model.json` (run from the repo root after retraining) |
| `demo/sentiment.js` | Porter stemmer (NLTK mode) and Gaussian Naive Bayes scoring, no dependencies |
| `demo/demo.html` | The demo widget shown on the live page |
| `demo/sentiment.test.mjs` | Checks the port against the 100 saved predictions in `c3_Predicted_Sentiments_Fresh_Dump.tsv` |

The port gives the same label as scikit-learn on all 1,000 reviews in the repository. Run the check with `node --test demo/sentiment.test.mjs`.

## Run it

```bash
git clone https://github.com/SumitDendage/Sentiment_Analysis.git
cd Sentiment_Analysis
pip install numpy pandas scikit-learn nltk joblib jupyter
jupyter notebook
```

The notebooks were written for Google Colab and start by mounting Google Drive. Running locally, skip those cells — the data files are already in the repository folder.

## Author

**Sumit Dendage** · [GitHub](https://github.com/SumitDendage) · [LinkedIn](https://www.linkedin.com/in/sumit-dendage-636a50201) · [Medium](https://dendagesumitbalkrishna123.medium.com)
