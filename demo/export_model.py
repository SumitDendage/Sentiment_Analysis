"""Export the saved model to demo/model.json for the in-browser demo.

Run from the repository root after retraining:

    python demo/export_model.py

It reads the Bag-of-Words vectoriser (c1_BoW_Sentiment_Model.pkl) and the
Gaussian Naive Bayes classifier (c2_Classifier_Sentiment_Model) and writes
their parameters, plus the stop-word list the notebooks use, as JSON.
"""
import json
import pickle
import re
from pathlib import Path

import joblib
import numpy as np
from nltk.corpus import stopwords

ROOT = Path(__file__).resolve().parent.parent


def short(x):
    return float(f'{x:.10g}')


def main():
    with open(ROOT / 'c1_BoW_Sentiment_Model.pkl', 'rb') as f:
        cv = pickle.load(f)
    clf = joblib.load(ROOT / 'c2_Classifier_Sentiment_Model')

    stop = set(stopwords.words('english'))
    stop.discard('not')
    # The cleaning step keeps letters only, so words with apostrophes can never match.
    stop = sorted(w for w in stop if re.fullmatch('[a-z]+', w))

    model = {
        'source': 'Exported from c1_BoW_Sentiment_Model.pkl (CountVectorizer) and c2_Classifier_Sentiment_Model (GaussianNB)',
        'stopwords': stop,
        'vocabulary': {k: int(v) for k, v in cv.vocabulary_.items()},
        'classes': [int(c) for c in clf.classes_],
        'class_log_prior': [short(v) for v in np.log(clf.class_prior_)],
        'theta': [[short(v) for v in row] for row in clf.theta_],
        'var': [[short(v) for v in row] for row in clf.var_],
    }
    out = ROOT / 'demo' / 'model.json'
    out.write_text(json.dumps(model, separators=(',', ':')))
    print(f'wrote {out} ({out.stat().st_size // 1024} KB, {len(model["vocabulary"])} terms)')


if __name__ == '__main__':
    main()
