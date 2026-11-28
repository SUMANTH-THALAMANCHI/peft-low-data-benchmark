"""TF-IDF + Logistic Regression baseline on SST-2 (100 / 500 / 2000 train examples)."""
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

data = load_dataset("nyu-mll/glue", "sst2")
train = data["train"].shuffle(seed=42)
test = data["validation"]  # SST-2 test labels are hidden, so validation is used as test

for n in [100, 500, 2000]:
    sub = train.select(range(n))
    vec = TfidfVectorizer(ngram_range=(1, 2))
    X_train = vec.fit_transform(sub["sentence"])
    X_test = vec.transform(test["sentence"])
    model = LogisticRegression(max_iter=1000).fit(X_train, sub["label"])
    preds = model.predict(X_test)
    print("Examples:", n, "F1:", round(f1_score(test["label"], preds), 3))
