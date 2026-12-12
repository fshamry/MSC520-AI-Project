import pandas as pd
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.dummy import DummyClassifier
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Select Experiment 1 features
X = df.drop(columns=["G1", "G2", "G3", "absences"])

# Reproduce the original split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Majority-class baseline
model = DummyClassifier(strategy="most_frequent")

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc"
}

scores = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

print("=== DUMMY CLASSIFIER BASELINE ===")
print("Strategy: Most Frequent")
print("Cross-validation: 5 folds")
print("Positive class: Fail (1)")

results = []

for metric in scoring:
    values = scores["test_" + metric]
    mean = values.mean()
    std = values.std()

    print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

    results.append({
        "Model": "Dummy Classifier",
        "Metric": metric,
        "Mean": mean,
        "Standard_Deviation": std
    })

# Save actual experimental results
pd.DataFrame(results).to_csv(
    "results/baseline_cv_results.csv",
    index=False
)

print("\nBaseline evaluation completed successfully.")