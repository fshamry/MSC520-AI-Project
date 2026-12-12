import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)
from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Select Experiment 1 features
X = df.drop(columns=["G1", "G2", "G3", "absences"])

# Stratified data splitting
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Define preprocessing
preprocessor = ColumnTransformer([
    (
        "categorical",
        OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ),
        make_column_selector(dtype_include=object)
    ),
    (
        "numerical",
        StandardScaler(),
        make_column_selector(dtype_include="number")
    )
])

# Build Random Forest pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42
    ))
])

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Define evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": make_scorer(
        precision_score, zero_division=0
    ),
    "recall": make_scorer(
        recall_score, zero_division=0
    ),
    "f1": make_scorer(
        f1_score, zero_division=0
    ),
    "roc_auc": "roc_auc"
}

# Train and evaluate using training data only
scores = cross_validate(
    model,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    error_score="raise"
)

# Display experimental configuration
print("=== RANDOM FOREST CLASSIFIER ===")
print("Experiment: E1 - Without G1 and G2")
print("Number of trees: 100")
print("Class weight: Balanced")
print("Random state: 42")
print("Cross-validation: 5 folds")
print("Positive class: Fail (1)")
print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])

# Calculate and display results
print("\n=== CROSS-VALIDATION RESULTS ===")

results = []

for metric in scoring:
    values = scores["test_" + metric]
    mean = values.mean()
    std = values.std()

    print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

    results.append({
        "Model": "Random Forest",
        "Experiment": "E1",
        "Metric": metric,
        "Mean": mean,
        "Standard_Deviation": std
    })

# Display computational performance
print("\n=== COMPUTATIONAL PERFORMANCE ===")
print(f"Mean training time: {scores['fit_time'].mean():.4f} seconds")

# Save actual experimental results
pd.DataFrame(results).to_csv(
    "results/random_forest_cv_results.csv",
    index=False
)

print("\nResults saved successfully.")
print("Random Forest evaluation completed successfully.")