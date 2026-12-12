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
from sklearn.neural_network import MLPClassifier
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

# Build Neural Network pipeline
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=0.001,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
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
print("=== NEURAL NETWORK CLASSIFIER ===")
print("Experiment: E1 - Without G1 and G2")
print("Hidden layers: 32, 16")
print("Activation function: ReLU")
print("Optimizer: Adam")
print("Learning rate: 0.001")
print("Alpha: 0.001")
print("Maximum iterations: 1000")
print("Early stopping: Enabled")
print("Validation fraction: 0.15")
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
        "Model": "Neural Network",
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
    "results/neural_network_cv_results.csv",
    index=False
)

print("\nResults saved successfully.")
print("Neural Network evaluation completed successfully.")