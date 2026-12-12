import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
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

# Reproduce the original data split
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
        activation="relu",
        solver="adam",
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42
    ))
])

# Hyperparameter search space
param_grid = {
    "classifier__hidden_layer_sizes": [
        (16,),
        (32,),
        (32, 16)
    ],
    "classifier__alpha": [
        0.001,
        0.01,
        0.1
    ],
    "classifier__learning_rate_init": [
        0.001,
        0.005
    ]
}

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

# Configure grid search
search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring=scoring,
    refit="f1",
    cv=cv,
    n_jobs=-1,
    verbose=1,
    return_train_score=True,
    error_score="raise"
)

print("=== NEURAL NETWORK HYPERPARAMETER TUNING ===")
print("Experiment: E1 - Without G1 and G2")
print("Training records:", len(X_train))
print("Input features:", X_train.shape[1])
print("Parameter combinations: 18")
print("Cross-validation folds: 5")
print("Total cross-validation fits: 90")
print("Optimization metric: F1-score")
print("Positive class: Fail (1)")

# Perform tuning using training data only
search.fit(X_train, y_train)

# Display best hyperparameters
print("\n=== BEST HYPERPARAMETERS ===")

for parameter, value in search.best_params_.items():
    print(f"{parameter}: {value}")

# Extract best configuration results
best_index = search.best_index_
cv_results = search.cv_results_

print("\n=== BEST CONFIGURATION CV RESULTS ===")

results = []

for metric in scoring:

    mean = cv_results[
        "mean_test_" + metric
    ][best_index]

    std = cv_results[
        "std_test_" + metric
    ][best_index]

    print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

    results.append({
        "Model": "Tuned Neural Network",
        "Experiment": "E1",
        "Metric": metric,
        "Mean": mean,
        "Standard_Deviation": std
    })

# Compare training and validation F1-scores
print("\n=== TRAINING AND VALIDATION COMPARISON ===")

train_f1 = cv_results[
    "mean_train_f1"
][best_index]

validation_f1 = cv_results[
    "mean_test_f1"
][best_index]

print(f"Mean training F1: {train_f1:.4f}")
print(f"Mean validation F1: {validation_f1:.4f}")
print(f"F1 generalization gap: {train_f1 - validation_f1:.4f}")

# Computational performance
print("\n=== COMPUTATIONAL PERFORMANCE ===")

mean_fit_time = cv_results[
    "mean_fit_time"
][best_index]

print(f"Mean training time: {mean_fit_time:.4f} seconds")

# Save best configuration metrics
pd.DataFrame(results).to_csv(
    "results/neural_network_tuned_cv_results.csv",
    index=False
)

# Save all grid search results
pd.DataFrame(cv_results).to_csv(
    "results/neural_network_grid_search.csv",
    index=False
)

# Save best hyperparameters
pd.DataFrame(
    list(search.best_params_.items()),
    columns=["Parameter", "Value"]
).to_csv(
    "results/neural_network_best_parameters.csv",
    index=False
)

print("\n=== OUTPUT FILES ===")
print("neural_network_tuned_cv_results.csv")
print("neural_network_grid_search.csv")
print("neural_network_best_parameters.csv")

print("\nNeural Network tuning completed successfully.")