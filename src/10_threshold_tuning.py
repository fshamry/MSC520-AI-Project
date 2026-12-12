import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_predict
)
from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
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
def create_preprocessor():
    return ColumnTransformer([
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

# Tuned Random Forest: selected in 08_random_forest_tuning.py.
# See results/random_forest_best_parameters.csv.
random_forest = Pipeline([
    ("preprocessing", create_preprocessor()),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=3,
        class_weight="balanced",
        random_state=42
    ))
])

# Tuned Neural Network: selected in 09_neural_network_tuning.py.
# See results/neural_network_best_parameters.csv.
neural_network = Pipeline([
    ("preprocessing", create_preprocessor()),
    ("classifier", MLPClassifier(
        hidden_layer_sizes=(32,),
        activation="relu",
        solver="adam",
        alpha=0.001,
        learning_rate_init=0.005,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=30,
        random_state=42
    ))
])

models = {
    "Random Forest": random_forest,
    "Neural Network": neural_network
}

# Five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Threshold search space
thresholds = np.round(
    np.arange(0.10, 0.91, 0.05),
    2
)

all_results = []
best_results = []

print("=== CLASSIFICATION THRESHOLD TUNING ===")
print("Experiment: E1")
print("Training records:", len(X_train))
print("Threshold candidates:", len(thresholds))
print("Optimization metric: F1-score")
print("Positive class: Fail (1)")

for model_name, model in models.items():

    print(f"\n=== {model_name.upper()} ===")

    # Generate out-of-fold probabilities
    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    model_results = []

    for threshold in thresholds:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        result = {
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy_score(
                y_train, predictions
            ),
            "Precision": precision_score(
                y_train, predictions,
                zero_division=0
            ),
            "Recall": recall_score(
                y_train, predictions,
                zero_division=0
            ),
            "F1": f1_score(
                y_train, predictions,
                zero_division=0
            )
        }

        model_results.append(result)
        all_results.append(result)

    model_df = pd.DataFrame(model_results)

    # Default threshold results
    default = model_df[
        model_df["Threshold"] == 0.50
    ].iloc[0]

    # Select highest F1-score
    best = model_df.sort_values(
        by=["F1", "Recall", "Threshold"],
        ascending=[False, False, True]
    ).iloc[0]

    best_results.append(best.to_dict())

    print("\nDefault threshold: 0.50")
    print(f"Accuracy: {default['Accuracy']:.4f}")
    print(f"Precision: {default['Precision']:.4f}")
    print(f"Recall: {default['Recall']:.4f}")
    print(f"F1-score: {default['F1']:.4f}")

    print("\nBest threshold:", best["Threshold"])
    print(f"Accuracy: {best['Accuracy']:.4f}")
    print(f"Precision: {best['Precision']:.4f}")
    print(f"Recall: {best['Recall']:.4f}")
    print(f"F1-score: {best['F1']:.4f}")

    improvement = best["F1"] - default["F1"]

    print(f"F1 improvement: {improvement:.4f}")

# Save experimental results
results_df = pd.DataFrame(all_results)
best_df = pd.DataFrame(best_results)

results_df.to_csv(
    "results/threshold_search_results.csv",
    index=False
)

best_df.to_csv(
    "results/best_thresholds.csv",
    index=False
)

# Plot F1-score against classification threshold
plt.figure(figsize=(9, 5))

for model_name in models:

    subset = results_df[
        results_df["Model"] == model_name
    ]

    plt.plot(
        subset["Threshold"],
        subset["F1"],
        marker="o",
        label=model_name
    )

plt.axvline(
    x=0.50,
    linestyle="--",
    color="gray",
    label="Default threshold"
)

plt.title("Classification Threshold vs F1-score")
plt.xlabel("Classification Threshold")
plt.ylabel("F1-score")
plt.xticks(thresholds, rotation=45)
plt.ylim(0, 1)
plt.legend()
plt.grid(alpha=0.25)
plt.tight_layout()

plt.savefig(
    "results/threshold_comparison.png",
    dpi=300
)

plt.close()

print("\n=== OUTPUT FILES ===")
print("threshold_search_results.csv")
print("best_thresholds.csv")
print("threshold_comparison.png")

print("\nThreshold tuning completed successfully.")
