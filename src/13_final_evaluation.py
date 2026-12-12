import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from time import perf_counter

from sklearn.model_selection import train_test_split
from sklearn.compose import (
    ColumnTransformer,
    make_column_selector
)
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve
)

# Output directory
output = Path("results")
output.mkdir(exist_ok=True)

# Load original dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Experimental scenarios
experiments = {
    "E1": df.drop(
        columns=["G1", "G2", "G3", "absences"]
    ),
    "E2": df.drop(
        columns=["G2", "G3", "absences"]
    ),
    "E3": df.drop(
        columns=["G3", "absences"]
    )
}

# Reproduce the original split
train_indices, test_indices = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

y_train = y.loc[train_indices]
y_test = y.loc[test_indices]

assert len(train_indices) == 519
assert len(test_indices) == 130
assert not set(train_indices).intersection(test_indices)

# Fixed parameters selected during model development.
# E1: random_forest_best_parameters.csv and neural_network_best_parameters.csv.
# E2/E3: multi_experiment_best_parameters.csv (all in results/).
rf_parameters = {
    "E1": {
        "n_estimators": 200,
        "max_depth": 5,
        "min_samples_leaf": 3,
        "class_weight": "balanced"
    },
    "E2": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 5,
        "class_weight": "balanced"
    },
    "E3": {
        "n_estimators": 100,
        "max_depth": 10,
        "min_samples_leaf": 3,
        "class_weight": "balanced"
    }
}

mlp_parameters = {
    "E1": {
        "hidden_layer_sizes": (32,),
        "alpha": 0.001,
        "learning_rate_init": 0.005
    },
    "E2": {
        "hidden_layer_sizes": (32,),
        "alpha": 0.1,
        "learning_rate_init": 0.005
    },
    "E3": {
        "hidden_layer_sizes": (16,),
        "alpha": 0.001,
        "learning_rate_init": 0.005
    }
}

# Fixed classification thresholds selected before independent testing.
# E1: best_thresholds.csv; E2/E3: multi_experiment_cv_results.csv.
thresholds = {
    "E1": {
        "Random Forest": 0.50,
        "Neural Network": 0.25
    },
    "E2": {
        "Random Forest": 0.50,
        "Neural Network": 0.30
    },
    "E3": {
        "Random Forest": 0.45,
        "Neural Network": 0.40
    }
}

# Create preprocessing pipeline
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

# Store evaluation results
all_results = []
all_predictions = []
roc_results = {}

# Evaluation function
def evaluate_model(
    experiment,
    model_name,
    model,
    X_train,
    X_test,
    threshold
):

    # Train using training data only
    start = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start

    # Generate independent test predictions
    start = perf_counter()

    probabilities = model.predict_proba(
        X_test
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    prediction_time = perf_counter() - start

    # Calculate evaluation metrics
    accuracy = accuracy_score(
        y_test, predictions
    )

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(
        y_test, probabilities
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    result = {
        "Experiment": experiment,
        "Model": model_name,
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUROC": auc,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time
    }

    all_results.append(result)

    # Save predictions for error analysis
    for index, actual, predicted, probability in zip(
        X_test.index,
        y_test,
        predictions,
        probabilities
    ):

        all_predictions.append({
            "Experiment": experiment,
            "Model": model_name,
            "Record_Index": index,
            "Actual": actual,
            "Predicted": predicted,
            "Failure_Score": probability
        })

    # Display evaluation results
    print(f"\n=== {experiment} - {model_name} ===")
    print(f"Threshold: {threshold:.2f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"AUROC: {auc:.4f}")

    print(f"True Negatives: {tn}")
    print(f"False Positives: {fp}")
    print(f"False Negatives: {fn}")
    print(f"True Positives: {tp}")

    print(f"Training time: {training_time:.4f} s")
    print(f"Prediction time: {prediction_time:.4f} s")

    # Save confusion matrix figure
    model_slug = model_name.lower().replace(" ", "_")

    fig, ax = plt.subplots(figsize=(6, 5))

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Pass", "Fail"]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        f"{experiment} - {model_name}"
    )

    plt.tight_layout()

    plt.savefig(
        output / (
            f"{experiment}_{model_slug}"
            "_confusion_matrix.png"
        ),
        dpi=300
    )

    plt.close()

    # Store ROC curve data
    fpr, tpr, _ = roc_curve(
        y_test,
        probabilities
    )

    roc_results[(experiment, model_name)] = (
        fpr, tpr, auc
    )


print("=== FINAL INDEPENDENT TESTING ===")
print("Training records:", len(train_indices))
print("Testing records:", len(test_indices))
print("Testing pass:", (y_test == 0).sum())
print("Testing fail:", (y_test == 1).sum())
print("Positive class: Fail (1)")
print("All parameters and thresholds are fixed.")

# Evaluate Dummy Classifier
X = experiments["E1"]

evaluate_model(
    "Baseline",
    "Dummy Classifier",
    DummyClassifier(strategy="most_frequent"),
    X.loc[train_indices],
    X.loc[test_indices],
    0.50
)

# Evaluate both models in all experiments
for experiment, X in experiments.items():

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    # Random Forest
    rf_model = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=42,
            **rf_parameters[experiment]
        ))
    ])

    # Neural Network
    mlp_model = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", MLPClassifier(
            activation="relu",
            solver="adam",
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=30,
            random_state=42,
            **mlp_parameters[experiment]
        ))
    ])

    models = {
        "Random Forest": rf_model,
        "Neural Network": mlp_model
    }

    for model_name, model in models.items():

        evaluate_model(
            experiment,
            model_name,
            model,
            X_train,
            X_test,
            thresholds[experiment][model_name]
        )

# Save numerical results
results_df = pd.DataFrame(all_results)

results_df.to_csv(
    output / "final_test_results.csv",
    index=False
)

# Save individual test predictions
pd.DataFrame(all_predictions).to_csv(
    output / "final_test_predictions.csv",
    index=False
)

# Plot ROC curves for each experiment
for experiment in experiments:

    plt.figure(figsize=(7, 6))

    for model_name in [
        "Random Forest",
        "Neural Network"
    ]:

        fpr, tpr, auc = roc_results[
            (experiment, model_name)
        ]

        plt.plot(
            fpr,
            tpr,
            linewidth=2,
            label=f"{model_name} (AUC = {auc:.3f})"
        )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random prediction"
    )

    plt.title(f"ROC Curves - Experiment {experiment}")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.xlim(0, 1)
    plt.ylim(0, 1.02)
    plt.legend(loc="lower right")
    plt.grid(alpha=0.25)
    plt.tight_layout()

    plt.savefig(
        output / f"{experiment}_roc_curves.png",
        dpi=300
    )

    plt.close()

# Final F1-score comparison
comparison = results_df[
    results_df["Experiment"] != "Baseline"
].pivot(
    index="Experiment",
    columns="Model",
    values="F1"
)

ax = comparison.plot(
    kind="bar",
    figsize=(9, 6),
    color=["darkorange", "steelblue"]
)

for container in ax.containers:

    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3
    )

plt.title("Independent Test F1-score Comparison")
plt.xlabel("Experiment")
plt.ylabel("F1-score")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend()
plt.grid(axis="y", alpha=0.25)
plt.tight_layout()

plt.savefig(
    output / "final_f1_comparison.png",
    dpi=300
)

plt.close()

# Display final evaluation summary
print("\n" + "=" * 75)
print("FINAL INDEPENDENT TEST RESULTS")
print("=" * 75)

columns = [
    "Experiment",
    "Model",
    "Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "AUROC"
]

print(
    results_df[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n=== OUTPUT FILES ===")
print("final_test_results.csv")
print("final_test_predictions.csv")
print("7 confusion matrix figures")
print("3 ROC curve figures")
print("final_f1_comparison.png")

print("\nFinal independent testing completed successfully.")