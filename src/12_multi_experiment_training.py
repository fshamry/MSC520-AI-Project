import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV,
    cross_val_predict
)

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

from sklearn.metrics import (
    make_scorer,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Output directory
output = Path("results")
output.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Define experimental scenarios
experiments = {
    "E2": df.drop(
        columns=["G2", "G3", "absences"]
    ),
    "E3": df.drop(
        columns=["G3", "absences"]
    )
}

# Reproduce the original data split
train_indices, test_indices = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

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

# Random Forest parameter grid
rf_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [5, 10, None],
    "classifier__min_samples_leaf": [1, 3, 5],
    "classifier__class_weight": [None, "balanced"]
}

# Neural Network parameter grid
mlp_grid = {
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

# Classification threshold candidates
thresholds = np.round(
    np.arange(0.10, 0.91, 0.05),
    2
)

# Store experimental results
summary_results = []
parameter_results = []
threshold_results = []

print("=== MULTI-EXPERIMENT MODEL TRAINING ===")
print("Experiments: E2 and E3")
print("Training records:", len(train_indices))
print("Reserved testing records:", len(test_indices))
print("Optimization metric: F1-score")
print("Positive class: Fail (1)")

# Run experiments
for experiment_name, X in experiments.items():

    X_train = X.loc[train_indices]
    y_train = y.loc[train_indices]

    print(f"\n{'=' * 55}")
    print(f"EXPERIMENT {experiment_name}")
    print(f"{'=' * 55}")

    print("Input features:", X_train.shape[1])
    print("Training records:", len(X_train))
    print("G1 included:", "G1" in X.columns)
    print("G2 included:", "G2" in X.columns)

    # Random Forest pipeline
    rf_model = Pipeline([
        ("preprocessing", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            random_state=42
        ))
    ])

    # Neural Network pipeline
    mlp_model = Pipeline([
        ("preprocessing", create_preprocessor()),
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

    models = {
        "Random Forest": (rf_model, rf_grid),
        "Neural Network": (mlp_model, mlp_grid)
    }

    # Train and optimize each model
    for model_name, (model, grid) in models.items():

        print(f"\n--- {model_name.upper()} ---")

        search = GridSearchCV(
            estimator=model,
            param_grid=grid,
            scoring=scoring,
            refit="f1",
            cv=cv,
            n_jobs=-1,
            verbose=1,
            return_train_score=True,
            error_score="raise"
        )

        # Hyperparameter tuning using training data only
        search.fit(X_train, y_train)

        print("\nBest hyperparameters:")

        for parameter, value in search.best_params_.items():

            print(f"{parameter}: {value}")

            parameter_results.append({
                "Experiment": experiment_name,
                "Model": model_name,
                "Parameter": parameter,
                "Value": str(value)
            })

        best_index = search.best_index_
        cv_results = search.cv_results_

        cv_f1 = cv_results[
            "mean_test_f1"
        ][best_index]

        cv_f1_std = cv_results[
            "std_test_f1"
        ][best_index]

        train_f1 = cv_results[
            "mean_train_f1"
        ][best_index]

        mean_fit_time = cv_results[
            "mean_fit_time"
        ][best_index]

        print("\nBest configuration CV results:")

        for metric in scoring:

            mean = cv_results[
                "mean_test_" + metric
            ][best_index]

            std = cv_results[
                "std_test_" + metric
            ][best_index]

            print(f"{metric}: {mean:.4f} (+/- {std:.4f})")

        print(f"Training F1: {train_f1:.4f}")
        print(f"Validation F1: {cv_f1:.4f}")
        print(
            f"Generalization gap: "
            f"{train_f1 - cv_f1:.4f}"
        )

        # Save full grid search results
        model_slug = model_name.lower().replace(" ", "_")

        pd.DataFrame(cv_results).to_csv(
            output / (
                f"{experiment_name}_{model_slug}"
                "_grid_search.csv"
            ),
            index=False
        )

        # Generate out-of-fold probabilities
        probabilities = cross_val_predict(
            search.best_estimator_,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1
        )[:, 1]

        # Threshold optimization
        current_threshold_results = []

        for threshold in thresholds:

            predictions = (
                probabilities >= threshold
            ).astype(int)

            result = {
                "Experiment": experiment_name,
                "Model": model_name,
                "Threshold": threshold,
                "Accuracy": accuracy_score(
                    y_train, predictions
                ),
                "Precision": precision_score(
                    y_train,
                    predictions,
                    zero_division=0
                ),
                "Recall": recall_score(
                    y_train,
                    predictions,
                    zero_division=0
                ),
                "F1": f1_score(
                    y_train,
                    predictions,
                    zero_division=0
                ),
                "AUROC": roc_auc_score(
                    y_train,
                    probabilities
                )
            }

            current_threshold_results.append(result)
            threshold_results.append(result)

        threshold_df = pd.DataFrame(
            current_threshold_results
        )

        # Default threshold performance
        default = threshold_df[
            threshold_df["Threshold"] == 0.50
        ].iloc[0]

        # Select the best threshold
        best = threshold_df.sort_values(
            by=["F1", "Recall", "Threshold"],
            ascending=[False, False, True]
        ).iloc[0]

        print("\nDefault threshold: 0.50")
        print(f"Default F1: {default['F1']:.4f}")

        print("\nBest threshold results:")
        print(f"Threshold: {best['Threshold']:.2f}")
        print(f"Accuracy: {best['Accuracy']:.4f}")
        print(f"Precision: {best['Precision']:.4f}")
        print(f"Recall: {best['Recall']:.4f}")
        print(f"F1-score: {best['F1']:.4f}")
        print(f"AUROC: {best['AUROC']:.4f}")

        print(
            f"F1 improvement: "
            f"{best['F1'] - default['F1']:.4f}"
        )

        # Store summary
        summary_results.append({
            "Experiment": experiment_name,
            "Model": model_name,
            "Input_Features": X_train.shape[1],
            "Training_Records": len(X_train),
            "CV_F1_Mean": cv_f1,
            "CV_F1_Std": cv_f1_std,
            "Training_F1": train_f1,
            "Generalization_Gap": train_f1 - cv_f1,
            "Default_Threshold_F1": default["F1"],
            "Best_Threshold": best["Threshold"],
            "Accuracy": best["Accuracy"],
            "Precision": best["Precision"],
            "Recall": best["Recall"],
            "F1": best["F1"],
            "AUROC": best["AUROC"],
            "Mean_Fit_Time": mean_fit_time
        })

        print(
            f"\n{experiment_name} - "
            f"{model_name} completed successfully."
        )

# Save all experimental summaries
summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    output / "multi_experiment_cv_results.csv",
    index=False
)

# Save best hyperparameters
pd.DataFrame(parameter_results).to_csv(
    output / "multi_experiment_best_parameters.csv",
    index=False
)

# Save threshold search results
pd.DataFrame(threshold_results).to_csv(
    output / "multi_experiment_threshold_results.csv",
    index=False
)

# Display final comparison
print("\n" + "=" * 65)
print("EXPERIMENTAL RESULTS SUMMARY")
print("=" * 65)

columns = [
    "Experiment",
    "Model",
    "Best_Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1",
    "AUROC"
]

print(
    summary_df[columns].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\n=== OUTPUT FILES ===")
print("multi_experiment_cv_results.csv")
print("multi_experiment_best_parameters.csv")
print("multi_experiment_threshold_results.csv")
print("Individual grid search CSV files")

print("\nAll experiments completed successfully.")
print("Independent testing data remains unused.")