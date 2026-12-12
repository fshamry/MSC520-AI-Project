# Standalone learning example using the scikit-learn breast cancer dataset.
# Not part of the student performance experiments or reported results.
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold

X, y = load_breast_cancer(return_X_y=True)

model = RandomForestClassifier(random_state=42)

param_grid = {
    "n_estimators": [100, 200],
    "max_depth": [5, 10, None],
    "min_samples_leaf": [1, 3, 5],
    "class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    estimator=model,
    param_grid=param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1,
    error_score="raise"
)

search.fit(X, y)

print("=== HYPERPARAMETER TUNING EXAMPLE ===")
print("Best parameters:", search.best_params_)
print("Best CV F1-score:", search.best_score_)