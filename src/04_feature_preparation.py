import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target
y = (df["G3"] < 10).astype(int)

# Select features for Experiment 1
X = df.drop(columns=["G1", "G2", "G3", "absences"])

# Stratified data splitting
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Identify feature types
categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

# Define preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("categorical",
         OneHotEncoder(handle_unknown="ignore",
                       sparse_output=False),
         categorical_features),

        ("numerical",
         StandardScaler(),
         numerical_features)
    ]
)

# Fit on training data only
X_train_processed = preprocessor.fit_transform(X_train)

# Transform testing data
X_test_processed = preprocessor.transform(X_test)

# Display results
print("=== FEATURE PREPARATION ===")
print("Categorical features:", len(categorical_features))
print("Numerical features:", len(numerical_features))

print("\n=== BEFORE PREPROCESSING ===")
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)

print("\n=== AFTER PREPROCESSING ===")
print("Training shape:", X_train_processed.shape)
print("Testing shape:", X_test_processed.shape)

print("\nFeature preparation completed successfully.")