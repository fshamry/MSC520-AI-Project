import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define the target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Exclude the target and potentially unavailable information
X = df.drop(columns=["G1", "G2", "G3", "absences"])

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=== DATA PREPARATION ===")
print("Total records:", len(df))
print("Input features:", X.shape[1])

print("\n=== TRAINING SET ===")
print("Records:", len(X_train))
print(y_train.value_counts().sort_index())

print("\n=== TESTING SET ===")
print("Records:", len(X_test))
print(y_test.value_counts().sort_index())

print("\n=== FEATURE TYPES ===")
print(X.dtypes.value_counts())

print("\nData preparation completed successfully.")