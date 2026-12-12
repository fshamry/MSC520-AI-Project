import pandas as pd
from sklearn.model_selection import train_test_split

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Define target: 1 = Fail, 0 = Pass
y = (df["G3"] < 10).astype(int)

# Define experimental scenarios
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

# Create identical student partitions
train_indices, test_indices = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("=== EXPERIMENTAL DESIGN ===")

for name, X in experiments.items():

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    assert "G3" not in X.columns
    assert "absences" not in X.columns
    assert not set(train_indices).intersection(test_indices)

    print(f"\n=== EXPERIMENT {name} ===")
    print("Input features:", X.shape[1])
    print("G1 included:", "G1" in X.columns)
    print("G2 included:", "G2" in X.columns)
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)
    print("Training failures:", y_train.sum())
    print("Testing failures:", y_test.sum())

print("\nExperimental design verified successfully.")