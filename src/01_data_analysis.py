import pandas as pd

# Load the original dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Dataset overview
print("=== DATASET OVERVIEW ===")
print("Number of records:", df.shape[0])
print("Number of columns:", df.shape[1])

# Data quality checks
print("\n=== DATA QUALITY ===")
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", df.duplicated().sum())

# Variable types
print("\n=== DATA TYPES ===")
print(df.dtypes.value_counts())

# Final grade statistics
print("\n=== FINAL GRADE STATISTICS ===")
print(df["G3"].describe())

# Academic performance distribution
print("\n=== STUDENT PERFORMANCE ===")
print("Passed:", (df["G3"] >= 10).sum())
print("Failed:", (df["G3"] < 10).sum())