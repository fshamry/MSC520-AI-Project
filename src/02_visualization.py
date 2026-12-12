import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load dataset
df = pd.read_csv("data/student-por.csv", sep=";")

# Create output directory
output = Path("results")
output.mkdir(exist_ok=True)

# Final grade distribution
plt.figure(figsize=(9, 5))
plt.hist(df["G3"], bins=range(22), color="steelblue",
         edgecolor="black", align="left")
plt.title("Distribution of Final Student Grades")
plt.xlabel("Final Grade (G3)")
plt.ylabel("Number of Students")
plt.xticks(range(21))
plt.tight_layout()
plt.savefig(output / "final_grade_distribution.png", dpi=300)
plt.close()

# Pass and fail distribution
passed = (df["G3"] >= 10).sum()
failed = (df["G3"] < 10).sum()

plt.figure(figsize=(7, 5))
bars = plt.bar(
    ["Pass", "Fail"],
    [passed, failed],
    color=["steelblue", "indianred"]
)
plt.bar_label(bars)
plt.title("Student Performance Class Distribution")
plt.ylabel("Number of Students")
plt.ylim(0, 650)
plt.tight_layout()
plt.savefig(output / "class_distribution.png", dpi=300)
plt.close()

print("Charts generated successfully.")