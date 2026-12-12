# Student Academic Performance Prediction

MSC 520 – Artificial Intelligence

Repository: https://github.com/fshamry/MSC520-AI-Project

## Project Overview

This project investigates the use of machine learning
to predict students at risk of academic failure.

Two classification algorithms are implemented and
compared: Random Forest and Artificial Neural Network
(MLP). A Dummy Classifier is used as a baseline.

## Dataset

The project uses the Portuguese language dataset
from the UCI Student Performance dataset.

- Total records: 649
- Original variables: 33
- Passed students: 549
- Failed students: 100
- Missing values: 0
- Duplicate records: 0

The target variable is derived from the final grade (G3):

- 0 = Pass (G3 >= 10)
- 1 = Fail (G3 < 10)

## Experimental Design

Three experimental scenarios are evaluated:

| Experiment | Input Features | Previous Grades |
|---|---:|---|
| E1 | 29 | None |
| E2 | 30 | G1 |
| E3 | 31 | G1 and G2 |

The final grade and cumulative absences are excluded
from all input feature sets.

## Methodology

- Exploratory data analysis
- Stratified 80/20 training and testing split
- One-hot encoding of categorical variables
- Standardization of numerical variables
- Five-fold stratified cross-validation
- Hyperparameter optimization using GridSearchCV
- Classification threshold optimization
- Independent held-out test evaluation

All hyperparameters and classification thresholds
are selected using training data only.

## Project Structure

    Fawaz_AI_Project/
    ├── data/
    ├── src/
    ├── results/
    ├── examples/       # Standalone learning example (not project results)
    ├── report/
    ├── slides/
    ├── environment.md
    ├── requirements.txt
    ├── .gitignore
    └── README.md

## Installation

Use Python 3.12.7 (the original experimental version).
See [environment.md](environment.md) for the original environment.

From the project root, create an isolated environment and install dependencies:

```cmd
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

On Linux/macOS, activate with `source .venv/bin/activate` instead.
Dataset attribution and access instructions are in [data/README.md](data/README.md).

## Execution

Run the following commands from the project root
directory in sequence. Script 02 creates the results directory.
Run in a separate copy when reproducing results: the scripts overwrite existing
CSV and PNG outputs. Keep the original experimental outputs for comparison.

    python src/01_data_analysis.py
    python src/02_visualization.py
    python src/03_preprocessing.py
    python src/04_feature_preparation.py
    python src/05_baseline.py
    python src/06_random_forest.py
    python src/07_neural_network.py
    python src/08_random_forest_tuning.py
    python src/09_neural_network_tuning.py
    python src/10_threshold_tuning.py
    python src/11_experiments.py
    python src/12_multi_experiment_training.py
    python src/13_final_evaluation.py

The E1 tuning outputs are produced by scripts 08–10; script 12 performs
E2/E3 selection. Script 13 uses the recorded, fixed hyperparameters and
thresholds, rather than selecting them again on the test set.
Development scores used for selection are not independent test scores.
The standalone `examples/tuning_example.py` uses a different dataset and
is not required for reproduction of this project.

## Independent Test Results

| Experiment | Model | Accuracy | Precision | Recall | F1 | AUROC |
|---|---|---:|---:|---:|---:|---:|
| Baseline | Dummy | 0.8462 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| E1 | Random Forest | 0.8308 | 0.4545 | 0.5000 | 0.4762 | 0.8173 |
| E1 | Neural Network | 0.6462 | 0.1389 | 0.2500 | 0.1786 | 0.4550 |
| E2 | Random Forest | 0.8462 | 0.5000 | 0.7500 | 0.6000 | 0.8945 |
| E2 | Neural Network | 0.9000 | 0.6667 | 0.7000 | 0.6829 | 0.8945 |
| E3 | Random Forest | 0.8692 | 0.5484 | 0.8500 | 0.6667 | 0.9486 |
| E3 | Neural Network | 0.9000 | 0.6667 | 0.7000 | 0.6829 | 0.9364 |

## Results Visualization

![Final F1 Comparison](results/final_f1_comparison.png)

## Key Findings

- Random Forest achieved better performance without
  previous grades in Experiment E1.
- Random Forest in E3 achieved the highest recall
  (85%) and AUROC (0.9486).
- Neural Network in E2 and E3 achieved the highest
  accuracy (90%) and F1-score (0.6829).
- Previous academic grades generally improved
  predictive performance.
- Accuracy alone is insufficient for evaluating
  imbalanced classification problems.

## Limitations

- Relatively small dataset.
- Imbalanced target classes.
- Only 20 failure cases in the independent test set.
- Potential overfitting and limited generalizability.
- No external dataset validation.
- Development results may be optimistic because
  they were used for model and threshold selection.

## Ethical Considerations

The predictions should support educational
interventions rather than replace human judgement.

Student privacy, fairness, transparency and the
consequences of incorrect predictions must be
considered before real-world deployment.

## Dataset Source

UCI Machine Learning Repository - Student Performance.

https://doi.org/10.24432/C5TG7T

## AI Assistance

ChatGPT was used to assist with technical terminology translation and clarification, experimental design, code generation and debugging, report drafting and editing, formatting, and verification and interpretation of experimental results.
