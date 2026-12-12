# Dataset Documentation

## Dataset Source

Dataset: Student Performance Dataset

Repository: UCI Machine Learning Repository

Author: Paulo Cortez

Year: 2008

Source:
https://archive.ics.uci.edu/dataset/320/student+performance

DOI:
https://doi.org/10.24432/C5TG7T

## Dataset License

Creative Commons Attribution 4.0 International
(CC BY 4.0).

https://creativecommons.org/licenses/by/4.0/

## Dataset Description

This project uses the Portuguese language dataset
collected from two Portuguese secondary schools.

- File: student-por.csv
- Number of records: 649
- Number of columns: 33
- Missing values: 0
- Duplicate records: 0
- Passed students: 549
- Failed students: 100

## Target Variable

The final grade (G3) is converted into a binary
classification target:

- Class 0: Pass (G3 >= 10)
- Class 1: Fail (G3 < 10)

## Files

- student-por.csv: Original dataset used in the project.
- student.txt: Original attribute descriptions.

The original dataset is retained without modification.
Feature transformations are performed during model
training.

## Data Access Instructions

1. Visit the official UCI dataset website.
2. Download the Student Performance dataset.
3. Extract the downloaded archive.
4. Locate student-por.csv and student.txt.
5. Place both files inside the data directory.

The CSV file uses a semicolon as its delimiter.

## Citation

Cortez, P. (2008). Student Performance.
UCI Machine Learning Repository.
https://doi.org/10.24432/C5TG7T

## Ethical Considerations

The dataset contains demographic, academic,
family and behavioural information.

It is used for educational research purposes.
Predictions should support student assistance
rather than punitive or discriminatory decisions.

## Attribution and Transformations

The source files are redistributed under CC BY 4.0 with attribution to Paulo
Cortez and the UCI Machine Learning Repository. The project derives a binary
target and selects and transforms features in memory; the source CSV and
attribute documentation are not edited by the experiment scripts.
