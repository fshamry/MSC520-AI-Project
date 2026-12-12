# Experimental Environment

## Hardware Configuration

| Component | Specification |
|---|---|
| Processor | 12th Gen Intel Core i7-1255U |
| Physical CPU Cores | 10 |
| Logical Processors | 12 |
| RAM | 15.83 GB |

## Software Configuration

| Component | Version |
|---|---|
| Operating System | Microsoft Windows 11 Home |
| OS Build | 26200 |
| Architecture | 64-bit |
| Python | 3.12.7 |
| NumPy | 1.26.4 |
| Pandas | 2.2.2 |
| Scikit-learn | 1.5.1 |
| Matplotlib | 3.9.2 |
| Code Editor | Visual Studio Code |

## Experimental Configuration

- Random seed: 42
- Training split: 80% (519 records)
- Testing split: 20% (130 records)
- Cross-validation: Stratified 5-fold
- Positive class: Fail (1)
- Optimization metric: F1-score
- Model execution: CPU-based

## Computational Performance

Training and prediction times were measured using
Python's time.perf_counter() function during the
final independent evaluation.

Execution times may vary depending on hardware,
system workload and software configuration.

## Reproducibility

The required Python library versions are recorded
in requirements.txt.

Fixed random seeds and consistent data partitions
were used to improve experimental reproducibility.

Minor differences in execution time and numerical
results may occur across computing environments.

## Reproduction Notes

Run the scripts from the project root in the order documented in README.md.
Use a separate copy to avoid overwriting the archived experimental outputs.
The original environment is recorded above; the pinned requirements list direct
dependencies, not a complete transitive dependency lockfile.
