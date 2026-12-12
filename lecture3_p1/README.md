# Homework 3 · P1 · Alima Bazenova

Run `python3 practice.py` in this directory with NumPy and Matplotlib installed.
The script creates norms.png and errors.png and prints the results saved in output.txt.

1. Divide each of 10,000 Euclidean unit vectors by its p-norm to draw each boundary. The axes and diagonals attain the sharp bounds [1, sqrt(2)] and [1/sqrt(2), 1] for p=1 and infinity.
2. Compare central differences with the formulas from 7a, 7c and 8c. Use five standard normal samples per check, seed 3 and target y=1. All maximum absolute errors are below 1e-9.
3. For the cubic, the exact errors are 3h+h² and h². The first three steps give slopes near 1 and 2. For tiny steps, subtracting nearly equal values loses precision and division by h amplifies rounding errors.
