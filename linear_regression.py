"""Fit a line to a headerless, two-column CSV with batch gradient descent."""

import argparse
from pathlib import Path

import numpy as np


def load_data(path):
    values = np.loadtxt(path, delimiter=",", ndmin=2)
    if values.shape[0] < 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError("Expected at least two rows of finite x,y pairs")
    return values.T


def fit(x, y, epochs=1000, learning_rate=0.0001):
    slope = intercept = 0.0
    with np.errstate(over="raise", invalid="raise"):
        for _ in range(epochs):
            residual = slope * x + intercept - y
            slope -= 2 * learning_rate * np.mean(x * residual)
            intercept -= 2 * learning_rate * np.mean(residual)
    return slope, intercept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data.csv"))
    parser.add_argument("--output", help="Save a plot instead of opening a window")
    args = parser.parse_args()
    try:
        x, y = load_data(args.data)
        slope, intercept = fit(x, y)
        with np.errstate(over="raise", invalid="raise"):
            mse = np.mean((slope * x + intercept - y) ** 2)
    except (OSError, ValueError, FloatingPointError) as exc:
        parser.exit(2, f"Could not fit data: {exc}\n")
    print(f"rows={len(x)} slope={slope:.6f} intercept={intercept:.6f} training_mse={mse:.6f}")
    if args.output:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ax.scatter(x, y, label="Observations")
    endpoints = np.array([x.min(), x.max()])
    ax.plot(endpoints, slope * endpoints + intercept, color="red", label="Fitted line")
    ax.set(xlabel="x", ylabel="y")
    ax.legend()
    if args.output:
        fig.savefig(args.output)
    else:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
