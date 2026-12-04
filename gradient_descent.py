"""Visualize gradient descent on a periodic surface."""

import argparse

import numpy as np


def z_function(x, y):
    return np.sin(5 * x) * np.cos(5 * y) / 5


def calculate_derivative(x, y):
    return np.cos(5 * x) * np.cos(5 * y), -np.sin(5 * x) * np.sin(5 * y)


def descent_path(steps=200, learning_rate=0.01):
    points = [(0.7, 0.4)]
    for _ in range(steps):
        x, y = points[-1]
        dx, dy = calculate_derivative(x, y)
        points.append((x - learning_rate * dx, y - learning_rate * dy))
    return np.array(points).T


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Save the complete trajectory as an image")
    args = parser.parse_args()
    if args.output:
        import matplotlib
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation

    x, y = descent_path()
    z = z_function(x, y)
    grid = np.linspace(-1, 1, 50)
    xx, yy = np.meshgrid(grid, grid)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(xx, yy, z_function(xx, yy), alpha=0.45, cmap="viridis")
    ax.set(xlabel="x", ylabel="y", zlabel="z")
    line, = ax.plot([], [], [], color="purple", linewidth=2)
    point, = ax.plot([], [], [], "o", color="magenta")

    def draw(i):
        line.set_data_3d(x[:i + 1], y[:i + 1], z[:i + 1])
        point.set_data_3d(x[i:i + 1], y[i:i + 1], z[i:i + 1])
        ax.set_title(f"Step {i} | z = {z[i]:.4f}")

    if args.output:
        draw(len(z) - 1)
        fig.savefig(args.output)
    else:
        animation = FuncAnimation(fig, draw, frames=len(z), interval=30, repeat=False)
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
