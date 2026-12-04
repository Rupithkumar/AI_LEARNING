# AI Learning · Gradient descent from scratch

Two runnable Python experiments connect the update rule to its result. One fits a straight line to 100 observations. The other traces an optimizer across a three-dimensional surface with several local minima.

## Run locally or on a headless machine

Tested with Python 3.12 on Linux. From the repository root, run:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python linear_regression.py --output regression.png
python gradient_descent.py --output surface.png
python -m unittest -v
```

In Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`. On a graphical desktop, omit `--output` to open the regression plot or watch the surface animation. For a batch job, use a writable output path. Each command writes one image and exits.

## Experiments

| Experiment | Method | Reproducible result |
| --- | --- | --- |
| Linear regression | Batch updates of slope and intercept using the mean squared error gradient, starting at zero | With the bundled CSV, 1,000 updates at a learning rate of 0.0001 yield slope 1.477744, intercept 0.088937 and training MSE 112.614810. |
| Surface optimization | Analytic partial derivatives of sin(5x) cos(5y) / 5 | Starting at (0.7, 0.4), 200 steps at a learning rate of 0.01 bring the objective to approximately −0.200000. |

For another regression dataset, pass `--data path/to/data.csv`. Supply two numeric columns in x,y order without a header. The default step size was chosen for the bundled example and may diverge on differently scaled features. The reported MSE measures fit on the training rows. A held-out evaluation would be needed to estimate predictive performance.

The tests cover the headerless dataset, a line with a known negative slope, finite-difference verification of the analytic gradient, and loss along the descent path.
