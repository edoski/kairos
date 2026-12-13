"""Held-out checks of the marked transition law actually propagated by Bellman."""

from ..distributional_bellman.research_forecasts import coverage
from ..distributional_bellman.research_kernel import forecast_model


def summarize(blocks, train, rows, train_signals, eval_signals, model):
    """Use training marks for support and subsequent observed trajectories for scoring."""
    if int(train[-1]) + 5 >= int(rows[0]):
        raise ValueError("Training outcomes and evaluation origins must be separated")
    if len(train_signals) != len(train) + 1 or len(eval_signals) != len(rows) + 3:
        raise ValueError("Provide the same contiguous signals as for kernel fit and replay")
    marginal, dependence = forecast_model(blocks, rows, eval_signals, model)
    cells = coverage(blocks, train, rows, train_signals, eval_signals, model)
    return dict(kernel_marginal=marginal, kernel_dependence=dependence, kernel_coverage=cells)
