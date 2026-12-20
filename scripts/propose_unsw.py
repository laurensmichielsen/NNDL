"""Discrete Bayesian optimization over the remaining UNSW configurations."""
from itertools import product

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern


def propose(space, records, metric, seed):
    # Encode each ordered search dimension on the same [0, 1] scale.
    grid = np.array(list(product(*(range(len(values)) for values in space.values()))))
    tried = {tuple(space[k].index(r["params"][k]) for k in space): r[metric]
             for r in records}
    remaining = np.array([row for row in grid if tuple(row) not in tried])
    if not len(remaining):
        raise ValueError("All configurations have been evaluated")
    if len(tried) < 3:
        rng = np.random.default_rng(seed + len(tried))
        selected = remaining[rng.integers(len(remaining))]
    else:
        scale = np.maximum(grid.max(axis=0), 1)
        losses = np.array(list(tried.values()))
        gp = GaussianProcessRegressor(kernel=Matern(length_scale=1, nu=2.5),
                                      optimizer=None, normalize_y=True, alpha=1e-6)
        gp.fit(np.array(list(tried)) / scale, losses)
        mean, std = gp.predict(remaining / scale, return_std=True)
        gain = losses.min() - mean
        z = gain / np.maximum(std, 1e-12)
        improvement = gain * norm.cdf(z) + std * norm.pdf(z)
        selected = remaining[improvement.argmax()]
    return {key: space[key][index] for key, index in zip(space, selected)}
