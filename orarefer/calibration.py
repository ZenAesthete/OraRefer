"""Posterior correction, temperature scaling and Monte Carlo dropout summaries of the image model.

- prior_correction: training samples the classes evenly (cancer twice as often), so logits are shifted by
  log(train_freq / sampling_freq) to return to the training class frequencies (Saerens et al., 2002).
- fit_temperature / apply_temperature: temperature scaling on internal validation patients (Guo et al., 2017).
- mc_summary: from MC dropout probability samples (samples x photos x classes), the mean posterior, its entropy,
  the mutual information (total minus expected entropy) and the top-two margin.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def prior_correction(logits, sampling_freq, train_freq):
    sampling_freq, train_freq = np.asarray(sampling_freq, float), np.asarray(train_freq, float)
    return np.asarray(logits, float) + np.log(train_freq / train_freq.sum()) - np.log(sampling_freq / sampling_freq.sum())


def fit_temperature(logits, y, bounds=(0.05, 20.0)):
    logits, y = np.asarray(logits, float), np.asarray(y).astype(int)
    nll = lambda t: -log_softmax(logits / t, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=bounds, method="bounded").x)


def apply_temperature(logits, temperature):
    return softmax(np.asarray(logits, float) / temperature, axis=-1)


def _entropy(p, axis=-1):
    return -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis)


def mc_summary(prob_samples):
    ps = np.asarray(prob_samples, float)
    mean = ps.mean(0)
    total = _entropy(mean)
    mi = np.clip(total - _entropy(ps).mean(0), 0, None)
    top = np.sort(mean, axis=-1)
    return mean, total, mi, top[..., -1] - top[..., -2]
