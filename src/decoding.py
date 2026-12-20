"""Linear backward model for auditory attention decoding, with leave-one-trial-out CV."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Sequence, Union

import h5py
import numpy as np

from loading import load_trial
from preprocessing import align_trial_lengths, get_trial_segments, load_cleaned_raw

# EEG follows the stimulus, so the envelope at time t is reconstructed from
# EEG at t ... t + 250 ms (0-16 samples at 64 Hz).
N_LAGS = 17
WINDOW_LENGTHS_S = (1, 2, 5, 10, 20, 30, 60)
ALPHA_GRID = tuple(10.0 ** np.arange(-4, 3))


def load_decoding_trials(subject_id: Union[int, str], processed_dir: Union[str, Path],
                         mat_path: Union[str, Path], stimuli_dir: Union[str, Path]) -> list:
    """
    Pair each trial's cleaned 64 Hz EEG (from the Phase 1 checkpoint) with its
    attended/unattended envelopes (from `load_trial`), trimmed to equal length.

    Returns
    -------
    list of dicts with ``trial_id``, ``part``, ``eeg`` (n_channels, n_samples),
    ``env_att``, ``env_unatt`` (n_samples,) and ``fs``, ordered by trial_id.
    """
    raw = load_cleaned_raw(subject_id, processed_dir)
    fs = raw.info["sfreq"]
    labels = [d for d in raw.annotations.description if d.startswith("trial_")]
    segments = get_trial_segments(raw, raw.annotations)
    eeg_by_id = {int(label.split("_")[1]): seg.get_data() for label, seg in zip(labels, segments)}
    del raw, segments

    with h5py.File(mat_path, "r") as f:
        n_trials = f["trials"].shape[0]

    trials = []
    for i in range(n_trials):
        t = load_trial(mat_path, i, stimuli_dir, target_fs=fs)
        eeg, env_att, env_unatt = align_trial_lengths(
            eeg_by_id[t["trial_id"]], t["envelope_attended"], t["envelope_unattended"])
        trials.append({"trial_id": t["trial_id"], "part": t["part"], "eeg": eeg,
                       "env_att": env_att, "env_unatt": env_unatt, "fs": fs})
    return sorted(trials, key=lambda tr: tr["trial_id"])


def zscore(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Standardise along `axis` (per channel for EEG, per trial for envelopes)."""
    return (x - x.mean(axis=axis, keepdims=True)) / x.std(axis=axis, keepdims=True)


def lag_matrix(eeg: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """
    Design matrix of one trial: column ``c * n_lags + k`` holds channel c
    shifted k samples into the future, i.e. ``X[t, c*n_lags + k] = eeg[c, t+k]``.
    Samples past the trial end are zero, so no lag reaches into another trial.

    eeg : (n_channels, n_samples) -> returns (n_samples, n_channels * n_lags)
    """
    n_channels, n_samples = eeg.shape
    X = np.zeros((n_samples, n_channels, n_lags))
    for k in range(n_lags):
        X[:n_samples - k, :, k] = eeg[:, k:].T
    return X.reshape(n_samples, n_channels * n_lags)


def prepare_trials(trials: Sequence[dict], n_lags: int = N_LAGS) -> list:
    """
    Z-score each trial's EEG (per channel) and envelopes, and compute its
    covariance terms Rxx = XᵀX and rxy = Xᵀ env_att once, so CV folds only sum
    them. Returns new dicts; the lag matrix itself is not kept (it is large).
    """
    prepared = []
    for tr in trials:
        eeg = zscore(tr["eeg"], axis=1)
        env_att = zscore(tr["env_att"])
        X = lag_matrix(eeg, n_lags)
        prepared.append({**tr, "eeg": eeg, "env_att": env_att,
                         "env_unatt": zscore(tr["env_unatt"]),
                         "Rxx": X.T @ X, "rxy": X.T @ env_att})
    return prepared


def fit_backward(train_trials: Sequence[dict], alpha: float) -> np.ndarray:
    """
    Ridge solution of the backward model on the summed per-trial covariances,
    with λ = alpha * trace(Rxx) / D so alpha is independent of data scale.
    Trials need ``Rxx``/``rxy`` from `prepare_trials`. Returns weights (D,).
    """
    Rxx = sum(tr["Rxx"] for tr in train_trials)
    rxy = sum(tr["rxy"] for tr in train_trials)
    D = Rxx.shape[0]
    lam = alpha * np.trace(Rxx) / D
    return np.linalg.solve(Rxx + lam * np.eye(D), rxy)


def reconstruct(eeg: np.ndarray, weights: np.ndarray, n_lags: int = N_LAGS) -> np.ndarray:
    """Envelope reconstruction ``lag_matrix(eeg) @ weights``, without building the matrix."""
    W = weights.reshape(eeg.shape[0], n_lags)
    recon = np.zeros(eeg.shape[1])
    for k in range(n_lags):
        recon[:eeg.shape[1] - k] += W[:, k] @ eeg[:, k:]
    return recon


def loto_folds(trials: Sequence[dict], strict: bool = False) -> Iterator[tuple]:
    """
    Leave-one-trial-out folds, yielding (test_trial, train_trials). With
    `strict`, training also excludes every trial from the test trial's story
    part, so the test audio (or a repetition of it) is never seen in training.
    """
    for i, test in enumerate(trials):
        train = [tr for j, tr in enumerate(trials)
                 if j != i and not (strict and tr["part"] == test["part"])]
        yield test, train


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(a, b)[0, 1])


def choose_alpha(train_trials: Sequence[dict], alphas: Sequence[float] = ALPHA_GRID,
                 strict: bool = False, n_lags: int = N_LAGS) -> float:
    """
    Pick the ridge alpha by an inner LOTO over the training trials only,
    maximising the mean correlation of the reconstruction with the attended
    envelope on the inner held-out trial.
    """
    scores = np.zeros(len(alphas))
    n_folds = 0
    for inner_test, inner_train in loto_folds(train_trials, strict=strict):
        if not inner_train:
            continue
        n_folds += 1
        for a, alpha in enumerate(alphas):
            w = fit_backward(inner_train, alpha)
            scores[a] += _corr(reconstruct(inner_test["eeg"], w, n_lags), inner_test["env_att"])
    if n_folds == 0:
        raise ValueError("no inner folds: need at least two usable training trials")
    return float(alphas[int(np.argmax(scores))])


def window_accuracy(recon: np.ndarray, env_att: np.ndarray, env_unatt: np.ndarray,
                    win_s: float, fs: float) -> np.ndarray:
    """
    Split one test trial into non-overlapping windows of `win_s` seconds (the
    remainder is dropped) and return a boolean per window: True when the
    reconstruction correlates more with the attended than the unattended envelope.
    """
    n = int(round(win_s * fs))
    n_windows = len(recon) // n
    return np.array([
        _corr(recon[w * n:(w + 1) * n], env_att[w * n:(w + 1) * n])
        > _corr(recon[w * n:(w + 1) * n], env_unatt[w * n:(w + 1) * n])
        for w in range(n_windows)
    ], dtype=bool)


def permutation_chance(outcomes: np.ndarray, n_perm: int = 1000, seed: int = 0) -> tuple:
    """
    Null distribution of accuracy from randomly swapping the attended and
    unattended labels per window (a swap flips that window's outcome).
    Equivalent to Binomial(n_windows, 0.5) / n_windows.

    Returns (null_accuracies (n_perm,), 95th percentile).
    """
    rng = np.random.default_rng(seed)
    swaps = rng.random((n_perm, len(outcomes))) < 0.5
    null = (outcomes[None, :] ^ swaps).mean(axis=1)
    return null, float(np.percentile(null, 95))


def run_subject_baseline(trials: Sequence[dict], subject: int, strict: bool = False,
                         window_lengths: Sequence[float] = WINDOW_LENGTHS_S,
                         alphas: Sequence[float] = ALPHA_GRID, n_lags: int = N_LAGS,
                         n_perm: int = 1000, seed: int = 0) -> list:
    """
    Outer LOTO: choose alpha on the training trials, fit, reconstruct the test
    trial, score it per decision window. `trials` must come from `prepare_trials`.

    Returns one dict per window length: subject, cv, window_s, accuracy,
    n_windows, chance95, plus the per-fold alphas under ``alphas``.
    """
    cv = "strict" if strict else "loto"
    outcomes = {win: [] for win in window_lengths}
    fold_alphas = []
    for test, train in loto_folds(trials, strict=strict):
        alpha = choose_alpha(train, alphas, strict=strict, n_lags=n_lags)
        fold_alphas.append(alpha)
        recon = reconstruct(test["eeg"], fit_backward(train, alpha), n_lags)
        for win in window_lengths:
            outcomes[win].append(window_accuracy(recon, test["env_att"], test["env_unatt"],
                                                 win, test["fs"]))
        print(f"  [{cv}] test trial {test['trial_id']:2d}: alpha={alpha:g}, "
              f"r_att={_corr(recon, test['env_att']):.3f}, "
              f"r_unatt={_corr(recon, test['env_unatt']):.3f}")

    rows = []
    for win in window_lengths:
        o = np.concatenate(outcomes[win])
        _, chance95 = permutation_chance(o, n_perm=n_perm, seed=seed)
        rows.append({"subject": subject, "cv": cv, "window_s": win, "accuracy": float(o.mean()),
                     "n_windows": int(o.size), "chance95": chance95,
                     "alphas": " ".join(f"{a:g}" for a in fold_alphas)})
    return rows
