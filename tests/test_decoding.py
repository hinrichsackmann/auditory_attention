import numpy as np
from scipy.signal import butter, sosfiltfilt

from decoding import (choose_alpha, fit_backward, lag_matrix, loto_folds, permutation_chance,
                      prepare_trials, reconstruct, run_subject_baseline, window_accuracy)

FS = 64.0
N_LAGS = 5


def _smooth_noise(rng, n):
    sos = butter(4, (1, 8), btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, rng.standard_normal(n))


def _synthetic_trials(n_trials=6, n_samples=64 * 60, n_channels=8, noise=1.0,
                      informative=True, seed=0):
    """Trials whose EEG is the attended envelope passed through a fixed
    spatio-temporal response (EEG lags the envelope by 0..N_LAGS-1 samples) plus noise."""
    rng = np.random.default_rng(seed)
    response = rng.standard_normal((n_channels, N_LAGS))
    trials = []
    for i in range(n_trials):
        env_att = _smooth_noise(rng, n_samples)
        env_unatt = _smooth_noise(rng, n_samples)
        eeg = noise * rng.standard_normal((n_channels, n_samples))
        if informative:
            for c in range(n_channels):
                eeg[c] += np.convolve(env_att, response[c])[:n_samples]
        trials.append({"trial_id": i + 1, "part": i % 3 + 1, "eeg": eeg,
                       "env_att": env_att, "env_unatt": env_unatt, "fs": FS})
    return trials


def test_lag_matrix_shape_and_future_shift():
    eeg = np.arange(2 * 10, dtype=float).reshape(2, 10)

    X = lag_matrix(eeg, n_lags=3)

    assert X.shape == (10, 6)
    # channel 1, lag 2 -> column 1*3 + 2, equals eeg[1, t+2], zero past the end
    assert np.array_equal(X[:8, 5], eeg[1, 2:])
    assert np.all(X[8:, 5] == 0)
    assert np.array_equal(X[:, 0], eeg[0])


def test_reconstruct_matches_lag_matrix_product():
    rng = np.random.default_rng(1)
    eeg = rng.standard_normal((4, 50))
    w = rng.standard_normal(4 * N_LAGS)

    assert np.allclose(reconstruct(eeg, w, N_LAGS), lag_matrix(eeg, N_LAGS) @ w)


def test_loto_folds_never_train_on_test_trial():
    trials = _synthetic_trials(n_trials=6, n_samples=64)

    for test, train in loto_folds(trials):
        assert test["trial_id"] not in [tr["trial_id"] for tr in train]
        assert len(train) == 5


def test_loto_folds_strict_excludes_same_part():
    trials = _synthetic_trials(n_trials=6, n_samples=64)  # parts 1,2,3,1,2,3

    for test, train in loto_folds(trials, strict=True):
        assert all(tr["part"] != test["part"] for tr in train)
        assert len(train) == 4


def test_window_accuracy_window_count():
    recon = np.random.default_rng(0).standard_normal(1000)

    out = window_accuracy(recon, recon, -recon, win_s=2, fs=FS)

    assert out.shape == (1000 // 128,)
    assert out.all()


def test_permutation_chance_is_near_half():
    null, chance95 = permutation_chance(np.ones(400, dtype=bool), n_perm=2000, seed=0)

    assert abs(null.mean() - 0.5) < 0.01
    # Binomial(400, 0.5) / 400: 95th percentile ~ 0.5 + 1.645 * 0.025
    assert 0.53 < chance95 < 0.55


def test_decoder_recovers_attended_envelope():
    trials = prepare_trials(_synthetic_trials(), n_lags=N_LAGS)
    test, train = next(loto_folds(trials))

    alpha = choose_alpha(train, n_lags=N_LAGS)
    recon = reconstruct(test["eeg"], fit_backward(train, alpha), N_LAGS)

    assert np.corrcoef(recon, test["env_att"])[0, 1] > 0.8
    assert abs(np.corrcoef(recon, test["env_unatt"])[0, 1]) < 0.2


def test_baseline_accuracy_high_for_signal_and_chance_for_noise():
    signal = prepare_trials(_synthetic_trials(), n_lags=N_LAGS)
    noise = prepare_trials(_synthetic_trials(informative=False, n_trials=10), n_lags=N_LAGS)

    rows_signal = run_subject_baseline(signal, subject=0, window_lengths=(10,), n_lags=N_LAGS)
    rows_noise = run_subject_baseline(noise, subject=0, window_lengths=(1,), n_lags=N_LAGS)

    assert rows_signal[0]["accuracy"] > 0.95
    assert abs(rows_noise[0]["accuracy"] - 0.5) < 0.1
