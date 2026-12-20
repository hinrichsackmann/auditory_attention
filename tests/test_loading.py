import librosa
import numpy as np
import pytest
from scipy.signal import welch

from loading import _dry_name, _extract_envelope, _story_part, load_trial


def test_load_trial_envelope_defaults_to_64hz(synthetic_mat_file):
    mat_path, stimuli_dir, params = synthetic_mat_file

    trial = load_trial(mat_path, 0, stimuli_dir)

    expected_len = round(params["n_eeg_samples"] * 64.0 / params["fs"])
    assert trial["envelope_fs"] == 64.0
    assert trial["envelope_attended"].shape[0] == expected_len
    assert trial["envelope_unattended"].shape[0] == expected_len


def test_load_trial_custom_target_fs(synthetic_mat_file):
    mat_path, stimuli_dir, params = synthetic_mat_file

    trial = load_trial(mat_path, 0, stimuli_dir, target_fs=128.0)

    assert trial["envelope_fs"] == 128.0
    assert trial["envelope_attended"].shape[0] == params["n_eeg_samples"]


def test_load_trial_no_shift_by_default(synthetic_mat_file):
    mat_path, stimuli_dir, params = synthetic_mat_file

    trial = load_trial(mat_path, 0, stimuli_dir)

    # Regression test: load_trial must not silently trim eeg by default.
    assert trial["eeg"].shape[1] == params["n_eeg_samples"]


def test_load_trial_apply_trigger_shift_scales_correctly(synthetic_mat_file):
    mat_path, stimuli_dir, params = synthetic_mat_file
    target_fs = 64.0

    without_shift = load_trial(mat_path, 0, stimuli_dir, target_fs=target_fs,
                                apply_trigger_shift=False)
    with_shift = load_trial(mat_path, 0, stimuli_dir, target_fs=target_fs,
                             apply_trigger_shift=True)

    assert with_shift["eeg"].shape[1] == without_shift["eeg"].shape[1] - params["trigger_shift"]

    expected_env_shift = round(params["trigger_shift"] * target_fs / params["fs"])
    assert (with_shift["envelope_attended"].shape[0]
            == without_shift["envelope_attended"].shape[0] - expected_env_shift)


def test_load_trial_attended_resolved_by_ear(synthetic_mat_file):
    mat_path, stimuli_dir, _ = synthetic_mat_file

    trial0 = load_trial(mat_path, 0, stimuli_dir)  # attended_ear="R", attended_track=1
    trial1 = load_trial(mat_path, 1, stimuli_dir)  # attended_ear="L", attended_track=2

    assert trial0["attended_ear"] == "R"
    assert trial0["audio_attended_file"] == "part1_track2_hrtf.wav"  # stimuli[1] = right ear
    assert trial1["attended_ear"] == "L"
    assert trial1["audio_attended_file"] == "part1_track1_hrtf.wav"  # stimuli[0] = left ear


def test_load_trial_extract_envelope_false(synthetic_mat_file):
    mat_path, stimuli_dir, params = synthetic_mat_file

    trial = load_trial(mat_path, 0, stimuli_dir, extract_envelope=False)

    assert "envelope_attended" not in trial
    assert trial["audio_fs"] == params["audio_fs"]
    assert trial["eeg"].shape[1] == params["n_eeg_samples"]


def test_dry_name_maps_hrtf_to_dry():
    assert _dry_name("part2_track1_hrtf.wav") == "part2_track1_dry.wav"
    assert _dry_name("rep_part3_track2_dry.wav") == "rep_part3_track2_dry.wav"


def test_story_part_parses_original_and_repetition_names():
    assert _story_part("part4_track2_hrtf.wav") == 4
    assert _story_part("rep_part1_track1_dry.wav") == 1
    with pytest.raises(ValueError):
        _story_part("stim_a.wav")


def test_load_trial_uses_dry_audio(synthetic_mat_file):
    mat_path, stimuli_dir, _ = synthetic_mat_file

    trial = load_trial(mat_path, 0, stimuli_dir, extract_envelope=False)

    dry, _ = librosa.load(stimuli_dir / "part1_track2_dry.wav", sr=None)
    hrtf, _ = librosa.load(stimuli_dir / "part1_track2_hrtf.wav", sr=None)
    assert np.array_equal(trial["audio_attended"], dry)
    assert not np.array_equal(trial["audio_attended"], hrtf)
    assert trial["part"] == 1
    assert trial["repetition"] is False


def test_extract_envelope_is_band_limited_to_1_8_hz():
    audio_fs, target_fs = 8000, 64.0
    rng = np.random.default_rng(0)
    # 60 s of noise amplitude-modulated at 3 Hz (in band) and 20 Hz (out of band).
    t = np.arange(60 * audio_fs) / audio_fs
    audio = rng.standard_normal(t.size) * (2 + np.sin(2 * np.pi * 3 * t) + np.sin(2 * np.pi * 20 * t))

    env = _extract_envelope(audio, audio_fs, target_fs)

    assert env.size == round(t.size * target_fs / audio_fs)
    freqs, psd = welch(env, fs=target_fs, nperseg=512)
    in_band = psd[np.argmin(np.abs(freqs - 3))]
    above = psd[np.argmin(np.abs(freqs - 20))]
    below = psd[np.argmin(np.abs(freqs - 0.25))]
    assert above < in_band / 100
    assert below < in_band / 10
