"""This python file turns each window into a few numbers (features) that a classifier can use."""

import numpy as np
from scipy.signal import butter, sosfilt

from graspdecode.windows import cut_all_windows

EEG_RATE = 500    # samples per second
EMG_RATE = 4000
EMG_SHORT_NAMES = [
                    "deltoid",
                    "brachioradialis",
                    "flexor",
                    "extensor",
                    "fdi"
                    ]


def bandpass(signal, low, high, rate):
    """Keep only frequencies between low and high (Hz). Forward only, so it never uses future samples."""
    sos = butter(4, [low, high], btype="bandpass", fs=rate, output="sos")
    return sosfilt(sos, signal, axis=0)


def emg_features(windows):
    """(windows, samples, 5 muscles) -> (windows, 20): RMS, MAV, zero crossings, waveform length."""
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    mav = np.mean(np.abs(windows), axis=1)
    zc = np.sum(np.diff(np.sign(windows), axis=1) != 0, axis=1)
    wl = np.sum(np.abs(np.diff(windows, axis=1)), axis=1)
    return np.hstack([rms, mav, zc, wl])


def eeg_features(windows):
    """(windows, samples, 32 sensors) of filtered EEG -> (windows, 32): log power per sensor."""
    power = np.mean(windows ** 2, axis=1)
    return np.log(power + 1e-12)


def lift_features(lift, end_times):
    """Filter one whole lift, cut it into windows, and return (windows, 52) features."""
    eeg = bandpass(lift["eeg"], 8, 30, EEG_RATE)
    emg = bandpass(lift["emg"], 20, 450, EMG_RATE)
    eeg_windows = cut_all_windows(eeg, lift["eeg_t"], end_times)
    emg_windows = cut_all_windows(emg, lift["emg_t"], end_times)
    return np.hstack([emg_features(emg_windows), eeg_features(eeg_windows)])


def feature_names(eeg_names):
    """Column names in the same order as lift_features: 20 EMG, then 32 EEG."""
    names = []
    for kind in ["rms", "mav", "zc", "wl"]:
        for muscle in EMG_SHORT_NAMES:
            names.append(f"emg_{kind}_{muscle}")
    for sensor in eeg_names:
        names.append(f"eeg_{sensor}")
    return names