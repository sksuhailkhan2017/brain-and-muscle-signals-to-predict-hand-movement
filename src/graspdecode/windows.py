"""Cut a lift into short overlapping windows."""

import numpy as np

WINDOW = 0.25   # length of one window in seconds
STEP = 0.05     # how far the next window moves forward


def window_end_times(start, end):
    """End time of every window that fits completely inside [start, end]."""
    n = int((end - start - WINDOW) / STEP + 1e-6) + 1
    if n <= 0:
        return np.array([])
    return np.round(start + WINDOW + STEP * np.arange(n), 3)


def cut_window(signal, signal_t, t_end):
    """Rows of the signal whose time is in (t_end - WINDOW, t_end]."""
    first = np.searchsorted(signal_t, t_end - WINDOW + 1e-6)
    last = np.searchsorted(signal_t, t_end + 1e-6)
    return signal[first:last]


def cut_all_windows(signal, signal_t, end_times):
    """All windows of one lift stacked together: shape (windows, samples, channels)."""
    return np.stack([cut_window(signal, signal_t, t) for t in end_times])