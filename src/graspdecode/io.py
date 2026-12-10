"""the python file reads the WAY-EEG-GAL files straight out of the zip file"""

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io



def load_mat_file_from_zip(zip_path, file_name):
    """opens one .mat file without unzipping"""
    
    with zipfile.ZipFile(zip_path) as z:
        file_bytes = z.read(file_name)
    
    return scipy.io.loadmat(io.BytesIO(file_bytes), squeeze_me = True, struct_as_record=False)

def load_lift_table(raw_dir, participant):
    """Event table for one person: one row per lift, all 9 series"""
    zip_path = Path(raw_dir) / f"P{participant}.zip"
    mat = load_mat_file_from_zip(zip_path, f"P{participant}_AllLifts.mat")
    P = mat["P"]
    df = pd.DataFrame(P.AllLifts, columns=list(P.ColNames))
    df = df.rename(columns={"Part": "participant", "Run":"series", "Lift":"lift"})
    df[["participant","series","lift"]] = df[["participant","series","lift"]].astype(int)
    return df

def load_series(raw_dir, participant, series):
    """All lifts of one series. Each lift is a dict with the signals and their time stamps."""

    zip_path = Path(raw_dir) / f"P{participant}.zip"
    mat = load_mat_file_from_zip(zip_path, f"WS_P{participant}_S{series}.mat")
    ws = mat["ws"]
    lifts = []
    for lift_number, win in enumerate(np.atleast_1d(ws.win), start=1):
        lifts.append({
            "lift": lift_number,
            "eeg": win.eeg.astype(np.float32),   # (samples, 32), 500 per second
            "eeg_t": win.eeg_t,
            "emg": win.emg.astype(np.float32),   # (samples, 5), 4000 per second
            "emg_t": win.emg_t,
        })
    return lifts


def load_channel_names(raw_dir):
    """Names of the 32 EEG and 5 EMG sensors (the same for every person)."""
    mat = load_mat_file_from_zip(Path(raw_dir) / "P1.zip", "WS_P1_S1.mat")
    names = mat["ws"].names
    return list(names.eeg), list(names.emg)