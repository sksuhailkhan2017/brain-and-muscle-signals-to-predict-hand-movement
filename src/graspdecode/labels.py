"""Give every moment of a lift its stage (0-5), using the event times from the table."""
import numpy as np

STAGE_NAMES = ["rest", "reach", "grasp", "lift_hold", "put_down", "release"]


def stage_at(times, lift_row):
    """Stage code for each time in `times`.

    times: seconds, on the same clock as the lift's signals
    lift_row: one row of the event table (from load_lift_table)
    """
    times = np.asarray(times)
    labels = np.zeros(len(times), dtype=int)            # 0 = rest everywhere to start
    labels[times >= lift_row["tHandStart"]] = 1         # reach
    labels[times >= lift_row["tFirstDigitTouch"]] = 2   # grasp
    labels[times >= lift_row["tLiftOff"]] = 3           # lift and hold
    labels[times >= lift_row["tReplace"]] = 4           # put down
    labels[times >= lift_row["tBothReleased"]] = 5      # release
    labels[times >= lift_row["tHandStop"]] = 0          # back to rest
    return labels


def crop_limits(lift_row, last_time):
    """The part of the lift window we keep: 0.5 s before the light until 0.3 s after the hand stops."""
    start = float(lift_row["LEDOn"] - 0.5)
    end = float(min(lift_row["tHandStop"] + 0.3, last_time))
    return round(start, 3), round(end, 3)