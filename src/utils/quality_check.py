"""
This module implements data quality control routines for IMU acquisitions.

Its goal is to identify potential issues in the raw or preprocessed data
before applying the gait analysis methods.

Typical checks include:
- missing or invalid samples
- signal discontinuities
- abnormal values or saturation
- inconsistent sampling information
- incomplete task or sensor recordings

These checks help ensure that only reliable data are used in the pipeline.
"""

import numpy as np


def _check_required_fields(trial_data):
    """
    Check whether all required fields are present in the trial dictionary.

    Input:
    - trial_data: MATLAB struct that contains, for each subject,
      every performed task and trial.

    Output:
    - missing_fields: list of missing fields present in the trial dictionary
    - has_required_fields: flag set to True if missing fields has zero-length.

    """
    required_fields = ["Acc", "Gyr", "Mag", "Time", "Fs"]

    missing_fields = [field for field in required_fields if field not in trial_data]

    return {
        "missing_fields": missing_fields,
        "has_required_fields": len(missing_fields) == 0 # Logical flag
    }


def _check_signal_shapes(trial_data):
    """
    Check whether inertial signals have the expected shape (N, 3)
    and whether time has shape (N,) or can be squeezed to that form.
    """
    acc = np.asarray(trial_data["Acc"])
    gyr = np.asarray(trial_data["Gyr"])
    mag = np.asarray(trial_data["Mag"])
    time = np.asarray(trial_data["Time"]).squeeze()

    # Evaluate whether every IMU signal has the expected shape in
    # two dimensions, with the second one (Python starts counting from 0)
    # is 3-dimensional, since it is tri-axial. Evaluation result is provided
    # using flag (IMU)_valid that is set to True if IMU signal shows the
    # expected characteristics.
    acc_valid = (acc.ndim == 2 and acc.shape[1] == 3)
    gyr_valid = (gyr.ndim == 2 and gyr.shape[1] == 3)
    mag_valid = (mag.ndim == 2 and mag.shape[1] == 3)
    # Time flag that is set to True if time is provided in uni-dimensional format.
    time_valid = (time.ndim == 1)

    return {
        "acc_shape": acc.shape,
        "gyr_shape": gyr.shape,
        "mag_shape": mag.shape,
        "time_shape": time.shape,
        "acc_valid_shape": acc_valid,
        "gyr_valid_shape": gyr_valid,
        "mag_valid_shape": mag_valid,
        "time_valid_shape": time_valid,
        # Overall flag set to True if all the quality checks in the function
        # provided positive results.
        "valid_shapes": acc_valid and gyr_valid and mag_valid and time_valid
    }


def _check_signal_lengths(trial_data):
    """
    Check whether all signals have the same number of samples.
    """
    acc = np.asarray(trial_data["Acc"])
    gyr = np.asarray(trial_data["Gyr"])
    mag = np.asarray(trial_data["Mag"])
    time = np.asarray(trial_data["Time"]).squeeze()

    n_acc = acc.shape[0]
    n_gyr = gyr.shape[0]
    n_mag = mag.shape[0]
    n_time = time.shape[0]

    # Flag set to True if all the signals showed the same length.
    same_length = (n_acc == n_gyr == n_mag == n_time)

    return {
        "n_acc": n_acc,
        "n_gyr": n_gyr,
        "n_mag": n_mag,
        "n_time": n_time,
        "same_length": same_length
    }


def _check_nan_inf(trial_data):
    """
    Check whether the signals or time vector contain NaN or Inf values.
    """
    acc = np.asarray(trial_data["Acc"])
    gyr = np.asarray(trial_data["Gyr"])
    mag = np.asarray(trial_data["Mag"])
    time = np.asarray(trial_data["Time"]).squeeze()

    acc_has_nan = np.isnan(acc).any()
    gyr_has_nan = np.isnan(gyr).any()
    mag_has_nan = np.isnan(mag).any()
    time_has_nan = np.isnan(time).any()

    acc_has_inf = np.isinf(acc).any()
    gyr_has_inf = np.isinf(gyr).any()
    mag_has_inf = np.isinf(mag).any()
    time_has_inf = np.isinf(time).any()

    # any([...]) returns True if at least one input is True.
    has_invalid_values = any([
        acc_has_nan, gyr_has_nan, mag_has_nan, time_has_nan,
        acc_has_inf, gyr_has_inf, mag_has_inf, time_has_inf
    ])

    return {
        "acc_has_nan": acc_has_nan,
        "gyr_has_nan": gyr_has_nan,
        "mag_has_nan": mag_has_nan,
        "time_has_nan": time_has_nan,
        "acc_has_inf": acc_has_inf,
        "gyr_has_inf": gyr_has_inf,
        "mag_has_inf": mag_has_inf,
        "time_has_inf": time_has_inf,
        "has_invalid_values": has_invalid_values
    }


def _check_time_vector(trial_data):
    """
    Check whether time is strictly increasing and estimate dt statistics.
    """
    time = np.asarray(trial_data["Time"]).squeeze()

    if time.shape[0] < 2:
        return {
            "monotonic_time": False,
            "time_too_short": True,
            "dt_mean": None,
            "dt_std": None
        }

    # dt is no.diff() output, so it computes the difference between
    # consecutive instants in order to evaluate whether the time is
    # monotonic increasing or decreasing.
    dt = np.diff(time)
    # np.all(dt>0) returns a flag that is True whether time is strictly
    # increasing and False if at least there is a sample lower than the following one.
    monotonic_time = np.all(dt > 0)

    return {
        "monotonic_time": monotonic_time,
        "time_too_short": False,
        "dt_mean": float(np.mean(dt)),
        "dt_std": float(np.std(dt))
    }


def _check_sampling_frequency(trial_data, expected_fs=100):
    """
    Check whether the sampling frequencies stored in the trial are coherent.
    """
    fs = trial_data["Fs"]

    fs_acc = fs.get("Acc", None)
    fs_gyr = fs.get("Gyr", None)
    fs_mag = fs.get("Mag", None)

    # same_fs is a flag set to True if the sampling frequency
    # defined equally for all the signals.
    same_fs = (fs_acc == fs_gyr == fs_mag)
    # expected_fs_ok returns True if all the three f_samp for
    # the three sensors are equal to 100.
    expected_fs_ok = (fs_acc == expected_fs and fs_gyr == expected_fs and fs_mag == expected_fs)

    return {
        "fs_acc": fs_acc,
        "fs_gyr": fs_gyr,
        "fs_mag": fs_mag,
        "same_fs": same_fs,
        "expected_fs_ok": expected_fs_ok
    }


def _check_minimum_duration(trial_data, min_duration_sec=3.0):
    """
    Check whether the trial duration is above a minimum threshold.
    """
    time = np.asarray(trial_data["Time"]).squeeze()

    if time.shape[0] < 2:
        duration = 0.0
    else:
        # If there are at least three samples, duration is approximated
        # to the floating difference between the last and the first timestamp.
        duration = float(time[-1] - time[0])

    # flag that is set to True if duration is longer than threshold.
    long_enough = duration >= min_duration_sec

    return {
        "duration_sec": duration,
        "long_enough": long_enough
    }


def check_trial_quality(trial_data, expected_fs=100, min_duration_sec=3.0):
    """
    Perform a complete quality check on a single trial dictionary.

    Returns a dictionary containing all sub-checks and a final validity flag.
    """
    required = _check_required_fields(trial_data)

    if not required["has_required_fields"]:
        return {
            "required_fields": required,
            "is_valid": False
        }

    shapes = _check_signal_shapes(trial_data)
    lengths = _check_signal_lengths(trial_data)
    nan_inf = _check_nan_inf(trial_data)
    time_check = _check_time_vector(trial_data)
    fs_check = _check_sampling_frequency(trial_data, expected_fs=expected_fs)
    duration_check = _check_minimum_duration(trial_data, min_duration_sec=min_duration_sec)

    is_valid = all([
        shapes["valid_shapes"],
        lengths["same_length"],
        not nan_inf["has_invalid_values"],
        time_check["monotonic_time"],
        fs_check["same_fs"],
        duration_check["long_enough"]
    ])

    return {
        "required_fields": required,
        "shapes": shapes,
        "lengths": lengths,
        "nan_inf": nan_inf,
        "time_check": time_check,
        "fs_check": fs_check,
        "duration_check": duration_check,
        "is_valid": is_valid
    }


def summarize_quality_report(qc_report):
    """
    Build a short human-readable summary string from a quality report.
    """
    if qc_report["is_valid"]:
        return "VALID trial"

    reasons = []

    if "required_fields" in qc_report and not qc_report["required_fields"]["has_required_fields"]:
        reasons.append(f"missing fields: {qc_report['required_fields']['missing_fields']}")

    if "shapes" in qc_report and not qc_report["shapes"]["valid_shapes"]:
        reasons.append("invalid signal shapes")

    if "lengths" in qc_report and not qc_report["lengths"]["same_length"]:
        reasons.append("inconsistent signal lengths")

    if "nan_inf" in qc_report and qc_report["nan_inf"]["has_invalid_values"]:
        reasons.append("NaN/Inf values detected")

    if "time_check" in qc_report and not qc_report["time_check"]["monotonic_time"]:
        reasons.append("non-monotonic time vector")

    if "fs_check" in qc_report and not qc_report["fs_check"]["same_fs"]:
        reasons.append("inconsistent sampling frequencies")

    if "duration_check" in qc_report and not qc_report["duration_check"]["long_enough"]:
        reasons.append("trial too short")

    return "INVALID trial: " + "; ".join(reasons)