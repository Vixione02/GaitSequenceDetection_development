"""
This module handles dataset construction starting from the raw MATLAB files.

Its goal is to load the original subject-level acquisitions, extract the
relevant signals and metadata, and organize them into a consistent Python
representation ready for the following pipeline blocks.

Typical operations include:
- loading raw .mat files
- selecting the relevant sensor and task
- extracting inertial signals and timestamps
- converting timestamps into relative time
- organizing data into structured arrays or dictionaries

This module defines the input data representation used by the rest of the project.
"""
import os
import scipy.io
import numpy as np
import pickle
from utils.quality_check import check_trial_quality, summarize_quality_report

def get_subject_list(root_path):
    """
    Return the sorted list of valid subject folders.
    A valid subject folder is assumed to have a 3-digit numeric name.
    """
    # Extract subject list contained at root_path given as input to the function.
    # Consider valid only subject ID containing 3-digit numeric name.
    subjects = [
        d for d in os.listdir(root_path)
        if os.path.isdir(os.path.join(root_path, d)) and d.isdigit() and len(d) == 3
    ]
    return sorted(subjects) # Sorted subject list is returned by the function.


def load_subject_mat(root_path, subject):
    """
    Load the data.mat file for one subject and return the top-level 'data' struct.
    """
    file_path = os.path.join(root_path, subject, "Standardized", "data.mat")
    # Load .mat file contained at file_path with optional conditions:
    # squeeze_me = True allows to extract data without maintaining potential useless dimensions.
    # struct_as_record = False converts data into a Python-readable format.
    mat = scipy.io.loadmat(file_path, squeeze_me=True, struct_as_record=False)
    return mat["data"]


def matlab_datenum_to_seconds(timestamp):
    """
    Convert MATLAB datenum timestamps into relative time in seconds.
    Time starts from zero at the first sample.
    """
    # Up to now, timestamp is given as datenum: it means that it is
    # referred to the seconds passed from January 0th, 0.
    # It needs to be converted into relative seconds.
    timestamp = np.asarray(timestamp).squeeze()
    return (timestamp - timestamp[0]) * 24 * 3600


def extract_left_ear_trial(trial_struct, subject, task_name, trial_name):
    # Data structure:
    # data
    # └── TimeMeasure1
    #     └── TUG
    #         └── Trial1 (trial_struct)
    #             └── SU_INDIP
    #                 └── LeftEar
    #                     ├── Acc
    #                     ├── Gyr
    #                     ├── Mag
    #                     ├── Timestamp
    #                     └── Fs
    #         └── Trial2
    #             ├── StartDateTime
    #             ├── ...
    #     └── ...
    """
    Extract LeftEar IMU signals and metadata from one trial.

    Returns a dictionary with:
    - Subject
    - Task
    - Trial
    - Acc
    - Gyr
    - Mag
    - Timestamp
    - Time
    - Fs
    """
    imu = trial_struct.SU_INDIP.LeftEar

    acc = np.asarray(imu.Acc)
    gyr = np.asarray(imu.Gyr)
    mag = np.asarray(imu.Mag)
    timestamp = np.asarray(imu.Timestamp).squeeze()
    time = matlab_datenum_to_seconds(timestamp)

    # Each type of signal is sampled at 100 Hz.
    fs = {
        "Acc": imu.Fs.Acc,
        "Gyr": imu.Fs.Gyr,
        "Mag": imu.Fs.Mag,
    }

    # Returned output dictionary including both metadata and numerical data.
    return {
        "Subject": subject,
        "Task": task_name,
        "Trial": trial_name,
        "Acc": acc,
        "Gyr": gyr,
        "Mag": mag,
        "Timestamp": timestamp,
        "Time": time,
        "Fs": fs,
    }


def build_subject_dataset(data_struct, subject, selected_tasks=None):
    """
    Build a structured dataset for one subject, given as input to the function.

    Parameters
    ----------
    data_struct : mat_struct
        Top-level MATLAB 'data' structure for one subject.
    subject : subject ID (3-numeric digits)
    selected_tasks : list or None
        If provided, only these tasks are processed.

    Returns
    -------
    subject_dataset : dict
        Nested dictionary organized as:
        subject_dataset[task_name][trial_name] = extracted trial data
    """
    subject_dataset = {}

    # data_struct is a MATLAB structure, then the access to its fields is
    # possible using (data_struct.field).
    # Extract time_measure (contained in TimeMeasure1 field) in datenum format, yet.
    time_measure = data_struct.TimeMeasure1
    # Extract available_tasks using ._fieldnames (built-in function in Python
    # that allows access to the fields contained in a structure).
    available_tasks = time_measure._fieldnames

    # Loop over all tasks available inside TimeMeasure1.
    for task_name in available_tasks:
        # If a task selection is provided and the name of the current task is
        # not contained into the list, skip this loop for the current task.
        if selected_tasks is not None and task_name not in selected_tasks:
            continue

        # Skip calibration information, since it is not a gait task.
        if task_name == "infoForCalibration":
            continue

        # Access the current task contained inside time_measure, as a MATLAB
        # struct (e.g. time_measure.TUG)
        task_struct = getattr(time_measure, task_name)

        # Avoid processing invalid or non-structured entries.
        # If task_struct has no fields, skip this processing for the current task.
        if not hasattr(task_struct, "_fieldnames"):
            continue

        # Initialize a dictionary to store all valid trials of the current task.
        task_trials = {}

        # Loop over all trials available inside task_struct (Trial1, Trial2).
        for trial_name in task_struct._fieldnames:

            # Access task_struct.trial_name (e.g. TUG.Trial1) which is a structure.
            trial_struct = getattr(task_struct, trial_name)

            # Try to extract left ear IMU signals and metadata and store them
            # into a dictionary called task_trials, specific for each task.
            try:
                trial_data = extract_left_ear_trial(
                    trial_struct=trial_struct,
                    subject=subject,
                    task_name=task_name,
                    trial_name=trial_name)

                # quality check (qc) result is performed using check_trial_quality
                # function that computes complete checkup on the signals avoiding
                # potential wrong format signal analysis.
                qc = check_trial_quality(trial_data, expected_fs=100, min_duration_sec=3.0)

                # If quality check provides a positive result
                if qc["is_valid"]:
                    # quality_check field in trial_data is compiled using qc.
                    trial_data["quality_check"] = qc
                    # trial_data is considered valid and inserted into
                    # task_trials[trial_name].
                    task_trials[trial_name] = trial_data
                else:
                    print(f"[WARNING] {task_name} - {trial_name} | {summarize_quality_report(qc)}")

            except Exception as e:
                # If extraction fails, print an error and skip the current trial extraction.
                print(f"[WARNING] Failed to extract {task_name} - {trial_name}: {e}")

        # If at least one valid trial is found for the current task,
        # task_trials (data) is stored into subject_dataset dictionary.
        if len(task_trials) > 0:
            subject_dataset[task_name] = task_trials

        # Final subject_dataset is likely to have the following structure-type:
        # subject_dataset = {
        #     "TUG": {
        #         "Trial1": {...},
        #         "Trial2": {...}
        #     },
        #     "UTurn": {
        #         "Trial1": {...}
        #     }
        # }

    return subject_dataset


def build_dataset(root_path, selected_subjects=None, selected_tasks=None):
    """
    Build the dataset across multiple subjects.

    Returns
    -------
    dataset : dict
        Nested dictionary organized as:
        dataset[subject][task][trial] = extracted trial data
    """
    dataset = {}

    # Extract subject list from root path.
    subjects = get_subject_list(root_path)

    # If is provided a list of selected subjects, subjects is transformed
    # into selected_subjects.
    if selected_subjects is not None:
        subjects = [s for s in subjects if s in selected_subjects]

    # Loop over all subjects in the subject list.
    for subject in subjects:
        print(f"Processing subject {subject}...")

        # Try to load subject data structure and to build subject
        # task-specific dataset.
        try:
            data_struct = load_subject_mat(root_path, subject)
            dataset[subject] = build_subject_dataset(data_struct, subject, selected_tasks=selected_tasks)
        # Raise a warning if something went wrong.
        except Exception as e:
            print(f"[WARNING] Failed to process subject {subject}: {e}")

    return dataset


def summarize_dataset(dataset):
    """
    Print a simple summary of the constructed dataset.
    """
    # Length computation of dataset to define the number of subjects.
    n_subjects = len(dataset)

    # Initialize n_task and n_trials.
    n_tasks = 0
    n_trials = 0

    # Loop over tasks contained in subject data using function .values()
    # that extracts the number of elements within the dataset (at this level,
    # it corresponds to the number of tasks).
    for subject_data in dataset.values():
        n_tasks += len(subject_data)
        # Loop over trials: each task contains at least one trial and this loop
        # allows to define n_trials using .values() function.
        for task_data in subject_data.values():
            n_trials += len(task_data)

    # Debug dataset summary print.
    print("\n----- DATASET SUMMARY -----")
    print("Number of subjects:", n_subjects)
    print("Number of tasks:", n_tasks)
    print("Number of valid trials:", n_trials)

def save_dataset(dataset, save_path):
    """
    Save the constructed dataset as a pickle file.
    """
    # pickle format allows easier access to the dataset.
    with open(save_path, "wb") as f:
        pickle.dump(dataset, f)

    print(f"\nDataset saved to: {save_path}")


# main program.
if __name__ == "__main__":
    root_path = r"C:\Users\cesar\OneDrive - Politecnico di Torino\Desktop\TESI\Mirko Longagna\GSD development\data\Collected data"

    # Remember that subject 003 is not contained in the dataset.
    # f"{i:03d} creates a string using index i with 3 digits format.
    selected_subjects = [f"{i:03d}" for i in range(1, 22)] # ["001", "002", "003"]
    selected_tasks = ["TUG", "SixMinutesWalkingTest", "UTurn", "Stairs"]

    dataset = build_dataset(
        root_path=root_path,
        selected_subjects=selected_subjects,
        selected_tasks=selected_tasks)

    # Print debug dataset summary.
    summarize_dataset(dataset)

    # Define the path where results are expected to be stored.
    results_dir = os.path.join(
        r"C:\Users\cesar\OneDrive - Politecnico di Torino\Desktop\TESI\Mirko Longagna\GSD development",
        "results"
    )
    # If not existing, make directory; otherwise (if exist_ok is
    # already True), skip this step.
    os.makedirs(results_dir, exist_ok=True)

    # Save dataset.
    save_path = os.path.join(results_dir, "constructed_dataset.pkl")
    save_dataset(dataset, save_path)

    print("\nDataset subjects:", dataset.keys())

    # Loop over subjects, tasks and trials that prints
    # every signal shape.
    for subject, subject_data in dataset.items():
        print(f"\nSubject {subject}")
        for task, task_data in subject_data.items():
            print(f"  Task: {task}")
            for trial, trial_data in task_data.items():
                print(f"    Trial: {trial}")
                print(f"      Acc shape: {trial_data['Acc'].shape}")
                print(f"      Gyr shape: {trial_data['Gyr'].shape}")
                print(f"      Mag shape: {trial_data['Mag'].shape}")
                print(f"      Time shape: {trial_data['Time'].shape}")
                print(f"      Fs: {trial_data['Fs']}")