"""
This module is used for exploratory analysis of the raw dataset.

Its purpose is to inspect the structure of the MATLAB files, verify how
signals and metadata are stored, and support debugging during the early
development phase.

Typical operations include:
- inspection of nested data structures
- printing available fields and task organization
- checking signal shapes and sampling frequencies
- quick visualization of raw signals
- verification of dataset consistency

This module is intended for exploration and debugging, not for the final pipeline.
"""
import os
import scipy.io
root_path = r"C:\Users\cesar\OneDrive - Politecnico di Torino\Desktop\TESI\Mirko Longagna\GSD development\data\Collected data"

# Data are stored at the path above. Extraction of subject is fundamental:
# root_path contains subjects' folders (names '001', ..., '021') and other
# folders that do not refer to specific patients. First step is to create a
# list of subjects, avoiding wrong folders inclusion.
subjects = [d for d in os.listdir(root_path)
    if os.path.isdir(os.path.join(root_path, d)) and d.isdigit() and len(d) == 3]
# Ascending sorting of subjects' list.
subjects = sorted(subjects)

# Every subject within 'Collected data' contains a subfolder
# called 'Standardized' which contains two MATLAB structures:
# data.mat and infoForAlgo.mat.
for subject in subjects:
    std_folder = os.path.join(root_path, subject, "Standardized")
    data_mat = os.path.join(std_folder, "data.mat")
    info_mat = os.path.join(std_folder, "infoForAlgo.mat")

    # Debug print
    print(f"\nSubject {subject}")
    print("  data.mat exists:", os.path.exists(data_mat))
    print("  infoForAlgo.mat exists:", os.path.exists(info_mat))


# Select the subject ID (folder name)
subject = "001"

# Build the full path to the .mat file
# The structure is:
# root_path / subject / Standardized / data.mat
file_path = os.path.join(root_path, subject, "Standardized", "data.mat")

# Load the MATLAB .mat file
# squeeze_me=True removes unnecessary dimensions (e.g. 1x1 arrays → scalars)
# struct_as_record=False allows accessing MATLAB structs as Python objects
mat = scipy.io.loadmat(file_path, squeeze_me=True, struct_as_record=False)

# Print all variables stored inside the .mat file
# print(mat.keys()) # given output: dict_keys(['__header__', '__version__', '__globals__', 'data', '__function_workspace__'])

# Extract the variable named "data" from the MATLAB file
data = mat["data"]

# Print the Python type of the loaded variable
# print(type(data)) # given output: <class 'scipy.io.matlab._mio5_params.mat_struct'>

# Print the fields (attributes) of the MATLAB struct
# Equivalent to MATLAB: fieldnames(data)
# print(data._fieldnames) # given output: ['TimeMeasure1']

# Access the nested struct "TimeMeasure1".
time_measure = data.TimeMeasure1

# print(type(time_measure)) # given output: <class 'scipy.io.matlab._mio5_params.mat_struct'>

# print(dir(time_measure)) # Given output:
# data
# └── TimeMeasure1
    # └── Test1
    # └── infoForCalibration
    # ├── Test2
    # ├── Test3
    # ├── SixMinutesWalkingTest
    # ├── StandingBalance
    # ├── UTurn
    # ├── TUG
    # ├── ThirtySecondsStS
    # ├── Stairs

# Print only the MATLAB fields inside TimeMeasure1
time_measure = data.TimeMeasure1
# given output:
# ['Test1', 'infoForCalibration', 'Test2', 'Test3', 'SixMinutesWalkingTest', 'StandingBalance', 'UTurn', 'TUG', 'ThirtySecondsStS', 'Stairs']
# print(time_measure._fieldnames)

# Example: inspect the Timed Up and Go task
tug = time_measure.TUG
# print(type(tug)) # given output: <class 'scipy.io.matlab._mio5_params.mat_struct'>
# print(tug._fieldnames) # given output: ['Trial1', 'Trial2']`
# data structure up to now:
# data
# └── TimeMeasure1
#     └── ...
#     └── TUG
#         ├── Trial1
#         └── Trial2
#     └── ...

tug_1 = data.TimeMeasure1.TUG.Trial1
# print(type(tug_1)) # Given output: <class 'scipy.io.matlab._mio5_params.mat_struct'>
# print(tug_1._fieldnames) # ['StartDateTime', 'TimeZone', 'SU_INDIP', 'Standards']
# StartDateTime, TimeZone are metadata, Standards contains protocol informations,
# SU_INDIP (SU = Sensor Unit) contains real data.
# Data structure up to now:
# data
# └── TimeMeasure1
#     └── ...
#     └── TUG
#         ├── Trial1
#             ├── StartDateTime
#             ├── TimeZone
#             ├── SU_INDIP
#             └── Standards
#         └── Trial2
#             ├── StartDateTime
#             ├── ...
#     └── ...

# Evaluate SU_INDIP type and content.
sensors = tug_1.SU_INDIP

# print(type(sensors)) # given output: <class 'scipy.io.matlab._mio5_params.mat_struct'>
# print(sensirs._fieldnames) # given output: ['LowerBack', 'Pocket', 'LeftFoot', 'RightFoot', 'LeftEar']

# Data structure up to now:
# data
# └── TimeMeasure1
#     └── TUG
#         └── Trial1
#             └── SU_INDIP
#                 ├── LowerBack
#                 ├── Pocket
#                 ├── LeftFoot
#                 ├── RightFoot
#                 └── LeftEar

# Exploration inside LeftEar structure
left_ear = sensors.LeftEar

# print(type(sensors)) # given output: ['Acc', 'Gyr', 'Mag', 'Timestamp', 'Fs']
# print(sensors._fieldnames) # given output: ['Acc', 'Gyr', 'Mag', 'Timestamp', 'Fs']

# Final data structure:
# data
# └── TimeMeasure1
#     └── TUG
#         └── Trial1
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

# Extract raw signals and metadata from the left-ear IMU
acc = left_ear.Acc
gyr = left_ear.Gyr
mag = left_ear.Mag
timestamp = left_ear.Timestamp
fs = left_ear.Fs

# Print basic information to understand the data structure
'''print("Sampling frequency:", fs)
print("Acc type:", type(acc))
print("Gyr type:", type(gyr))
print("Mag type:", type(mag))
print("Timestamp type:", type(timestamp))

print("Acc shape:", acc.shape)
print("Gyr shape:", gyr.shape)
print("Mag shape:", mag.shape)
print("Timestamp shape:", timestamp.shape)
Given output:
Sampling frequency: <scipy.io.matlab._mio5_params.mat_struct object at 0x0000020A768BAE10>
Acc type: <class 'numpy.ndarray'>
Gyr type: <class 'numpy.ndarray'>
Mag type: <class 'numpy.ndarray'>
Timestamp type: <class 'numpy.ndarray'>
Acc shape: (8897, 3)
Gyr shape: (8897, 3)
Mag shape: (8897, 3)
Timestamp shape: (8897,)'''

# Print the structure type of the sampling frequency field
# print("Fs type:", type(fs))
# Given output: Fs type: <class 'scipy.io.matlab._mio5_params.mat_struct'>

# If Fs is still a MATLAB struct, inspect its fields
# print("Fs fields:", fs._fieldnames)
# Given output: Fs fields: ['Acc', 'Gyr', 'Mag']

# Inspect the content of each field inside Fs
# for field in fs._fieldnames:
#     value = getattr(fs, field)
#     print(f"{field}: {value} (type: {type(value)})")
# Given output: Acc: 100 (type: <class 'int'>)
# Gyr: 100 (type: <class 'int'>)
# Mag: 100 (type: <class 'int'>)

# At this point, it is clear that all the three types of signals
# are synchronized and acquired at a sampling frequency of 100 Hz.

# Data example for each sensor:
# Accelerometer: ~ [0.97, 0.12, -0.20] (already gravity-normalized)
# Gyroscope: ~ [0.4, 0.1, 0.8]
# Magnetometer: ~ [-20, -14, -18]
#
# Timestamp example is the following [739687.55557326 ...]
# This is not written in seconds but in MATLAB datenum and for that
# it represents an absolute timing since year 0. This is not useful for
# temporal analysis, it needs to be converted into seconds.
# Extract IMU signals
acc = left_ear.Acc # shape (N, 3)
gyr = left_ear.Gyr # shape (N, 3)
mag = left_ear.Mag # shape (N, 3)
timestamp = left_ear.Timestamp

# Sampling frequency
fs = left_ear.Fs.Acc  # 100 Hz

# Time conversion.
time = (timestamp - timestamp[0]) * 24 * 3600