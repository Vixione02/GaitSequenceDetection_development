Project structure for gait analysis pipeline (IMU-based)

src/
│
├── utils/
│   │
│   ├── preprocessing.py
│   │   # Signal preprocessing functions:
│   │   # - filtering
│   │   # - gravity alignment
│   │   # - resampling
│   │   # - normalization
│   │
│   ├── quality_check.py
│   │   # Data quality checks:
│   │   # - missing data
│   │   # - signal consistency
│   │
│   ├── metrics.py
│   │   # Computation of gait parameters:
│   │   # - stride duration
│   │   # - step time
│   │   # - speed
│   │
│   └── visualization.py
│       # Plotting and visualization utilities
│
├── methods/
│   │
│   ├── gsd_RF.py
│   ├── gsd_KNN.py
│   │
│   │   # Each method contains:
│   │   # - preprocessing
│   │   # - model loading / definition
│   │   # - signal segmentation (windowing)
│   │   # - prediction
│   │   # - reconstruction of continuous signal
│   │   # - post-processing (thresholding, smoothing)
│   │
│   │   # NOTE:
│   │   # A method is NOT just a trained model,
│   │   # but a full pipeline from raw signal to output.
│
├── scripts/
│   │
│   ├── train.py
│   ├── validation.py
│   ├── optimization.py
│   │
│   │   # Scripts used for:
│   │   # - training models
│   │   # - hyperparameter tuning
│   │   # - validation and testing
│
├── dataset_construction.py
│   # Loading raw .mat files and building structured dataset
│
├── data_exploration.py
│   # Debugging and exploration of raw data
│
└── main.py
    # Entry point for running full pipeline