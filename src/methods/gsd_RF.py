"""
This module implements a gait sequence detection (GSD) method based on
a Random Forest classifier.

In this project, a method is defined as a complete processing pipeline,
not only as a trained model. Therefore, this module includes all the steps
required to transform raw IMU signals into final walking-segment predictions.

Typical steps include:
- preprocessing of raw signals
- segmentation into analysis windows
- feature preparation
- prediction using the trained classifier
- reconstruction of a continuous temporal output
- post-processing of the predicted signal

The output is a temporal prediction of walking vs non-walking periods.
"""