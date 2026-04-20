"""
This module implements a gait sequence detection (GSD) method based on
a K-Nearest Neighbors classifier.

As for all methods in this project, this module represents a complete
processing pipeline rather than a standalone trained model.

Typical steps include:
- preprocessing of raw signals
- segmentation into analysis windows
- feature preparation
- window-level prediction
- reconstruction of the continuous temporal output
- post-processing of the predicted signal

The output is a temporal prediction of walking vs non-walking periods.
"""