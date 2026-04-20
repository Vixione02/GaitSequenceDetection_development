"""
This script is the main entry point for running the complete pipeline.

Its goal is to connect dataset loading, preprocessing, method execution,
and output generation in a single reproducible workflow.

Depending on the configuration, it can be used to:
- run one method on selected data
- test the end-to-end processing chain
- generate outputs for analysis or validation

Core scientific logic should remain inside src/, while this file only
coordinates the execution flow.
"""