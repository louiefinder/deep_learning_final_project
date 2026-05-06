# Improving CNN Robustness on Rotated and Inverted MNIST Using Data Augmentation

**Author:** Louie Finder
**Course:** STAT 4744/5744, Advanced Deep Learning
**Date:** May 2026

## Overview

This project tests whether training-time data augmentation makes a CNN more robust to rotated and pixel-inverted versions of the MNIST test set. Three CNNs with identical architecture and training hyperparameters are trained: a baseline on clean MNIST, a rotation-only model, and a model trained with both rotation and inversion. All three are evaluated on the same four test variants (clean, rotated, inverted, rotated plus inverted) and compared.

The augmented model holds accuracy above 96% on all four test variants while losing only 1.65 points of clean-test accuracy compared to the baseline. The baseline drops to 19.81% on the combined transformation. The rotation-only ablation shows that each augmentation only fixes the specific transformation it was trained on.

## Files

- `final_project.ipynb` -- main Jupyter notebook with all code, training, and evaluation
- `report.pdf` -- final report
- `figures/`
  - `test_variants.png`
  - `training_curves.png`
  - `confusion_matrices.png`
  - `accuracy_comparison.png`
- `results_table.csv` -- accuracy and robustness gap for the two main models
- `results_table_full.csv` -- same table with the rotation-only ablation included

## Dependencies

The notebook is written for Google Colab with a GPU runtime, but it runs locally as well with the following packages:

- python 3.10 or newer
- torch 2.0 or newer
- torchvision 0.15 or newer
- numpy
- pandas
- matplotlib
- seaborn
- scikit-learn

A GPU is recommended. On a Colab T4 each model trains in about 1 to 2 minutes for 8 epochs.

## How to Run

1. Open `final_project.ipynb` in Google Colab or Jupyter.
2. In Colab, switch the runtime to a GPU under Runtime then Change runtime type and pick T4 GPU.
3. Run all cells from top to bottom. The MNIST dataset will download automatically into `./data` on the first run.
4. The notebook will produce four figures saved as PNGs in the working directory and two CSV results tables.

## Reproducibility

A fixed random seed of 42 is used for Python, NumPy, and PyTorch. The seed is reset just before each model is initialized so all three models start from identical weights. The four evaluation test sets are pre-built once with deterministic transformations so every model sees the same images at evaluation time.
