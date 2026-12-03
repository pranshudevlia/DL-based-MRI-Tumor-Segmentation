# NeuroVision: Deep Learning-Based MRI Tumor Segmentation

NeuroVision is a Python-based medical image segmentation project that
trains deep learning models to identify and segment tumor regions in
grayscale MRI slices. The pipeline covers data discovery, preprocessing,
augmentation, model construction, training, validation, testing,
quantitative evaluation, and prediction visualization.

The implementation uses **PyTorch** and **MONAI** and supports three 2D
model configurations: U-Net, Transformer-based UNETR, and a deeper
residual U-Net configuration.

> **Scope:** The active workflow is 2D. A 3D dataset implementation
> exists in `data.py` as commented-out code, but 3D training is not
> enabled by the current training script.

## Table of Contents

-   [Overview](#overview)
-   [Pipeline](#pipeline)
-   [Model Architectures](#model-architectures)
-   [Dataset Format](#dataset-format)
-   [Preprocessing and Augmentation](#preprocessing-and-augmentation)
-   [Training Methodology](#training-methodology)
-   [Evaluation](#evaluation)
-   [Visualization](#visualization)
-   [Project Structure](#project-structure)
-   [Requirements and Installation](#requirements-and-installation)
-   [Running the Project](#running-the-project)
-   [Generated Outputs](#generated-outputs)
-   [Implementation Notes and Future
    Work](#implementation-notes-and-future-work)
-   [Disclaimer](#disclaimer)

## Overview

The project uses supervised image segmentation. Each MRI slice is paired
with a corresponding ground-truth tumor mask. A segmentation network
learns to predict a pixel-level mask from the MRI image.

The code is divided into three main modules:

-   **`data.py`** --- discovers MRI images and masks, filters empty
    masks, splits the dataset, defines the dataset class, applies
    augmentation, and creates PyTorch data loaders.
-   **`trainer.py`** --- builds the selected model and coordinates
    training, evaluation, prediction visualization, and result saving.
-   **`utils.py`** --- implements the training loop, early stopping,
    Dice and IoU metrics, test evaluation, and epoch-level
    visualizations.

## Pipeline

The end-to-end workflow is:

1.  Discover MRI image files in the supplied dataset directory.
2.  Derive the corresponding mask filenames.
3.  Remove samples whose masks contain no non-zero pixels.
4.  Split the filtered data into training, validation, and test sets.
5.  Load grayscale MRI slices and masks into PyTorch datasets.
6.  Apply augmentation to training images and their corresponding masks.
7.  Initialize the selected MONAI segmentation architecture.
8.  Train the model while monitoring validation loss and segmentation
    metrics.
9.  Apply learning-rate scheduling and early stopping.
10. Evaluate the trained model on the test set.
11. Save model weights, metric reports, training history, and prediction
    visualizations.

## Model Architectures

The `--model-type` command-line option selects one of the following
configurations.

### 1. 2D U-Net --- `unet_2d`

A compact encoder-decoder model created using
`monai.networks.nets.UNet`.

Configuration: - One input channel for grayscale MRI images. - One
output channel for binary segmentation. - Channels: `(8, 16, 32)`. -
Strides: `(2, 2)`. - No residual units.

This is the default model.

### 2. Transformer-Based UNETR --- `unetr_2d`

A 2D UNETR model created using MONAI, combining Transformer-based image
representation with a segmentation architecture.

Configuration: - Input/output channels: `1`. - Input image size:
`256 × 256`. - Feature size: `8`. - Hidden size: `256`. - MLP dimension:
`1024`. - Attention heads: `4`. - Instance normalization. -
Convolutional and residual blocks enabled. - Dropout rate: `0.2`.

### 3. Residual U-Net Configuration --- `nnunet_2d`

Despite the option name, this configuration is constructed using MONAI's
`UNet` class, with a deeper architecture, residual units, and dropout.

Configuration: - One input channel and one output channel. - Channels:
`(8, 16, 32, 64)`. - Strides: `(2, 2, 2)`. - Two residual units. -
Dropout: `0.3`.

## Dataset Format

The data loader expects patient-level subdirectories. Each image must
have a corresponding mask with `_mask` appended to the image filename
stem.

Example:

``` text
dataset/
├── Patient_001/
│   ├── Patient_001_slice_1.tif
│   ├── Patient_001_slice_1_mask.tif
│   ├── Patient_001_slice_2.tif
│   └── Patient_001_slice_2_mask.tif
├── Patient_002/
│   ├── Patient_002_slice_1.tif
│   └── Patient_002_slice_1_mask.tif
└── ...
```

The loader searches using the pattern:

``` text
data_dir/*/*[0-9].tif
```

For every discovered image, it creates the mask path by adding `_mask`
before the file extension.

**The dataset is not included in this repository.** Supply your own
dataset using the expected directory and filename convention.

## Preprocessing and Augmentation

### Image and mask loading

The `MriDataset` class in `data.py`: - Reads MRI images and masks in
grayscale using OpenCV. - Converts MRI images into PyTorch tensors. -
Converts masks to floating-point tensors with values scaled to
`[0, 1]`. - Applies the same spatial transformation to an image and its
corresponding mask when augmentation is enabled.

### Empty-mask filtering

`filter_zero_masks()` checks each mask for non-zero pixels. Samples with
empty masks are removed before the dataset is split.

### Dataset splitting

`split_data()` first reserves 30% of the filtered samples, then divides
that portion equally into validation and test sets. This gives an
approximate split of:

-   Training: **70%**
-   Validation: **15%**
-   Testing: **15%**

The split uses `random_state=42`.

### Training augmentation

Albumentations applies the following transformations to training
samples:

  Transformation        Configuration
  --------------------- --------------------------------------------------
  Rotation              Up to 15 degrees
  Horizontal flip       Probability 0.3
  Vertical flip         Probability 0.3
  Affine                Scale 0.9--1.1; shear -10 to 10
  Brightness/contrast   Limits of 0.2
  Random gamma          Range 80--120
  Gaussian noise        Probability 0.3
  Gaussian blur         Blur limit 3; probability 0.2
  Coarse dropout        Up to 8 holes; maximum height and width 8 pixels

Augmentation is applied to the training dataset. Validation and test
datasets are loaded without these training augmentations.

## Training Methodology

The training workflow is coordinated by `trainer.py` and implemented in
`utils.py`.

### Loss function

The active training script uses `BCEWithLogitsLoss` with a
positive-class weight:

-   U-Net and UNETR: `pos_weight = 3.0`
-   Residual U-Net configuration: `pos_weight = 5.0`

### Optimizer and learning rate

The models use the **Adam optimizer**.

-   U-Net and UNETR learning rate: `0.001`
-   Residual U-Net learning rate: `0.0005`

### Learning-rate scheduling

`ReduceLROnPlateau` monitors validation loss. When the loss stops
improving for the configured patience period, the learning rate is
multiplied by `0.5`, down to a minimum of `1e-6`.

-   U-Net and UNETR scheduler patience: 5 epochs.
-   Residual U-Net scheduler patience: 4 epochs.

### Early stopping and checkpointing

The `EarlyStopping` utility monitors validation loss and saves model
weights when a new best validation loss is reached. The training loop
uses a patience of 7 epochs. If validation loss does not improve for
this period, training stops and the saved best weights are reloaded.

### Training history

For each epoch, the training loop records: - Training loss. - Validation
loss. - Validation Dice score. - Validation IoU score.

The scheduler is stepped using validation loss. Validation prediction
visualizations are saved every 10 epochs.

## Evaluation

The test evaluation uses two overlap-based segmentation metrics.

### Dice Coefficient

Measures the overlap between the predicted tumor mask and the
ground-truth mask. Higher values indicate greater overlap.

### Intersection over Union (IoU)

Also known as the Jaccard index, IoU measures the intersection of
predicted and ground-truth regions divided by their union. Higher values
indicate better overlap.

Predictions are thresholded at `0.5` before metric calculation. The
evaluation function reports the mean and standard deviation of Dice and
IoU across evaluated samples.

## Visualization

The project creates three-panel comparisons:

1.  **Input:** Original grayscale MRI slice.
2.  **Ground Truth:** MRI image overlaid with its annotated tumor mask.
3.  **Prediction:** MRI image overlaid with the model's predicted mask.

During training, validation visualizations are saved every 10 epochs.
After testing, the script generates a comparison for up to six test
samples.

## Project Structure

``` text
NeuroVision/
├── data.py          # MRI loading, preprocessing, augmentation, data loaders
├── trainer.py       # Model creation, training orchestration, evaluation, outputs
├── utils.py         # Training loop, metrics, early stopping, visualizations
├── viz/             # Epoch-level validation visualizations
├── results/         # Model weights, reports, and prediction plots
└── README.md
```

## Requirements and Installation

Libraries used: - Python - PyTorch and Torchvision - MONAI - OpenCV -
NumPy and Pandas - Albumentations - Scikit-learn - Matplotlib - tqdm

Install the dependencies:

``` bash
pip install torch torchvision monai
pip install opencv-python numpy pandas
pip install albumentations scikit-learn matplotlib tqdm
```

Use a PyTorch installation compatible with your system and CUDA setup if
GPU acceleration is required.

## Running the Project

Clone the repository:

``` bash
git clone YOUR_REPOSITORY_URL
cd NeuroVision
```

Prepare the dataset using the directory and filename convention
described above.

### Train with 2D U-Net

``` bash
python trainer.py --data-dir /path/to/dataset
```

### Train with UNETR

``` bash
python trainer.py --data-dir /path/to/dataset --model-type unetr_2d
```

### Train with the residual U-Net configuration

``` bash
python trainer.py --data-dir /path/to/dataset --model-type nnunet_2d
```

### Set epochs and batch size

``` bash
python trainer.py --data-dir /path/to/dataset --model-type unet_2d --epochs 100 --batch-size 16
```

Supported model-type values:

  Argument      Configuration
  ------------- ------------------------------
  `unet_2d`     2D U-Net
  `unetr_2d`    Transformer-based UNETR
  `nnunet_2d`   Residual U-Net configuration

The script selects CUDA when available and otherwise uses the CPU.

## Generated Outputs

The script creates output directories as needed.

### `viz/`

Contains validation prediction visualizations generated during training
(every 10 epochs).

### `results/`

Contains model-specific: - Trained model weights (`.pt`). - Test metrics
in `.txt` format. - Test metrics and training history in `.json`
format. - Prediction visualizations comparing MRI images, ground-truth
masks, and predictions.

The reports include the model name, test Dice and IoU means and standard
deviations, and recorded training history.

## Implementation Notes and Future Work

-   The active workflow performs **2D MRI slice segmentation**.
-   A 3D dataset class and 3D-related branches exist in the source, but
    the main training script creates 2D data loaders and calls training
    and evaluation with `is_3d=False`.
-   The `nnunet_2d` option is implemented using MONAI's `UNet` with
    residual units; it is not an imported nnU-Net implementation.
-   The loader expects the filename pattern and image/mask naming
    convention described above.
-   No specific Dice or IoU performance score is claimed here; results
    depend on the dataset, model, and training configuration.

Potential future extensions: - Complete and integrate the 3D MRI volume
training workflow. - Explore additional segmentation architectures and
configurations. - Experiment with preprocessing and augmentation
strategies. - Compare model performance across datasets and training
configurations. - Improve inference and visualization workflows.

## Disclaimer

This project is intended for educational and research purposes. It is
not a clinically validated diagnostic system and must not be used as a
substitute for professional medical interpretation or diagnosis.
