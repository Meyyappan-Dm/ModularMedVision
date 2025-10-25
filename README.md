# **Modular Deep Learning Pipeline for Image Classification and Medical Image Segmentation**

This repository contains a **modular PyTorch-based deep learning framework** designed for **image classification** and **medical image segmentation** tasks. It focuses on **flexibility**, **reproducibility**, and **clean module separation** across models, training, loss management, and configuration.

***

## **Overview**

This project tackles two key computer vision challenges:

- **Image Classification** – illustrated with MNIST digit recognition  
- **Medical Image Segmentation** – demonstrated with CT scan pixel-level segmentation  

The framework is highly modular, making it ideal for learning, research, and extension to new datasets or architectures.

***

## **Architecture**

### **Core Modules**

- **`modules/global_config.py`**  
  Centralizes all training and model hyperparameters such as dataset paths, learning rates, batch size, and device configuration. Ensures experimental consistency.

- **`modules/loss.py` (LossManager)**  
  Aggregates multiple loss terms (like **cross-entropy**, **L2 regularization**) and manages their relative weights. Supports logging to **TensorBoard** for real-time tracking of performance.

- **`modules/trainer.py` (Trainer)**  
  Implements the full **training loop**, including optimizer setup, learning rate scheduling, checkpointing, and gradient/weight logging.

- **`modules/util.py`**  
  Includes reusable **utility functions** for data handling, layer creation, one-hot encoding, and model initialization.



## **Workflow**

1. **MNIST Classification (`mnist_train.py`)**  
   Loads and preprocesses the MNIST dataset, trains a CNN using the modular components, and validates overall framework consistency.

2. **FCN Pretraining (`fcn_pretrain.py`)**  
   Loads pixel-level labeled data similar to CT imagery, trains an FCN for pixelwise classification, and saves pretrained weights.

3. **CT Scan Segmentation (`fcn_ctscan.py`)**  
   Loads medical CT images and expert-labeled masks, fine-tunes or retrains the FCN, and outputs predicted segmentation masks and metrics.

***

## **Key Features**

- **Modularity** – Each functional component (loss, training, configuration) is isolated for easy customization.  
- **Reproducibility** – Seed control, path consistency, and centralized configuration ensure repeatable results.  
- **Logging & Visualization** – Integrated with **TensorBoard** to track loss, accuracy, and gradients.  
- **Checkpointing** – Periodic model saving for experiment continuation and selection of best-performing models.  
- **Device Awareness** – Automatically detects available **CPU** or **GPU** to optimize computation.

***

## **Outputs**

- Trained **model checkpoints** for classification and segmentation stages  
- **TensorBoard logs** showing performance over epochs  
- **Quantitative metrics** like accuracy, mean Intersection-over-Union (mIU), and confusion matrices  
- **Segmentation result images** for CT scan experiments  

