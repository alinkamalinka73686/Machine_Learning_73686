# Model Card – MNIST CNN

## 1. Model Overview

This project uses a Convolutional Neural Network (CNN) built with PyTorch to classify handwritten digits from the MNIST dataset.

The model predicts one of ten classes, representing digits from 0 to 9.

**Model details:**
- Model type: Convolutional Neural Network (CNN)
- Framework: PyTorch
- Input shape: 1 × 28 × 28
- Output classes: 10
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 3
- Random seed: 0

## 2. Intended Use

The model is intended for educational and experimental purposes, particularly handwritten digit recognition and machine learning robustness evaluation.

It can be used to:
- Classify handwritten digits.
- Study CNN performance.
- Evaluate model robustness under image corruption.
- Compare clean and corrupted test accuracy.

The model is not intended for high-risk or safety-critical applications.

## 3. Dataset and Data Description

The model is trained and evaluated using the MNIST dataset.

MNIST contains grayscale images of handwritten digits from 0 to 9.

Preprocessing:
- Images are converted to PyTorch tensors using ToTensor().
- Pixel values are normalized to the [0, 1] range.
- Training and testing datasets are loaded separately.

## 4. Evaluation Metrics

The primary evaluation metric is classification accuracy.

Robustness is evaluated using three types of image corruption:

1. Gaussian noise with sigma values:
   0, 0.05, 0.1, 0.2.

2. Gaussian blur with radius values:
   0, 1, 2.

3. Brightness changes with factors:
   0.5, 0.75, 1.0, 1.25, 1.5.

Accuracy is measured for each corruption severity.

Results are saved in:
- results/task1_corruption_results.csv
- results/task1_robustness_curves.png

Actual accuracy values should be taken from the experiment output.

## 5. Limitations

- The model is trained only on the MNIST dataset.
- Performance on real-world handwritten images may be different.
- Image noise, blur, and brightness changes can reduce accuracy.
- The model may not generalize well to different image formats or resolutions.
- The model has only been trained for three epochs.

## 6. Ethical Considerations

This model is developed for educational purposes.

Potential ethical considerations include:
- Predictions may be incorrect.
- The model should not be used as the sole basis for important decisions.
- Dataset limitations may affect generalization.
- Model performance should be evaluated before deployment.

The model should be used responsibly, with its limitations clearly documented.

## 7. Security and Robustness

The project evaluates model robustness against Gaussian noise, blur, brightness changes, and FGSM adversarial attacks.

Adversarial training is also investigated as a defence technique.

These experiments help identify weaknesses and improve understanding of reliable machine learning systems.
