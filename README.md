# MLP MNIST Classifier (PyTorch)

This project demonstrates a simple **supervised deep learning workflow** using the MNIST dataset and a Multi-Layer Perceptron (MLP) implemented in **PyTorch**.

---

## 📌 Project Overview

The goal of this project is to train a neural network to classify handwritten digits (0–9) using labeled image data.

The workflow includes:
- Loading labeled image data
- Training a neural network using supervised learning
- Evaluating the trained model
- Saving the trained model
- Running inference using the saved model

---

## 📊 Dataset

- **Name:** MNIST
- **Description:** A dataset of handwritten digits (0–9)
- **Format:** 28×28 grayscale images
- **Source:** Loaded directly using `torchvision.datasets`

---

## 🧠 Model

- **Type:** Multi-Layer Perceptron (MLP)
- **Framework:** PyTorch
- **Input:** Flattened 28×28 images
- **Output:** Digit class (0–9)

The model is trained using **supervised learning**, where each input image has a known label.

---

## ⚙️ Training Process

1. Load the MNIST training data
2. Preprocess and normalize the images
3. Train the neural network using labeled data
4. Monitor training performance
5. Save the trained model to disk

---

## 🧪 Testing & Inference

After training:
- The model is evaluated on test data
- The trained network is loaded
- Inference is performed on sample inputs to verify predictions

---

## 💾 Model Saving

The trained model is saved so it can be reused later without retraining.

---

## 🚀 Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy

---

## 📁 Project Purpose

This repository is intended for:
- Learning supervised deep learning fundamentals
- Understanding MLP training with PyTorch
- Practicing model saving and inference workflows

---

## 📜 License

This project is for educational purposes.