# Hybrid Quantum GAN for Medical Image Augmentation

This project implements a **Hybrid Quantum Generative Adversarial Network (QGAN)** for medical images from **BreastMNIST**, using **PennyLane** and **PyTorch**.
The goal is to generate synthetic images to augment small training datasets and evaluate the impact on a downstream CNN classifier.

---

## 🩺 Dataset & Task

* **Dataset**: BreastMNIST v2

  * 780 grayscale breast ultrasound images (28×28)
  * Binary classification: **malignant** vs **normal/benign**

* **Data splits**:

  * Train: 546 images
  * Validation: 78 images
  * Test: 156 images

* **Baseline classifier**:

  * Simple 3-layer CNN
  * Evaluated with **accuracy** and **AUC** on the test set

---

## ⚛️ Hybrid Quantum GAN

### Quantum Generator

* 5 qubits, 6 layers of **StronglyEntanglingLayers**
* Angle embedding of a low-dimensional latent vector
* Measures **Pauli-Z expectations** to produce quantum latent features

### Classical Decoder

* Fully-connected + transposed convolution layers
* Maps quantum features to 28×28 images

### Classical Discriminator

* CNN-based binary discriminator
* Loss: **Binary Cross-Entropy (BCE)** with label smoothing

### Augmentation Protocol

1. Train the QGAN on BreastMNIST
2. Generate a fixed number of synthetic images (e.g., 300)
3. Concatenate synthetic images with real dataset
4. Retrain the CNN on the augmented dataset

---

## 📊 Comparative Study

| Condition | Accuracy | AUC   |
| --------- | -------- | ----- |
| Original  | ~73%     | ~0.59 |
| + QGAN    | ~73%     | ~0.58 |
| + CGAN    | ~73%     | ~0.64 |

> Numbers are illustrative and may vary depending on random seed, training time, and architecture choices.

---

## 🛠️ Tech Stack

* **Quantum ML**: `pennylane`, `pennylane-lightning`
* **Deep Learning**: `torch`, `torchvision`
* **Medical Data**: `medmnist` (BreastMNIST v2)
* **Analysis & Visualization**: `numpy`, `matplotlib`, `seaborn`, `scikit-learn`
* **Language**: Python 3.10+
* **Recommended Environment**: Jupyter Lab or VS Code with CUDA-enabled GPU

---

## 💻 Local Installation

```bash
# Clone the repository
git clone https://github.com/Abdellah-elm/QGAN/
cd QGAN

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\activate    # Windows

# Install dependencies
pip install pennylane pennylane-lightning torch torchvision medmnist scikit-learn matplotlib seaborn

# Launch Jupyter
jupyter lab
```

Open the notebook `QGAN_BreastMNIST-1.ipynb` and follow the setup and execution cells.

---

## 📝 Notebook Workflow

1. Set up environment and check GPU availability
2. Load and preprocess the BreastMNIST dataset
3. Train the baseline CNN on the original dataset
4. Define and train the Hybrid QGAN (quantum generator + classical decoder + discriminator)
5. Generate synthetic images and augment the training set
6. Retrain CNN on the augmented dataset
7. (Optional) Train a CGAN for comparison
8. Visualize training curves, generated images, and final metrics

---

## 🔬 Example Results

* **Original (546 images)**: accuracy ≈ 73%, AUC ≈ 0.59
* **Original + QGAN (846 images)**: accuracy ≈ 73%, AUC ≈ 0.58
* **Original + CGAN (846 images)**: accuracy ≈ 73%, AUC ≈ 0.64

---

## 📂 Project Structure

```
QGAN_BreastMNIST-1.ipynb  # Main notebook
models/                     # (Optional) Python modules for CNN, generator, discriminator
train.py                     # Modular training scripts
augment.py                   # Synthetic image generation scripts
```

> The notebook includes all theory, model definitions, and augmentation experiments. It can later be modularized for a cleaner project layout.
