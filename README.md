# MNIST Neural Network (From Scratch)

A simple 2-layer neural network built from scratch using only **NumPy** to classify handwritten digits from the Kaggle [Digit Recognizer (MNIST)](https://www.kaggle.com/competitions/digit-recognizer) competition.

## Architecture

- **Input layer:** 784 neurons (28×28 flattened pixels, normalized to `[0, 1]`)
- **Hidden layer:** 10 neurons with **ReLU** activation
- **Output layer:** 10 neurons with **Softmax** activation
- **Training:** Batch gradient descent (`iterations=500`, `alpha=0.1`)

## Project Structure

```text
MNIST-Neural-Network/
├── data/
│   └── .gitkeep                 # Put train.csv here (ignored by Git)
├── notebooks/
│   └── mnist_from_scratch.ipynb # Original Kaggle notebook
├── src/
│   ├── __init__.py
│   ├── neural_network.py        # Core network functions
│   └── train.py                 # Loads data, trains, and evaluates
├── .gitignore
├── requirements.txt
└── README.md
```

## Run Locally

1. **Create and activate a virtual environment** (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Download the dataset:**
   Download `train.csv` from the [Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data) competition and place it in `data/train.csv`.

4. **Train the model:**
   ```powershell
   python src/train.py
   ```
