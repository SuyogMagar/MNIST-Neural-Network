from pathlib import Path

import numpy as np
import pandas as pd

from neural_network import forward_prop, get_accuracy, get_predictions, gradient_descent

DEFAULT_DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "train.csv"
KAGGLE_DATA_PATH = Path("/kaggle/input/competitions/digit-recognizer/train.csv")


def load_data(csv_path: Path):
    if not csv_path.exists():
        if KAGGLE_DATA_PATH.exists():
            csv_path = KAGGLE_DATA_PATH
        else:
            raise FileNotFoundError(
                f"Dataset not found at '{csv_path}'. "
                "Download 'train.csv' from the Kaggle Digit Recognizer competition "
                "and place it inside the 'data/' folder."
            )

    df = pd.read_csv(csv_path)
    data = np.array(df)
    m, n = data.shape
    np.random.shuffle(data)

    # First 1,000 rows for the dev (validation) set
    data_dev = data[0:1000].T
    Y_dev = data_dev[0]
    X_dev = data_dev[1:n] / 255.0

    # Remaining rows for training
    data_train = data[1000:m].T
    Y_train = data_train[0]
    X_train = data_train[1:n] / 255.0

    return X_train, Y_train, X_dev, Y_dev


def main():
    X_train, Y_train, X_dev, Y_dev = load_data(DEFAULT_DATA_PATH)
    W1, b1, W2, b2 = gradient_descent(X_train, Y_train, iterations=500, alpha=0.1)

    _, _, _, A2_dev = forward_prop(W1, b1, W2, b2, X_dev)
    dev_acc = get_accuracy(get_predictions(A2_dev), Y_dev)
    print(f"\nDev (validation) Accuracy: {dev_acc:.4f}")


if __name__ == "__main__":
    main()
