import pandas as pd
import numpy as np
from pathlib import Path

from utils.scaler import MinMaxScalerNP

# ==============================
# Configurações
# ==============================
TIME_STEPS = 60
TARGET_COLUMN = "Close"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

DATA_PATH = DATA_DIR / "petr4_raw.csv"

# ==============================
# Carregamento e limpeza
# ==============================
def load_and_clean_data():
    df = pd.read_csv(DATA_PATH)

    df["Date"] = pd.to_datetime(df["Date"])
    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    df = df.dropna()
    df = df.sort_values("Date")

    return df[[TARGET_COLUMN]]

# ==============================
# Normalização
# ==============================
def scale_data(df):
    scaler = MinMaxScalerNP()
    scaled_data = scaler.fit_transform(df.values)

    MODEL_DIR.mkdir(exist_ok=True)
    scaler.save(MODEL_DIR / "scaler.pkl")

    return scaled_data

# ==============================
# Criação das sequências
# ==============================
def create_sequences(data, time_steps):
    X, y = [], []

    for i in range(time_steps, len(data)):
        X.append(data[i - time_steps:i, 0])
        y.append(data[i, 0])

    return np.array(X), np.array(y)

# ==============================
# Split treino / validação / teste
# ==============================
def split_data(X, y, train_size=0.7, val_size=0.15):
    train_end = int(len(X) * train_size)
    val_end = int(len(X) * (train_size + val_size))

    return (
        X[:train_end], y[:train_end],
        X[train_end:val_end], y[train_end:val_end],
        X[val_end:], y[val_end:]
    )

# ==============================
# Pipeline principal
# ==============================
def preprocess():
    df = load_and_clean_data()
    scaled_data = scale_data(df)

    X, y = create_sequences(scaled_data, TIME_STEPS)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    X_train, y_train, X_val, y_val, X_test, y_test = split_data(X, y)

    DATA_DIR.mkdir(exist_ok=True)

    np.save(DATA_DIR / "X_train.npy", X_train)
    np.save(DATA_DIR / "y_train.npy", y_train)
    np.save(DATA_DIR / "X_val.npy", X_val)
    np.save(DATA_DIR / "y_val.npy", y_val)
    np.save(DATA_DIR / "X_test.npy", X_test)
    np.save(DATA_DIR / "y_test.npy", y_test)

    print("Pré-processamento concluído!")
    print("Shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

if __name__ == "__main__":
    preprocess()
