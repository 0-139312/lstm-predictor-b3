import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from tensorflow.keras.models import load_model

from utils.scaler import MinMaxScalerNP

# ==============================
# Caminhos
# ==============================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

# ==============================
# Carregamento
# ==============================
model = load_model(MODEL_DIR / "lstm_petr4.keras")
scaler = MinMaxScalerNP.load(MODEL_DIR / "scaler.pkl")

X_test = np.load(DATA_DIR / "X_test.npy")
y_test = np.load(DATA_DIR / "y_test.npy")

# ==============================
# Previsão
# ==============================
y_pred = model.predict(X_test)

y_test_real = scaler.inverse_transform(y_test.reshape(-1, 1))
y_pred_real = scaler.inverse_transform(y_pred)

# ==============================
# Visualização
# ==============================
plt.figure(figsize=(10, 5))
plt.plot(y_test_real, label="Preço Real")
plt.plot(y_pred_real, label="Preço Previsto")
plt.title("Previsão LSTM - PETR4 (Dados de Teste)")
plt.xlabel("Tempo")
plt.ylabel("Preço de Fechamento (R$)")
plt.legend()
plt.tight_layout()
plt.show()
