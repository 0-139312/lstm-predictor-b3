import numpy as np
from tensorflow.keras.models import load_model
import joblib
from pathlib import Path

# ==============================
# Constantes
# ==============================
TIME_STEPS = 60

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "lstm_petr4.keras"
SCALER_PATH = BASE_DIR / "scaler.pkl"

# ==============================
# Carregamento do modelo e scaler
# ==============================
model = load_model(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)

# ==============================
# Função de previsão
# ==============================
def predict_next_price(last_prices: list[float]) -> float:
    """
    Recebe uma lista com exatamente 60 preços históricos
    e retorna a previsão do próximo preço de fechamento.
    """

    if len(last_prices) != TIME_STEPS:
        raise ValueError("É necessário fornecer exatamente 60 valores.")

    last_prices = np.array(last_prices, dtype=np.float32).reshape(-1, 1)

    # Normalização
    scaled = scaler.transform(last_prices)

    # Ajuste para o formato LSTM [batch, time_steps, features]
    X_input = scaled.reshape(1, TIME_STEPS, 1)

    # Previsão
    prediction_scaled = model.predict(X_input, verbose=0)

    # Retorno ao valor real
    prediction_real = scaler.inverse_transform(prediction_scaled)

    return float(prediction_real[0][0])
