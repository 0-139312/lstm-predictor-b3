from fastapi import FastAPI, HTTPException
from api.schemas import PredictionRequest, PredictionResponse
from model.predict import predict_next_price

app = FastAPI(
    title="LSTM Stock Price Predictor",
    description="API para previsão do preço de fechamento da PETR4 usando LSTM",
    version="1.0.0"
)

@app.get("/")
def health_check():
    return {"status": "API funcionando corretamente"}

@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    if len(request.last_prices) != 60:
        raise HTTPException(
            status_code=400,
            detail="É necessário fornecer exatamente 60 preços históricos."
        )

    try:
        predicted_price = predict_next_price(request.last_prices)
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Erro ao gerar previsão: {str(e)}"
        )

    return PredictionResponse(predicted_price=predicted_price)
