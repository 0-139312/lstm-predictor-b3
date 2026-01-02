from pydantic import BaseModel, Field
from typing import List

class PredictionRequest(BaseModel):
    last_prices: List[float] = Field(
        ...,
        min_items=60,
        max_items=60,
        description="Lista com exatamente 60 preços históricos de fechamento",
        example=[
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4, 32.1, 31.8, 31.9, 32.0,
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4, 32.1, 31.8, 31.9, 32.0,
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4, 32.1, 31.8, 31.9, 32.0,
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4, 32.1, 31.8, 31.9, 32.0,
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4, 32.1, 31.8, 31.9, 32.0,
            32.1, 32.3, 32.0, 31.9, 32.2, 32.4
        ]
    )

class PredictionResponse(BaseModel):
    predicted_price: float = Field(
        ...,
        description="Preço de fechamento previsto para o próximo dia",
        example=31.65
    )
