# LSTM Stock Price Predictor – PETR4

API REST desenvolvida em Python para previsão do preço de fechamento da ação PETR4 (B3), utilizando um modelo de Deep Learning do tipo LSTM (Long Short-Term Memory).

Projeto acadêmico desenvolvido para a FIAP, integrando conceitos de Machine Learning, Deep Learning, FastAPI e boas práticas de engenharia de software.

## Objetivo do Projeto

**Construir uma API capaz de:**

Receber uma série temporal de preços históricos

Normalizar os dados com um scaler previamente treinado

Executar inferência utilizando um modelo LSTM

Retornar a previsão do próximo preço de fechamento da ação

## Tecnologias Utilizadas

Python 3.11+

FastAPI

Uvicorn

TensorFlow

Keras

NumPy

Pandas

Scikit-learn

Joblib

## Estrutura do Projeto
lstm-predictor-b3/
│
├── main.py
├── schemas.py
│
├── model/
│   ├── lstm_petr4.keras
│   ├── scaler.pkl
│   ├── predict.py
│   ├── train_lstm.py
│   └── evaluate_model.py
│
├── notebooks/
│   ├── collect_data.py
│   └── preprocess_data.py
│
├── requirements.txt
├── README.md
└── AVALIACAO.txt

## Instalação do Ambiente
### Criar e ativar ambiente virtual

**Windows (PowerShell):**

python -m venv venv
venv\Scripts\activate

### Instalar dependências
pip install -r requirements.txt

### Execução da API

**No diretório raiz do projeto:**

python -m uvicorn main:app --reload


**A aplicação ficará disponível em:**

http://127.0.0.1:8000

## Documentação da API (Swagger)

**Acesse no navegador:**

http://127.0.0.1:8000/docs

## Endpoints Disponíveis
### Health Check

**GET /**

Resposta esperada:

{
  "status": "ok"
}

### Previsão de Preço

**POST /predict**

Exemplo de requisição (JSON):
{
  "last_prices": [
    31.54, 32.87, 31.02, 33.45, 32.12, 31.98, 33.58, 32.41, 31.15, 33.29,
    32.74, 31.66, 33.05, 32.23, 31.37, 33.51, 32.92, 31.08, 32.47, 33.14,
    31.85, 32.63, 33.39, 31.21, 32.55, 31.72, 33.48, 32.09, 31.44, 33.21,
    32.81, 31.93, 33.07, 32.36, 31.59, 33.54, 32.18, 31.12, 33.41, 32.77,
    31.88, 33.25, 32.51, 31.49, 33.11, 32.04, 31.27, 33.59, 32.96, 31.61,
    33.32, 32.44, 31.78, 33.03, 32.29, 31.35, 33.47, 32.68, 31.19, 33.16
  ]
}

Exemplo de resposta:
{
  "predicted_price": 31.49713897705078
}

## Modelo de Machine Learning

**Arquitetura:** LSTM (Long Short-Term Memory)

**Framework:** TensorFlow / Keras

**Normalização:** MinMaxScaler

O modelo e o scaler são carregados em tempo de execução

O treinamento foi realizado com dados históricos da ação PETR4

## Observações Técnicas

Avisos do TensorFlow e do Scikit-learn são esperados e não comprometem a execução

O modelo é carregado uma única vez para otimizar desempenho

A API foi testada via Swagger UI com retorno HTTP 200

## Status do Projeto

✔ API funcional

✔ Modelo LSTM integrado

✔ Testes realizados via Swagger

✔ Pronto para avaliação acadêmica (FIAP)

## Autor

Alexandre Mazzini
Projeto acadêmico — FIAP

## Considerações Finais

Este projeto demonstra a aplicação prática de Deep Learning em séries temporais financeiras, integrando ciência de dados, engenharia de software e exposição via API REST.