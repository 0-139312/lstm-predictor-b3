import yfinance as yf
import pandas as pd

SYMBOL = "PETR4.SA"
START_DATE = "2015-01-01"
END_DATE = "2024-12-31"

def collect_stock_data():
    print("Baixando dados da ação:", SYMBOL)

    df = yf.download(
        SYMBOL,
        start=START_DATE,
        end=END_DATE,
        progress=False
    )

    df.reset_index(inplace=True)

    df.to_csv("data/petr4_raw.csv", index=False)

    print("Dados coletados com sucesso!")
    print(df.head())

if __name__ == "__main__":
    collect_stock_data()
