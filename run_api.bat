@echo off
echo Iniciando API LSTM Predictor - PETR4
echo.

REM Ativa o ambiente virtual
if exist venv\Scripts\activate.bat (
    call venv\Scripts\activate
) else (
    echo Ambiente virtual nao encontrado.
    echo Crie o ambiente com:
    echo python -m venv venv
    echo venv\Scripts\activate
    echo pip install -r requirements.txt
    pause
    exit /b
)

echo Ambiente virtual ativado.
echo Iniciando servidor FastAPI...
echo.

uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload

pause
