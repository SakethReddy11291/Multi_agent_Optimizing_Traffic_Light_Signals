@echo off
cd /d "%~dp0"
echo =============================================
echo  DRL Traffic Prediction App
echo =============================================
echo.
echo [1/3] Installing requirements...
python -m pip install flask pandas numpy scikit-learn joblib --quiet 2>nul
echo.
echo [2/3] Training prediction models...
python "%~dp0train_models.py"
echo.
echo [3/3] Starting app at http://localhost:5050
echo        Press Ctrl+C to stop
echo.
python "%~dp0app.py"
pause
