@echo off
REM Script pour lancer le dashboard facilement sur Windows

cd /d "%~dp0"

echo.
echo ╔════════════════════════════════════════════╗
echo ║  🚀 Deep Learning Dashboard Launcher       ║
echo ╚════════════════════════════════════════════╝
echo.

REM Activer l'environnement virtuel
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    echo ✅ Environnement virtuel activé
) else (
    echo ❌ Environnement virtuel non trouvé
    pause
    exit /b 1
)

REM Installer les dépendances si nécessaire
echo.
echo 📦 Vérification des dépendances...
pip install -q -r requirements.txt

REM Lancer le dashboard
echo.
echo ╔════════════════════════════════════════════╗
echo ║  🌐 Lancement du dashboard Streamlit       ║
echo ║  📍 URL: http://localhost:8501             ║
echo ╚════════════════════════════════════════════╝
echo.

streamlit run app.py

pause
