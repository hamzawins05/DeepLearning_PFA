#!/bin/bash
# Script pour lancer le dashboard facilement

cd "$(dirname "$0")" || exit

echo "🚀 Deep Learning Dashboard Launcher"
echo "===================================="

# Activer l'environnement virtuel
if [ -f "venv/bin/activate" ]; then
    source venv/bin/activate
    echo "✅ Environnement virtuel activé"
else
    echo "❌ Environnement virtuel non trouvé"
    exit 1
fi

# Installer les dépendances si nécessaire
echo "📦 Vérification des dépendances..."
pip install -q -r requirements.txt

# Lancer le dashboard
echo ""
echo "🌐 Lancement du dashboard Streamlit..."
echo "📍 URL: http://localhost:8501"
echo ""
streamlit run app.py
