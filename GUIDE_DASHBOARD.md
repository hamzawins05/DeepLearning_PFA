# 🚀 Deep Learning Dashboard

Interface web interactive pour visualiser et analyser les modèles de Deep Learning avec des diagrammes professionnels.

## 📋 Prérequis

- Python 3.10+
- Un environnement virtuel configuré

## 🔧 Installation

### 1. Activer l'environnement virtuel

**PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**Command Prompt (cmd):**
```cmd
venv\Scripts\activate.bat
```

**Bash/Linux/Mac:**
```bash
source venv/bin/activate
```

### 2. Installer les dépendances

```bash
pip install -r requirements.txt
```

## 🚀 Lancer le Dashboard

### Option 1 : Interface Web (Streamlit) - ⭐ Recommandé

```bash
streamlit run app.py
```

Le dashboard s'ouvrira automatiquement à `http://localhost:8501`

**Fonctionnalités:**
- 📊 Accueil avec statistiques globales
- 🧠 Analyse détaillée du MLP (accuracy, précision, recall, F1-score)
- 🎯 Page CNN (en développement)
- 🔄 Page RNN (en développement)
- 📈 Comparaison des modèles

### Option 2 : Script Python directement

```bash
python main.py
```

## 📊 Pages disponibles

1. **📊 Accueil** - Vue d'ensemble et statistiques globales
2. **🧠 MLP** - Analyse détaillée du modèle MLP avec :
   - Architecture du réseau
   - Métriques de performance (Accuracy, Precision, Recall, F1-Score)
   - Matrice de confusion
   - Distribution des probabilités prédites

3. **🎯 CNN** - Modèle CNN (en développement)
4. **🔄 RNN** - Modèle RNN (en développement)
5. **📈 Comparaison** - Comparaison des performances entre tous les modèles

## 📁 Structure du projet

```
DeepLearning_PFA/
├── app.py                    # Dashboard Streamlit 🌐
├── main.py                   # Point d'entrée principal
├── requirements.txt          # Dépendances du projet
├── models/
│   ├── mlp_custom.py        # Modèle MLP
│   ├── cnn_lenet.py         # Modèle CNN (vide)
│   └── rnn_model.py         # Modèle RNN (vide)
├── training/
│   ├── train_mlp.py         # Entraînement MLP
│   ├── train_cnn.py         # Entraînement CNN (vide)
│   └── train_rnn.py         # Entraînement RNN (vide)
├── utils/
│   ├── preprocessing.py     # Chargement des données
│   ├── gpu_utils.py         # Gestion GPU/CPU
│   ├── save_load.py         # Sauvegarde/chargement modèles
│   ├── metrics.py           # Calcul des métriques
│   └── visualization.py     # Visualisations
├── gui/
│   ├── dashboard.py         # (ancien - utiliser app.py à la place)
│   └── ...
├── saved_models/
│   └── mlp_model.pth        # Modèle MLP entraîné
└── venv/                     # Environnement virtuel
```

## 💡 Utilisation

### Entraîner le modèle MLP

```bash
python main.py
```

### Visualiser les résultats

```bash
streamlit run app.py
```

Puis navigue dans les différentes pages du dashboard pour explorer les résultats.

## 🎨 Graphiques disponibles

- **Matrice de Confusion** - Heatmap pour visualiser les vrais/faux positifs/négatifs
- **Distribution des Probabilités** - Histogramme des prédictions
- **Comparaison des Modèles** - Graphiques en ligne pour comparer les métriques
- **Distribution des Classes** - Diagrammes en barres

## 📝 Notes

- Les modèles CNN et RNN sont actuellement en développement
- Vous pouvez ajouter vos propres graphiques en modifiant `app.py`
- Les données d'exemple affichées dans la comparaison doivent être mises à jour avec vos vrais résultats

## 🔗 Ressources

- [Streamlit Documentation](https://docs.streamlit.io/)
- [Plotly Documentation](https://plotly.com/python/)
- [PyTorch Documentation](https://pytorch.org/docs/)

## 📧 Support

Pour toute question ou problème, consultez la documentation officielle des bibliothèques utilisées.
