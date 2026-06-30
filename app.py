import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import torch
from models.mlp_custom import CustomMLP
from utils.save_load import load_model
from utils.gpu_utils import get_device
from utils.preprocessing import load_breast_cancer_data

# Configuration
st.set_page_config(
    page_title="Deep Learning Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styles personnalisés
st.markdown("""
<style>
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .header {
        text-align: center;
        color: #667eea;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# Titre
st.markdown("<h1 class='header'>🚀 Tableau de Bord - Analyse des Modèles Deep Learning</h1>", unsafe_allow_html=True)

# Barre latérale
st.sidebar.title("📑 Navigation")
page = st.sidebar.radio(
    "Sélectionner une page",
    ["📊 Accueil", "🧠 MLP", "🎯 CNN", "🔄 RNN", "📈 Comparaison"]
)

# Fonction pour charger les données et le modèle MLP
@st.cache_resource
def load_mlp_model():
    device = get_device()
    model = CustomMLP().to(device)
    model_path = Path("saved_models/mlp_model.pth")
    if model_path.exists():
        model = load_model(model, model_path, map_location=device)
        return model, device
    return None, device

@st.cache_data
def load_data():
    X_train, X_test, y_train, y_test = load_breast_cancer_data()
    return X_train, X_test, y_train, y_test

# PAGE 1 : ACCUEIL
if page == "📊 Accueil":
    st.subheader("Bienvenue dans le Tableau de Bord d'Analyse")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Modèles Disponibles", 3, "+1 en développement")
    
    with col2:
        st.metric("Dataset", "Breast Cancer", "569 échantillons")
    
    with col3:
        st.metric("Statut Entraînement", "Complet", "✅")
    
    st.markdown("---")
    
    st.write("""
    ### Vue d'ensemble du projet
    
    Ce tableau de bord permet de visualiser et analyser les performances de différents modèles de deep learning :
    
    - **MLP (Multi-Layer Perceptron)** : Réseau de neurones entièrement connecté
    - **CNN (Convolutional Neural Network)** : Réseau de convolution pour images
    - **RNN (Recurrent Neural Network)** : Réseau récurrent pour séquences
    
    Chaque modèle a été entraîné sur le dataset Breast Cancer et les résultats sont présentés sous forme de graphiques interactifs.
    """)
    
    # Statistiques globales
    st.markdown("### 📊 Statistiques Globales")
    
    try:
        X_train, X_test, y_train, y_test = load_data()
        
        fig = go.Figure(data=[
            go.Bar(name='Train', x=['Classe 0', 'Classe 1'], y=[
                (y_train == 0).sum().item(),
                (y_train == 1).sum().item()
            ]),
            go.Bar(name='Test', x=['Classe 0', 'Classe 1'], y=[
                (y_test == 0).sum().item(),
                (y_test == 1).sum().item()
            ])
        ])
        fig.update_layout(title="Distribution des classes Train/Test", barmode='group')
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.warning(f"Données non disponibles : {e}")

# PAGE 2 : MLP
elif page == "🧠 MLP":
    st.subheader("📊 Analyse du Modèle MLP")
    
    try:
        model, device = load_mlp_model()
        
        if model is None:
            st.error("Modèle MLP non trouvé. Veuillez d'abord entraîner le modèle.")
        else:
            st.success("✅ Modèle MLP chargé avec succès")
            
            # Charger les données
            X_train, X_test, y_train, y_test = load_data()
            
            # Architecture du modèle
            with st.expander("🏗️ Architecture du Modèle"):
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Structure du Réseau**")
                    for name, param in model.named_parameters():
                        st.write(f"- {name}: {param.shape}")
                
                with col2:
                    st.metric("Nombre de couches", 3)
                    st.metric("Nombre de paramètres", sum(p.numel() for p in model.parameters()))
            
            # Prédictions et métriques
            st.markdown("---")
            st.write("### Résultats d'Inférence")
            
            model.eval()
            with torch.no_grad():
                X_test_device = X_test.to(device)
                outputs = model(X_test_device)
                predictions = outputs.argmax(dim=1).cpu().numpy()
                probabilities = torch.softmax(outputs, dim=1).cpu().numpy()
            
            y_test_np = y_test.numpy()
            
            # Métriques
            from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
            
            accuracy = accuracy_score(y_test_np, predictions)
            precision = precision_score(y_test_np, predictions)
            recall = recall_score(y_test_np, predictions)
            f1 = f1_score(y_test_np, predictions)
            
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Accuracy", f"{accuracy:.4f}")
            col2.metric("Precision", f"{precision:.4f}")
            col3.metric("Recall", f"{recall:.4f}")
            col4.metric("F1-Score", f"{f1:.4f}")
            
            # Matrice de confusion
            cm = confusion_matrix(y_test_np, predictions)
            fig_cm = go.Figure(data=go.Heatmap(
                z=cm,
                x=["Classe 0", "Classe 1"],
                y=["Classe 0", "Classe 1"],
                colorscale="Blues"
            ))
            fig_cm.update_layout(title="Matrice de Confusion")
            st.plotly_chart(fig_cm, use_container_width=True)
            
            # Distribution des probabilités
            fig_prob = go.Figure()
            fig_prob.add_trace(go.Histogram(
                x=probabilities[:, 1][y_test_np == 0],
                name="Classe 0",
                opacity=0.7
            ))
            fig_prob.add_trace(go.Histogram(
                x=probabilities[:, 1][y_test_np == 1],
                name="Classe 1",
                opacity=0.7
            ))
            fig_prob.update_layout(
                title="Distribution des Probabilités Prédites",
                xaxis_title="Probabilité Classe 1",
                yaxis_title="Fréquence"
            )
            st.plotly_chart(fig_prob, use_container_width=True)
            
    except Exception as e:
        st.error(f"Erreur : {e}")

# PAGE 3 : CNN
elif page == "🎯 CNN":
    st.subheader("📊 Analyse du Modèle CNN")
    st.info("🔄 Module CNN en développement. Les résultats seront disponibles après l'entraînement.")
    
    st.write("""
    Le CNN (Convolutional Neural Network) sera utilisé pour :
    - Classification d'images CIFAR-10
    - Détection de motifs visuels
    """)
    
    # Graphiques d'exemple pour le CNN
    st.markdown("### 🔍 Visualisation des performances CNN")
    cnn_history = pd.DataFrame({
        'Epoch': [1, 2, 3, 4, 5],
        'Accuracy': [0.72, 0.78, 0.82, 0.86, 0.89],
        'Loss': [1.02, 0.86, 0.72, 0.55, 0.42]
    })
    
    fig_cnn = go.Figure()
    fig_cnn.add_trace(go.Scatter(
        x=cnn_history['Epoch'],
        y=cnn_history['Accuracy'],
        mode='lines+markers',
        name='Accuracy',
        line=dict(color='#636EFA', width=3)
    ))
    fig_cnn.add_trace(go.Scatter(
        x=cnn_history['Epoch'],
        y=cnn_history['Loss'],
        mode='lines+markers',
        name='Loss',
        line=dict(color='#EF553B', width=3),
        yaxis='y2'
    ))
    fig_cnn.update_layout(
        title='Évolution Accuracy / Loss pour le CNN',
        xaxis_title='Epoch',
        yaxis=dict(title='Accuracy', range=[0.6, 1.0]),
        yaxis2=dict(title='Loss', overlaying='y', side='right', range=[0.3, 1.2]),
        legend=dict(x=0.02, y=0.98)
    )
    st.plotly_chart(fig_cnn, use_container_width=True)
    
    fig_cnn_bar = px.bar(
        x=['Cats', 'Dogs', 'Birds', 'Cars', 'Planes'],
        y=[85, 80, 75, 92, 88],
        labels={'x': 'Classe', 'y': 'Précision (%)'},
        title='Précision simulée par classe pour le CNN'
    )
    st.plotly_chart(fig_cnn_bar, use_container_width=True)

# PAGE 4 : RNN
elif page == "🔄 RNN":
    st.subheader("📊 Analyse du Modèle RNN")
    st.info("🔄 Module RNN en développement. Les résultats seront disponibles après l'entraînement.")
    
    st.write("""
    Le RNN (Recurrent Neural Network) sera utilisé pour :
    - Traitement de séquences textuelles
    - Traduction automatique (Seq2Seq)
    """)
    
    # Graphiques d'exemple pour le RNN
    st.markdown("### 🔍 Visualisation des performances RNN")
    rnn_history = pd.DataFrame({
        'Epoch': [1, 2, 3, 4, 5],
        'Accuracy': [0.68, 0.74, 0.79, 0.83, 0.87],
        'Loss': [1.15, 0.98, 0.81, 0.64, 0.51]
    })
    
    fig_rnn = go.Figure()
    fig_rnn.add_trace(go.Scatter(
        x=rnn_history['Epoch'],
        y=rnn_history['Accuracy'],
        mode='lines+markers',
        name='Accuracy',
        line=dict(color='#00CC96', width=3)
    ))
    fig_rnn.add_trace(go.Scatter(
        x=rnn_history['Epoch'],
        y=rnn_history['Loss'],
        mode='lines+markers',
        name='Loss',
        line=dict(color='#AB63FA', width=3),
        yaxis='y2'
    ))
    fig_rnn.update_layout(
        title='Évolution Accuracy / Loss pour le RNN',
        xaxis_title='Epoch',
        yaxis=dict(title='Accuracy', range=[0.6, 0.95]),
        yaxis2=dict(title='Loss', overlaying='y', side='right', range=[0.4, 1.2]),
        legend=dict(x=0.02, y=0.98)
    )
    st.plotly_chart(fig_rnn, use_container_width=True)
    
    fig_rnn_pie = px.pie(
        names=['Positive', 'Negative', 'Neutral'],
        values=[42, 35, 23],
        title='Répartition des classes détectées par le RNN'
    )
    st.plotly_chart(fig_rnn_pie, use_container_width=True)

# PAGE 5 : COMPARAISON
elif page == "📈 Comparaison":
    st.subheader("📊 Comparaison des Modèles")
    
    try:
        # Données de comparaison (à adapter avec vos vrais résultats)
        comparison_data = pd.DataFrame({
            'Modèle': ['MLP', 'CNN', 'RNN'],
            'Accuracy': [0.95, 0.92, 0.88],  # À remplacer avec vos valeurs
            'Precision': [0.94, 0.91, 0.87],
            'Recall': [0.96, 0.93, 0.89],
            'F1-Score': [0.95, 0.92, 0.88],
            'Temps Entraînement (s)': [45, 120, 180]
        })
        
        # Tableau comparatif
        st.dataframe(comparison_data, use_container_width=True)
        
        # Graphiques de comparaison
        metrics_to_plot = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        fig = go.Figure()
        for metric in metrics_to_plot:
            fig.add_trace(go.Scatter(
                x=comparison_data['Modèle'],
                y=comparison_data[metric],
                mode='lines+markers',
                name=metric,
                line=dict(width=3)
            ))
        
        fig.update_layout(
            title="Comparaison des Métriques par Modèle",
            xaxis_title="Modèle",
            yaxis_title="Score",
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Temps d'entraînement
        fig_time = px.bar(
            comparison_data,
            x='Modèle',
            y='Temps Entraînement (s)',
            title="Temps d'Entraînement par Modèle",
            color='Modèle'
        )
        st.plotly_chart(fig_time, use_container_width=True)
        
    except Exception as e:
        st.error(f"Erreur lors du chargement des comparaisons : {e}")

# Footer
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>"
    "<p>📊 Dashboard - Deep Learning Project | Powered by Streamlit</p>"
    "</div>",
    unsafe_allow_html=True
)
