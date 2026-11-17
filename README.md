# 📦 Streamlit ML Portfolio Application

Une application web interactive showcasing des projets de Machine Learning et Deep Learning utilisant Streamlit.

## ✨ Projets inclus

| Projet | Description | Temps | Modèle |
|--------|-------------|-------|--------|
| 🔢 **MNIST** | Reconnaissance de chiffres manuscrits | 🟢 Fast | TensorFlow/Keras |
| 🌍 **Schelling** | Simulation de ségrégation socio-économique | 🔴 Long | NumPy |
| 😊 **Expression Faciale** | Détection d'émotions par analyse faciale | 🟠 Medium | MediaPipe + TensorFlow |
| 🎯 **YOLOv8** | Détection d'objets en temps réel | 🟢 Fast | Ultralytics |
| 📉 **NeuralProphet** | Prédiction de séries temporelles | 🟢 Fast | NeuralProphet |

## 🚀 Installation

### Prérequis
- Python 3.9+
- pip ou conda

### Setup initial

1. **Cloner le repo ou télécharger les fichiers**
```bash
cd MLprojects_streamlit
```

2. **Créer un environnement virtuel (recommandé)**
```bash
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate
```

3. **Installer les dépendances**
```bash
pip install -r requirements.txt
```

### Configuration des fichiers

Assurez-vous que la structure de dossiers est correcte :
```
MLprojects_streamlit/
├── streamlit_app.py
├── config.py
├── requirements.txt
├── README.md
├── pages/
│   ├── project_1.py (MNIST)
│   ├── project_2.py (Schelling)
│   ├── project_3.py (Expression Faciale)
│   ├── project_4.py (YOLOv8)
│   └── project_5.py (NeuralProphet)
├── models/
│   ├── project_1.keras
│   ├── face_expression_detection.h5
│   └── yolov8n.pt
└── assets/
    └── images/
        ├── mnist_p1.png
        ├── parabole_p2.png
        ├── FER.png
        ├── YOLO.png
        └── neural_prophet.png
```

## 🏃 Lancer l'application

```bash
streamlit run streamlit_app.py
```

L'application s'ouvrira automatiquement à `http://localhost:8501`

## 🔧 Téléchargement des modèles

Certains modèles sont volumineux et doivent être téléchargés séparément :

### Modèle MNIST (project_1.keras)
- Doit être fourni ou entraîné
- Télécharger depuis le répertoire models/

### Modèle Expression Faciale (face_expression_detection.h5)
- Doit être fourni ou entraîné
- Placer dans le répertoire models/

### Modèle YOLOv8 (yolov8n.pt)
- Sera téléchargé automatiquement au premier lancement
- Stocké dans le répertoire models/

## 📊 Projets détaillés

### 🔢 Projet 1 : Reconnaissance MNIST
- Dessinez un chiffre sur canvas
- Le modèle prédit le chiffre en temps réel
- Visualisation du prétraitement

**Modèle :** TensorFlow/Keras (CNN)

### 🌍 Projet 2 : Modèle de Schelling
- Simulation interactive de ségrégation spatiale
- Paramètres ajustables
- Visualisation heatmaps

**Concept :** Économie comportementale

### 😊 Projet 3 : Détection d'Expression Faciale
- Prise de photos via caméra
- Détection des landmarks faciaux (MediaPipe)
- Classification d'émotions (6 classes)
- Visualisation des vecteurs de mouvement

**Modèle :** RNN avec landmarks faciaux

### 🎯 Projet 4 : YOLOv8
- Téléchargement ou capture d'images
- Détection d'objets en temps réel
- 80 classes COCO dataset
- Résultats détaillés par objet

**Modèle :** YOLOv8n (Nano)

### 📉 Projet 5 : Prédiction de Séries Temporelles
- Données générées ou fichiers personnalisés
- Entraînement avec NeuralProphet
- Visualisation des prédictions
- Téléchargement des résultats

**Modèle :** NeuralProphet (LSTM + Multi-head Attention)

## 🐛 Dépannage

### "Modèle non trouvé"
- Vérifiez que le fichier modèle existe dans le dossier `models/`
- Utilisez les chemins relatifs (géré automatiquement par `config.py`)

### "Image non trouvée"
- Vérifiez la structure `assets/images/`
- Assurez-vous que les fichiers PNG existent

### Erreurs TensorFlow/CUDA
- Réinstallez TensorFlow: `pip install tensorflow --upgrade`
- Vérifiez votre installation CUDA si GPU est requis

### Lenteur du chargement
- Les modèles sont cachés en mémoire avec `@st.cache_resource`
- Premier chargement plus lent (normal)

## 📦 Dépendances principales

- **streamlit** (1.32.2+) - Framework web
- **tensorflow** (2.16.1) - Deep Learning
- **opencv-python-headless** - Vision par ordinateur
- **mediapipe** (0.10.14) - Détection faciale
- **ultralytics** - YOLOv8
- **neuralprophet** - Séries temporelles
- **plotly** - Visualisations interactives

Voir `requirements.txt` pour la liste complète.

## 🎨 Améliorations et problèmes connus

### Points à améliorer
- ✅ Meilleure gestion des erreurs de chemin
- ✅ Interface utilisateur modernisée
- ⏳ Modèle YOLOv8 optimisé pour GPU
- ⏳ Support du streaming vidéo en temps réel
- ⏳ Dashboard de comparaison de modèles

### Limitations
- **Modèle Emotion** : Dépendant de la pose du visage (tête droite)
- **YOLOv8** : Version nano, moins précise que versions plus grandes
- **NeuralProphet** : Performance dépend de la qualité des données

## 📝 Licence

Projet éducatif. Libre d'utilisation avec attribution.

## 👥 Contributeurs

- Développement principal : [Votre nom]
- Modèle Emotion : Louison Ribouchon, Bastien Dejardin (IMT-Nord-Europe)

## 📧 Support

Pour toute question ou problème :
1. Vérifiez le dépannage ci-dessus
2. Consultez la documentation de chaque bibliothèque
3. Ouvrez une issue sur le répertoire

---

**Version :** 2.0 (Enhanced with better error handling and visuals)
**Dernière mise à jour :** 2024-11
