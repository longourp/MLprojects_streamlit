# Portfolio de projets ML

Une application Streamlit en français qui présente cinq démonstrations interactives de machine learning, vision par ordinateur et simulation.

## Lancer l'application

Python 3.9 ou plus récent est recommandé.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS / Linux : source .venv/bin/activate

pip install -r requirements.txt
streamlit run streamlit_app.py
```

La page d'accueil permet de rechercher un projet, de filtrer par thème et d'ouvrir une démonstration. La navigation Streamlit reste également disponible dans la barre latérale.

## Démonstrations

| Page | Expérience | À savoir |
|---|---|---|
| Chiffres manuscrits | Dessiner un chiffre, effacer le tracé et comparer les hypothèses MNIST. | Nécessite `models/project_1.keras` pour prédire. |
| Ségrégation de Schelling | Choisir la taille de grille, les cases vides, une graine reproductible et la tolérance des agents. | Fonctionne sans modèle pré-entraîné. |
| Expressions faciales | Comparer deux photos depuis une caméra ou des fichiers téléversés. | Nécessite `models/face_expression_detection.h5`; résultats expérimentaux seulement. |
| Détection d'objets | Téléverser une image et régler le seuil de confiance YOLO. | Le poids `yolov8n.pt` est téléchargé par Ultralytics s'il n'est pas déjà disponible. |
| Séries temporelles | Utiliser l'exemple déterministe ou importer des données CSV/XLSX, choisir leur fréquence et exporter les prévisions. | Le fichier doit contenir au moins sept lignes valides. |

Les modèles personnalisés sont facultatifs pour naviguer dans l'application. Les pages qui en ont besoin affichent un message explicite lorsqu'un fichier est absent.

## Structure

```text
streamlit_app.py       Accueil, recherche et filtres
ui.py                  Thème et éléments communs
config.py              Chemins indépendants du répertoire de lancement
schelling_model.py     Simulation numérique sans dépendance Streamlit
timeseries_data.py    Génération et validation des séries importées
pages/                 Démonstrations Streamlit
models/                Modèles pré-entraînés facultatifs
assets/images/         Illustrations et document de présentation
tests/                 Tests unitaires du modèle et des données
```

## Vérifications

```bash
python -m unittest discover -s tests
python -m compileall config.py ui.py schelling_model.py timeseries_data.py streamlit_app.py pages
```

## Notes

- Les prévisions utilisent NeuralProphet ; leur durée dépend de la taille des données et du nombre de cycles d'entraînement.
- Les données importées avec des dates répétées sont regroupées par moyenne ; les lignes dont la date ou la valeur n'est pas exploitable sont ignorées et signalées.
- Les démonstrations faciales et YOLO ne sont pas conçues pour des décisions de production.
