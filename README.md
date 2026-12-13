# Surveillance Épidémiologique DSME · Aide à la décision

Projet d'analyse de données et d'aide à la décision sur les données de surveillance épidémiologique régionale au Sénégal (`dsme_clean.csv`).

## Contenu
- `projet_sante_colab.ipynb` : notebook Google Colab structuré en 5 parties (Carte de données, nettoyage & cible, exploration / ACP / coordonnées parallèles, combinaison de modèles avec validation croisée répétée 5×5, export `.pkl`).
- `app.py` : application interactive Streamlit (Carte de données, carte du Sénégal + graphiques, combinaison & proposition de modèle, simulateur régional d'aide à la décision).
- `dsme_clean.csv` : jeu de données nettoyé (141 observations sur 14 régions, 2015–2025).

## Lancer en local
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Déployer en ligne
Poussez ce dossier (`projet-sante`) dans un dépôt GitHub dédié puis connectez-le sur [share.streamlit.io](https://share.streamlit.io) avec `app.py` comme fichier principal.
