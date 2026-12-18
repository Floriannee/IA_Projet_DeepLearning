# Projet Usine 4.0

## Présentation
Projet application au deep learning de l'année 2026-2027 de CY Tech réalisé par : 
- Florianne PAN
- Loric HAGARD
- Abdellah DJEDIDI
- Junjie (Eric) SHAO

## Prérequis

### Installation (une seule fois, environ 15 minutes)
L'environnement est géré par **uv**. uv installe aussi la bonne version de Python : inutile d'installer
Python vous-même.

Installez uv, une fois par ordinateur (aucun droit d'administrateur n'est nécessaire), puis fermez et
   rouvrez le terminal :

   ```bash
   # Windows (PowerShell)
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   # macOS et Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```


## Lancer le projet

Depuis la racine, lancer dans un premier temps pour synchroniser les dépendances: 
```
uv sync
```

Ensuite lancer:
```
uv run marimo edit
```

Puis exécuter dans l'ordre les 4 briques du projet. Au début de la brique 1, cliquez sur le bouton "Télécharger NEU-DET depuis Kaggle" pour télécharger les données du projet.
