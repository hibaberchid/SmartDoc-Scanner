# SmartDoc Scanner

## Sujet 11 - Document Perspective Correction

Projet académique de vision par ordinateur permettant
la détection, l'extraction et le redressement automatique
de documents photographiés avec une distorsion perspective.

## Objectifs

- Détecter automatiquement les bordures d'un document.
- Extraire les quatre coins de la feuille.
- Calculer une matrice d'homographie.
- Corriger la distorsion perspective.
- Générer une version couleur et noir et blanc.
- Proposer une interface interactive de numérisation.

## Technologies utilisées

- Python 3.10
- OpenCV
- NumPy
- Matplotlib
- Streamlit
- Pillow

## Dataset

Le projet utilise un échantillon du dataset SmartDoc 2015.

- 3 vidéos
- 30 images extraites
- Annotations XML des quatre coins
- Trois catégories : fiche technique, lettre et magazine

Source :
https://zenodo.org/records/1230218

## Pipeline de traitement

1. Acquisition de l'image
2. Conversion en niveaux de gris
3. Filtre gaussien
4. Détection des contours avec Canny
5. Transformée de Hough
6. Détection du quadrilatère et des quatre coins
7. Calcul de la matrice d'homographie
8. Correction avec warpPerspective
9. Binarisation adaptative
10. Exportation du document

## Fonctionnalités

- Importation d'images JPG, JPEG et PNG
- Acquisition par webcam
- Sélection d'images SmartDoc
- Détection automatique des documents
- Ajustement manuel des quatre coins
- Comparaison avant/après
- Visualisation des étapes du pipeline
- Affichage de la matrice de transformation
- Téléchargement en couleur et noir et blanc

## Architecture du projet

```text
Sujet11_DocumentScanner/
├── data/
│   ├── raw/
│   └── test/
├── src/
│   ├── __init__.py
│   ├── extract_frames.py
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── corner_detection.py
│   ├── perspective.py
│   ├── pipeline.py
│   ├── evaluation.py
│   └── visualization.py
├── results/
│   ├── preprocessing/
│   ├── edges/
│   ├── hough/
│   ├── contours/
│   ├── corrected/
│   ├── pipeline/
│   ├── evaluation/
│   └── figures/
├── app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Créer un environnement virtuel :

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Lancement de l'application

```powershell
python -m streamlit run app.py
```

Adresse locale :

http://localhost:8501

## Préparation du dataset

Télécharger l'échantillon SmartDoc depuis la source
officielle et extraire l'archive dans data/raw.

Extraire les images des vidéos :

```powershell
python src/extract_frames.py
```

## Exécution du pipeline complet

```powershell
python main.py
```

## Évaluation des performances

```powershell
python src/evaluation.py
python src/visualization.py
```

## Résultats expérimentaux

| Métrique | Résultat |
|---|---:|
| Images évaluées | 30 |
| Réussite technique | 100 % |
| IoU moyen | 91,22 % |
| IoU minimum | 0,3587 |
| IoU maximum | 0,9923 |
| Détections correctes (IoU >= 0,75) | 93,33 % |
| Erreur moyenne des coins | 21,02 pixels |
| Temps moyen de traitement | 147,04 ms |
| Lignes Hough détectées | 5023 |

## Comparaison avant et après optimisation

Le taux de détection de quadrilatères est passé
de 76,67 % à 100 % après optimisation.

L'optimisation repose sur :

- CLAHE
- Plusieurs configurations de Canny
- Fermeture morphologique
- Seuillage d'Otsu
- Enveloppe convexe
- Sélection du plus grand quadrilatère admissible

## Graphiques des performances

### Comparaison des taux de détection

![Detection](results/figures/01_detection_comparison.png)

### IoU par image

![IoU](results/figures/02_iou_per_image.png)

### Erreur des coins

![Erreur](results/figures/03_corner_error.png)

### Temps de traitement

![Temps](results/figures/04_processing_time.png)

### Qualité des détections

![Qualite](results/figures/05_detection_quality.png)

## Limites

- Sensibilité aux conditions d'éclairage.
- Difficultés avec les arrière-plans complexes.
- Risque de sélectionner une zone interne du document.
- Difficultés lorsque les coins sont hors du cadre.
- Perte possible de détails lors de la binarisation.
- Deux détections géométriques insuffisantes sur 30 images.
- Évaluation limitée à trois vidéos SmartDoc.

Le mode manuel permet de corriger les erreurs de
sélection automatique lorsque le document entier
est visible dans l'image.

## Perspectives d'amélioration

- Déplacement interactif des coins à la souris.
- Exportation au format PDF.
- Reconnaissance optique de caractères (OCR).
- Détection par Deep Learning.
- Numérisation de plusieurs pages.
- Application mobile.

## Conclusion

SmartDoc Scanner démontre l'efficacité des méthodes
classiques de vision par ordinateur pour la correction
de perspective des documents, sans entraînement de
réseau de neurones ni utilisation obligatoire d'un GPU.

## Contexte académique

EMSI - Projet de vision par ordinateur

Sujet 11 : Document Perspective Correction
