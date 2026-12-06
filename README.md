# Computer Vision pour la lecture automatique de factures

Projet de fin d'études, Ingé3 IA, ESME Sudria (2026-2027)

Maëlys Bouazza et Marie-Noëlle Anton-Geoffry, encadrées par Wajd Meskini

## Le projet

À partir de la photo d'un reçu, retrouver automatiquement son montant total. Les sections 1 à 4 mettent en place une chaîne classique: OpenCV isole et redresse le reçu, Tesseract lit le texte, puis une règle choisit le total. Les sections suivantes compareront cette chaîne à des modèles vision-langage (VLM), sur les mêmes reçus et avec la même mesure.

## Contenu du dépôt

- `01_installation_environnement.ipynb`: section 1, environnement conda, bibliothèques et installation de Tesseract.

- `02_traitement_image.ipynb`: section 2, détection du contour du reçu, correction de la perspective et passage en noir et blanc, mis au point sur `sample.jpg`.

- `03_extraction_texte.ipynb`: section 3, lecture du texte par Tesseract et extraction du total.

- `04_application_jeu_donnees.ipynb`: section 4, application de la chaîne à un jeu de reçus et mesure de l'exactitude du total.

- `imgutils.py`: fonctions fournies avec l'énoncé (redimensionnement, contour, perspective, seuillage).

- `sample.jpg`: reçu de mise au point des sections 2 et 3.

- `data.zip`: les 53 photos de reçus fournies, décompressées dans `data/` par le notebook 02.

- `etiquettes.csv`: les 30 reçus SROIE étiquetés (marchand, date, devise, total) qui servent de vérité terrain.

- `resultats/`: image produite par le notebook 02 et résultats de la section 4 au format CSV.

## Installation

```
conda create -n receipt-ocr python=3.12 -y
conda activate receipt-ocr
pip install -r requirements.txt
```

Tesseract s'installe à part: avec Homebrew sur Mac (`brew install tesseract`), avec l'installateur UB Mannheim sur Windows. Sur Windows, les notebooks indiquent eux-mêmes le chemin `C:\Program Files\Tesseract-OCR\tesseract.exe`.

Les résultats des notebooks 02 à 04 ont été obtenus sur un seul ordinateur, avec Python 3.12, Tesseract 5.4.1 et OpenCV 5.0.0. Une autre version de Tesseract peut lire le texte un peu différemment, et donc changer les chiffres.

## Données

Les photos de `data.zip` n'ont pas d'étiquettes. Pour mesurer l'exactitude, le notebook 04 utilise 30 reçus tirés au hasard (graine 42) dans la partie test de SROIE (ICDAR 2019), le jeu public indiqué par l'énoncé. Le dossier `data/` n'est pas versionné: pour relancer le notebook 04, il faut placer SROIE dans `data/sroie/SROIE2019/test/`, avec ses sous-dossiers `img/` et `entities/`.

## Exécution

Lancer les notebooks dans l'ordre, de 01 à 04. Le notebook 03 relit l'image enregistrée par le notebook 02 (`resultats/sample_bw.png`), et le notebook 04 vérifie qu'il retrouve exactement les résultats des notebooks 02 et 03.

## Premiers résultats (mi-parcours)

- Sur 41 photos du sujet, la chaîne de l'énoncé ne trouve un montant que pour 1 reçu: sur ces photos cadrées serrées, le contour retenu n'est presque jamais le bord du reçu. En lisant l'image entière quand le contour n'est pas plausible, 34 reçus donnent un montant.

- Sur les 30 reçus SROIE, le total est juste à 0,01 près pour 10 reçus, soit 33,3 %. Parmi les 20 erreurs, 7 viennent de la règle du plus grand montant (le bon total avait été lu), 9 de la lecture et 4 reçus ne donnent aucun montant.

## Démo (soutenance de mi-parcours)

Le dossier `demo/` contient une interface Streamlit qui montre les limites des solutions existantes, puis notre chaîne en direct sur nos reçus. Depuis la racine du projet:

```
streamlit run demo/app.py
```

- `app.py`: l'interface;
- `chaine.py`: la chaîne du notebook 04, reprise telle quelle;
- `donut_sroie.py`: Donut utilisé sans réentraînement sur les 30 reçus SROIE, lancé une seule fois. Il demande `pip install torch transformers sentencepiece protobuf`, et ses réponses sont enregistrées dans `resultats_donut.json`, que l'interface relit.

