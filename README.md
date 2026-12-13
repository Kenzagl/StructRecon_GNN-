### Structural Reconstruction using Graph Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/13JvfKut1nCptOnkc9IHEkHpaNx9-it6O?usp=sharing)

[View Notebook on GitHub](https://github.com/Kenzagl/StructRecon_GNN-/blob/main/StructRecon_GNN.ipynb)

## Scientific Paper

The scientific article describing the StructRecon-GNN architecture, experimental methodology, ablation study and comparative results is available on Overleaf.

[Read the Scientific Paper on Overleaf](https://www.overleaf.com/project/6b1ee53bbd79bd8daa8838da/share#b1fce11604b7136bb9d36a3000a37e52e408e4f1c709208c)
## 12. Structure du dépôt
L'organisation du projet est conçue pour séparer les données, les configurations, les historiques d'entraînement, les résultats et les visualisations.

```text
StructRecon-GNN/
│

# StructRecon-GNN
Reconstruction d'IRM cérébrales sous-échantillonnées par cGAN, GraphSAGE et cohérence k-space

<p align="center">
  <strong>Deep Learning · Medical Image Reconstruction · Graph Neural Networks · MRI</strong>
</p>

## 1. Présentation du projet
StructRecon-GNN est un projet de recherche consacré à la reconstruction d'images d'imagerie par résonance magnétique (IRM) cérébrales 2D sous-échantillonnées à partir de données acquises dans le domaine fréquentiel (k-space).
L'objectif principal est d'étudier l'apport des contraintes structurelles basées sur les graphes et des contraintes physiques de cohérence fréquentielle dans un système de reconstruction antagoniste conditionnel (Conditional Generative Adversarial Network – cGAN).
Le projet repose sur une architecture combinant :
- Un générateur basé sur un U-Net résiduel.
- Un module de traitement spatial GraphSAGE intégré au goulot du générateur.
- Une couche de cohérence physique dans le domaine de Fourier (k-space Data Consistency).
- Un discriminateur conditionnel de type PatchGAN.
- Une fonction d'entraînement adversariale de type LSGAN (Least Squares GAN).

Les expériences sont réalisées sur des coupes IRM cérébrales T2 issues du dataset IXI, avec deux facteurs d'accélération :
- **R = 4** : sous-échantillonnage par un facteur de quatre.
- **R = 8** : sous-échantillonnage par un facteur de huit.

Les images utilisées pour l'apprentissage et l'évaluation sont de taille 256 × 256 pixels.
Le projet adopte une démarche expérimentale fondée sur une étude d'ablation afin de mesurer séparément la contribution du module GraphSAGE et celle de la couche de cohérence k-space.

## 2. Problématique scientifique
L'acquisition d'une IRM nécessite généralement un temps relativement important. Le sous-échantillonnage du domaine fréquentiel permet de réduire ce temps d'acquisition, mais entraîne une perte d'informations et l'apparition d'artefacts dans les images reconstruites.
La reconstruction consiste à retrouver une image anatomique de qualité à partir d'un nombre limité de mesures fréquentielles.
Une reconstruction classique par remplissage des fréquences manquantes avec des zéros (Zero-Filled Reconstruction) produit une image de référence initiale, mais présente des artefacts et une dégradation de la qualité structurelle.
Les réseaux de neurones convolutifs permettent d'apprendre les structures spatiales des images, tandis que les réseaux de neurones sur graphes peuvent faciliter la propagation de l'information entre différentes régions spatiales.
Cependant, une reconstruction purement apprise ne garantit pas nécessairement le respect exact des données effectivement acquises.

La question de recherche est donc la suivante :
**Dans quelle mesure l'intégration d'un module GraphSAGE et d'une couche de cohérence physique dans l'espace k-space améliore-t-elle la qualité de reconstruction des IRM cérébrales sous-échantillonnées ?**

Pour répondre à cette question, quatre variantes architecturales sont comparées dans des conditions expérimentales communes.

## 3. Objectifs du projet
### Objectif général
Développer et évaluer un pipeline de reconstruction d'IRM cérébrales sous-échantillonnées combinant apprentissage profond, représentation par graphes et contraintes de cohérence dans le domaine fréquentiel.

### Objectifs spécifiques
1. Préparer et organiser le dataset IXI pour l'apprentissage et l'évaluation.
2. Construire des masques de sous-échantillonnage cartésien pour R = 4 et R = 8.
3. Implémenter une reconstruction initiale Zero-Filled.
4. Développer une architecture générative basée sur un U-Net résiduel.
5. Intégrer GraphSAGE dans le goulot spatial du générateur.
6. Ajouter une couche de cohérence des données dans le domaine k-space.
7. Comparer quatre configurations architecturales A, B, C et D.
8. Évaluer les reconstructions à l'aide de métriques quantitatives et structurelles.
9. Étudier la robustesse des résultats à travers plusieurs graines aléatoires.
10. Analyser la généralisation sur des masques de sous-échantillonnage non vus.

## 4. Dataset et préparation des données
### 4.1 Dataset IXI
Le projet utilise le dataset public IXI (Information eXtraction from Images), qui contient des images IRM cérébrales acquises auprès de différents sujets.
Les expériences utilisent les images de contraste T2.
Source du dataset :
https://brain-development.org/ixi-dataset/

### 4.2 Organisation des données
Le dataset préparé comprend :
- 578 fichiers NIfTI correspondant à 578 sujets distincts.
- Des volumes IRM T2 convertis en coupes 2D.
- Des images exportées au format PNG 8 bits.
- Une résolution de 256 × 256 pixels.

### 4.3 Prétraitement
Le pipeline de préparation comprend les opérations suivantes :
1. Chargement des volumes IRM NIfTI.
2. Extraction des coupes cérébrales 2D pertinentes.
3. Normalisation des intensités.
4. Redimensionnement des images à 256 × 256 pixels.
5. Conversion au format PNG 8 bits.
6. Organisation des données en ensembles d'entraînement, de validation et de test.

### 4.4 Séparation des données
Les 578 sujets sont répartis selon une stratégie :

| Ensemble | Proportion approximative | Nombre de sujets |
| :--- | :---: | :---: |
| Train | 70 % | 404 |
| Validation | 15 % | 87 |
| Test | 15 % | 87 |
| Total | 100 % | 578 |

La séparation est effectuée au niveau des sujets et non des images individuelles.
Cette précaution permet d'éviter qu'un même sujet apparaisse simultanément dans plusieurs ensembles et limite ainsi les risques de fuite de données (data leakage).

## 5. Principe de reconstruction IRM
### 5.1 Acquisition sous-échantillonnée
Soit :
- $x$ : image IRM de référence.
- $\mathcal{F}$ : transformée de Fourier 2D.
- $M$ : masque de sous-échantillonnage.
- $y$ : mesures acquises dans le domaine fréquentiel.

Le modèle d'acquisition est défini par :
$$y = M \odot \mathcal{F}(x)$$
où $\odot$ représente le produit élément par élément.

### 5.2 Reconstruction Zero-Filled
La reconstruction initiale est obtenue en appliquant la transformée de Fourier inverse aux mesures sous-échantillonnées :
$$x_0 = \mathcal{F}^{-1}(y)$$
Cette reconstruction sert de point de départ au générateur.

### 5.3 Facteurs d'accélération
Deux facteurs sont étudiés :
- **R = 4**.
- **R = 8**.

Les masques utilisés sont cartésiens et conservent les basses fréquences centrales avec :
$$\text{center\_frac} = 0.08$$
La conservation des basses fréquences permet de préserver une partie importante de l'information globale de l'image.

## 6. Architecture générale
L'architecture générale repose sur un générateur et un discriminateur conditionnel.

### 6.1 Générateur
Le générateur est construit autour d'un U-Net résiduel.
Il comprend trois parties principales :
- **Encodeur CNN**
  - Extraction des caractéristiques spatiales.
  - Réduction progressive de la résolution.
  - Apprentissage des représentations anatomiques.
- **Goulot spatial**
  Deux configurations sont étudiées :
  - Identité : passage direct des caractéristiques.
  - GraphSAGE : propagation de l'information sur un graphe spatial.
  La représentation au goulot possède une résolution de :
  $$16 \times 16 = 256 \text{ nœuds}$$
- **Décodeur CNN**
  - Reconstruction progressive de la résolution.
  - Fusion des caractéristiques avec les connexions de saut (skip connections).
  - Production de l'image reconstruite.

### 6.2 Module GraphSAGE
Le module GraphSAGE est intégré au goulot du générateur.
La carte de caractéristiques 16 × 16 est représentée sous forme d'un graphe spatial régulier.
Chaque nœud représente une position spatiale et est connecté à ses huit voisins spatiaux.
Le module utilise deux couches GraphSAGE successives :
$$H^{(1)} = \sigma\bigl(\operatorname{GraphSAGE}_1(H^{(0)}, A)\bigr)$$
$$H^{(2)} = \sigma\bigl(\operatorname{GraphSAGE}_2(H^{(1)}, A)\bigr)$$
Où :
- $H^{(0)}$ représente les caractéristiques initiales.
- $A$ représente la structure du graphe.
- $H^{(1)}$ et $H^{(2)}$ représentent les caractéristiques après propagation.
- $\sigma$ représente une fonction d'activation.

Ce mécanisme permet de prendre en compte les relations spatiales entre les différentes régions de la représentation latente.

### 6.3 Couche k-space Data Consistency
La couche Data Consistency impose le respect des mesures fréquentielles réellement acquises.
Soit $g$ la reconstruction produite par le générateur.
La combinaison fréquentielle est définie par :
$$k_{\text{comb}} = M \odot y + (1 - M) \odot \mathcal{F}(g)$$
La reconstruction finale est alors :
$$x_{\text{DC}} = \mathcal{F}^{-1}(k_{\text{comb}})$$
Cette opération permet :
- De conserver les fréquences effectivement mesurées.
- De remplacer les fréquences manquantes par les estimations du générateur.
- De garantir la cohérence des données dans le domaine fréquentiel.

### 6.4 Discriminateur PatchGAN
Le discriminateur utilise une architecture conditionnelle PatchGAN.
Il reçoit la reconstruction candidate et l'image conditionnelle correspondante.
Son rôle est de distinguer les reconstructions générées des images de référence en analysant des régions locales.
L'entraînement adversarial utilise une formulation LSGAN, basée sur une perte quadratique, afin de favoriser un apprentissage plus stable.

## 7. Les quatre modèles : étude d'ablation
Afin d'isoler l'effet de chaque composant, quatre configurations sont étudiées.

| Modèle | Générateur | GraphSAGE | Data Consistency |
| :--- | :--- | :--- | :--- |
| **A** | U-Net résiduel | Non | Non |
| **B** | U-Net résiduel | Oui, 2 couches | Non |
| **D** | U-Net résiduel | Non | Oui |
| **C** | U-Net résiduel | Oui, 2 couches | Oui |

Les quatre modèles utilisent le même discriminateur conditionnel PatchGAN et la même formulation adversariale LSGAN.

- **Modèle A : Baseline**
  Le modèle A constitue la configuration de référence. Il utilise :
  - Un U-Net résiduel.
  - Un goulot sans module GraphSAGE.
  - Aucun mécanisme Data Consistency.
  Il permet d'évaluer les performances de l'architecture convolutive de base.

- **Modèle B : U-Net + GraphSAGE**
  Le modèle B introduit le module GraphSAGE au niveau du goulot. Il permet d'étudier l'apport de la propagation des caractéristiques spatiales par graphe, sans ajouter de contrainte explicite de cohérence k-space.

- **Modèle D : U-Net + Data Consistency**
  Le modèle D conserve le goulot classique du modèle A et ajoute la couche Data Consistency. Il permet d'évaluer l'effet de la contrainte physique fréquentielle sans GraphSAGE.

- **Modèle C : U-Net + GraphSAGE + Data Consistency**
  Le modèle C combine les deux contributions :
  - Propagation spatiale par GraphSAGE.
  - Cohérence des données dans le domaine k-space.
  Il constitue la configuration complète proposée dans cette étude.

### Comparaisons expérimentales appariées
Les contrastes appariés évalués sont organisés de la manière suivante :

| Comparaison | Objectif scientifique |
| :--- | :--- |
| **B − A** | Mesurer l'effet de GraphSAGE sans Data Consistency. |
| **C − D** | Mesurer l'effet de GraphSAGE avec Data Consistency. |

Cette organisation permet d'isoler l'apport de GraphSAGE avec et sans cohérence fréquentielle *k-space*.

## 8. Protocole expérimental
### 8.1 Configuration d'entraînement
Les modèles sont entraînés séparément pour les facteurs d'accélération R = 4 et R = 8.
La configuration expérimentale prévoit :

| Paramètre | Configuration |
| :--- | :--- |
| Résolution des images | 256 × 256 |
| Architecture de base | U-Net résiduel |
| Module spatial | GraphSAGE × 2 |
| Nombre de voisins | 8 |
| Discriminateur | Conditional PatchGAN |
| Fonction adversariale | LSGAN |
| Facteurs d'accélération | R = 4 et R = 8 |
| Itérations prévues | 4500 |
| Graines aléatoires | 0 et 1 |
| Optimisation | Adam |

Les hyperparamètres détaillés sont définis dans les fichiers de configuration du projet.

### 8.2 Organisation des expériences
Chaque architecture est évaluée dans les deux conditions de sous-échantillonnage.
Les expériences sont également répétées avec deux graines aléatoires :
- Seed 0.
- Seed 1.
Cette procédure permet d'étudier la reproductibilité des performances.

### 8.3 Validation
Pendant l'entraînement, les performances sur l'ensemble de validation sont suivies à l'aide de :
- PSNR.
- SSIM.
- Pertes du générateur et du discriminateur (`loss_G`, `loss_D`).
Les historiques sont enregistrés afin de visualiser l'évolution des performances et d'identifier les meilleurs checkpoints.

### 8.4 Évaluation finale
Les modèles sont évalués sur l'ensemble de test indépendant.
La comparaison inclut :
- La reconstruction Zero-Filled.
- Les modèles A, B, C et D.
- Les facteurs R = 4 et R = 8.
- Les graines expérimentales (`seed=0` et `seed=1`).

## 9. Métriques d'évaluation
Plusieurs métriques complémentaires sont utilisées pour mesurer la qualité des reconstructions.

### 9.1 PSNR – Peak Signal-to-Noise Ratio
Le PSNR mesure la qualité de reconstruction en fonction de l'erreur quadratique moyenne.
$$\text{PSNR} = 10\log_{10}\left(\frac{\text{MAX}^2}{\text{MSE}}\right)$$
Une valeur élevée indique généralement une meilleure reconstruction.
Objectif : maximiser ($\uparrow$).

### 9.2 SSIM – Structural Similarity Index
Le SSIM mesure la similarité structurelle entre l'image reconstruite et l'image de référence.
Il prend notamment en compte :
- La luminance.
- Le contraste.
- La structure.
Une valeur proche de 1 indique une forte similarité structurelle.
Objectif : maximiser ($\uparrow$).

### 9.3 NMSE – Normalized Mean Squared Error
Le NMSE mesure l'erreur quadratique normalisée entre la reconstruction et l'image de référence.
$$\text{NMSE} = \frac{\Vert{}x - \hat{x}\Vert{}_2^2}{\Vert{}x\Vert{}_2^2}$$
Une valeur faible indique une meilleure fidélité de reconstruction.
Objectif : minimiser ($\downarrow$).

### 9.4 Erreur k-space
Cette métrique mesure l'écart entre les données fréquentielles acquises et celles correspondant à la reconstruction.
Elle permet d'évaluer la fidélité fréquentielle du résultat.
Objectif : minimiser ($\downarrow$).

### 9.5 Dice proxy Multi-Otsu
Une mesure de type Dice est utilisée pour évaluer la préservation des contrastes et des structures tissulaires.
Le traitement repose sur :
- Un seuillage Multi-Otsu.
- Une séparation en trois classes d'intensité.
- Une comparaison des régions segmentées entre l'image reconstruite et la référence.
Cette mesure constitue un indicateur indirect de préservation des structures et ne remplace pas une segmentation anatomique médicale de référence.
Objectif : maximiser ($\uparrow$).

## 10. Validation statistique et robustesse
Une comparaison rigoureuse nécessite de vérifier que les améliorations observées ne dépendent pas uniquement d'un choix particulier de sujets ou d'une initialisation aléatoire.

### 10.1 Comparaison appariée
Les différences de performances sont calculées sur les mêmes sujets de test.
Cette stratégie permet de comparer les modèles dans des conditions équivalentes.

### 10.2 Bootstrap
Des intervalles de confiance à 95 % sont calculés par bootstrap.
Le protocole prévoit 1000 rééchantillonnages afin d'estimer l'incertitude associée aux différences de performances.

### 10.3 Test de Wilcoxon
Le test non paramétrique des rangs signés de Wilcoxon est utilisé pour étudier les différences entre les modèles sur des observations appariées.
Il permet de compléter l'analyse descriptive par une évaluation statistique des écarts observés.

### 10.4 Reproductibilité
Les résultats sont comparés entre :
- Seed 0.
- Seed 1.
Cette expérience permet d'évaluer la stabilité des performances selon l'initialisation aléatoire.

### 10.5 Généralisation sur des masques non vus
Des masques de sous-échantillonnage supplémentaires sont utilisés pour étudier la généralisation :
- `mask_seed = 101`.
- `mask_seed = 202`.
L'objectif est de vérifier si les modèles conservent leurs performances sur des configurations de sous-échantillonnage différentes de celles utilisées pendant l'entraînement.

## 11. Résultats et visualisations
Les résultats sont organisés en plusieurs catégories.

### 11.1 Courbes d'entraînement
Les historiques permettent de suivre :
- L'évolution du PSNR de validation (`val_psnr`).
- L'évolution du SSIM de validation (`val_ssim`).
- L'évolution des pertes du générateur et du discriminateur (`loss_G`, `loss_D`).
- La progression des performances au fil des itérations.

### 11.2 Comparaisons qualitatives
Les reconstructions sont comparées visuellement entre :
- Image de référence.
- Image Zero-Filled.
- Modèle A.
- Modèle B.
- Modèle D.
- Modèle C.
Les comparaisons sont effectuées pour R = 4 et R = 8.

### 11.3 Cartes d'erreur
Des cartes d'erreur sont générées afin de visualiser les différences entre les reconstructions et les images de référence (erreur absolue et différence signée).
Elles permettent de localiser les régions présentant les écarts de reconstruction.

### 11.4 Comparaison quantitative
Les résultats sont synthétisés dans des tableaux et des graphiques comparatifs contenant les métriques :
- PSNR.
- SSIM.
- NMSE.
- Erreur k-space.
- Dice proxy Multi-Otsu.
Les résultats sont présentés séparément pour les deux facteurs d'accélération.

### 11.5 Figures du projet
- Architecture du générateur et du discriminateur (modèles A, B, C, D)
- Module GraphSAGE (grille 16×16, voisinage à 8 voisins)
- Comparaison qualitative et cartes d'erreur pour R = 4
- Comparaison qualitative et cartes d'erreur pour R = 8
- Segmentation Multi-Otsu (3 classes)

## 12. Structure du dépôt
L'organisation du projet est conçue pour séparer les données, les configurations, les historiques d'entraînement, les résultats et les visualisations.

```text
StructRecon-GNN/
│
├── configuration/
├── dataset/
│   ├── train/
│   ├── val/
│   └── test/
├── logs/
├── resultats/
│   ├── comparaison/
│   ├── erreur map/
│   ├── graphs/
│   ├── metrics/
│   ├── Model A/
│   ├── Model B/
│   ├── Model C/
│   ├── Model D/
│   └── reconstructions/
├── .gitignore
├── config.yaml
├── README.md
└── requirements.txt
