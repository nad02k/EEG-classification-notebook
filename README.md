# 🧠 Projet EEG — Classification d'Imagerie Motrice par BCI

> Projet académique ING4 Data Science — Pipeline complet de traitement,
> augmentation et classification de signaux EEG pour interface cerveau-machine (BCI)

---

## 📋 Description

Ce projet implémente un pipeline end-to-end de traitement de signaux EEG
pour la classification d'imagerie motrice (main gauche vs main droite)
à partir du dataset PhysioNet EEG Motor Movement/Imagery.

Il couvre l'intégralité du cycle de vie d'un projet BCI :
acquisition → prétraitement → visualisation → augmentation → classification.
---

## 📦 Dépendances

```bash
pip install mne numpy scipy pandas matplotlib seaborn scikit-learn torch torchvision
```

| Package | Version testée | Usage |
|---|---|---|
| mne | ≥ 1.6 | Chargement EEG, preprocessing, CSP |
| numpy | ≥ 1.24 | Calculs matriciels |
| scipy | ≥ 1.11 | Welch PSD, cohérence |
| scikit-learn | ≥ 1.3 | SVM, LDA, cross-validation |
| torch | ≥ 2.0 | VAE et GAN |
| matplotlib / seaborn | ≥ 3.7 | Visualisations |
| pandas | ≥ 2.0 | Tableaux comparatifs |

---

## 🚀 Lancement

```bash
# 1. Cloner le projet
git clone https://github.com/username/projet-eeg-bci.git
cd projet-eeg-bci

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Ouvrir le notebook
jupyter notebook notebook/projet_EEG_S01_S05.ipynb
```

Les données EEG sont téléchargées automatiquement via `mne.datasets.eegbci`
au premier lancement — aucun téléchargement manuel requis.

---

## 📖 Contenu du notebook

### S01 — Prise en main des données EEG
- Chargement du dataset PhysioNet (sujets 1–3, runs moteurs 4/8/12)
- Exploration des métadonnées : fréquence d'échantillonnage, canaux, annotations
- Visualisation du signal brut sur 10 secondes
- Topographie 2D du casque EEG et tableau des annotations

### S02 — Prétraitement
- Filtre passe-bande 1–40 Hz (FIR Firwin)
- Filtre notch 50 Hz (suppression bruit secteur)
- Re-référencement average
- ICA 20 composantes — exclusion des artefacts oculaires (EOG)
- Epoching Left Hand / Right Hand (−200 ms → +800 ms)
- Comparaison PSD avant/après ICA

### S03 — Visualisation avancée
- Topomaps par bande fréquentielle (delta, theta, alpha, beta, gamma)
- Time-Frequency Representation (TFR Morlet)
- ERD/ERS beta sur C3 et C4
- ERPs sur C3/Cz/C4 avec intervalle de confiance
- Butterfly plot multicanal

### S04 — Augmentation de données
- **Augmentations classiques :** bruit gaussien, amplitude scaling, mixup, time shift
- **VAE conditionnel multi-canal (cVAE) :** génère des epochs (3 canaux × T) pour LH et RH
- **GAN conditionnel multi-canal (cGAN / WGAN-GP) :** génère des epochs réalistes par classe
- Visualisation superposition réel vs synthétique
- Analyse t-SNE : séparabilité des distributions
- Discussion plausibilité physiologique

### S05 — Classification & pipeline final
- **Feature engineering :** FEATURE_FUNCS appliquées sur C3/Cz/C4
- **Pipeline CSP + LDA** via `mne.decoding` — standard de facto BCI motrice
- **SVM (RBF, linéaire) et LDA** sur features extraites
- **Cross-validation 5-fold anti data-leakage :** les epochs augmentées restent dans le même fold que leur source
- Tableau comparatif : Originales vs Aug classiques vs cVAE vs cGAN
- Matrice de confusion + courbe ROC (`RocCurveDisplay`)
- Discussion : l'augmentation améliore-t-elle la classification ?

---

## 📊 Résultats

| Source | Meilleur classifieur | AUC-ROC |
|---|---|---|
| Originales | SVM (RBF) | — |
| Orig + Mixup | SVM (RBF) | — |
| Orig + cVAE | SVM (RBF) | — |
| Orig + cGAN | SVM (RBF) | — |
| CSP + LDA (64ch) | — | — |

> Les valeurs exactes dépendent du sujet et de la graine aléatoire.
> Exécuter le notebook pour obtenir les résultats complets.

---

## 🧠 Architecture des modèles génératifs

### cVAE — Variational Autoencoder conditionnel
Entrée : (B, 3, T) + label classe

↓ Encoder (Conv1D × 3 + class embedding)

Espace latent : z ∈ R^32  (μ, σ²)

↓ Decoder (ConvTranspose1D × 3 + class embedding)

Sortie : (B, 3, T)

Loss : MSE reconstruction + β × KL divergence

### cGAN — WGAN-GP conditionnel

Générateur  : z ∈ R^32 + class embedding → (B, 3, T)

Discriminateur : (B, 3, T) + class embedding → score réel

Loss : Wasserstein + gradient penalty (λ=10)

N_critic : 5 steps D pour 1 step G

---

## ⚙️ Paramètres clés

| Paramètre | Valeur |
|---|---|
| Sujets | 1, 2, 3 |
| Sujet démo | 1 |
| Runs moteurs | 4, 8, 12 (Left/Right Hand) |
| Fréquence d'échantillonnage | 160 Hz |
| Canaux moteurs | C3, Cz, C4 |
| Epoch window | −200 ms → +800 ms |
| Filtre | 1–40 Hz |
| Latent dim (VAE/GAN) | 32 |
| Epochs VAE | 300 |
| Epochs GAN | 400 |
| N synthetic/classe | 50 |
| CV folds | 5 |

---

## 📌 Points techniques importants

**Anti data-leakage en cross-validation**
Les epochs augmentées sont attachées à leur epoch source via `idx_source`.
Lors de la CV, une epoch augmentée ne peut jamais se retrouver dans le fold
de test si son epoch source est dans le fold d'entraînement.

**cVAE et cGAN multi-canal**
Les modèles génératifs sont entraînés sur les 3 canaux moteurs simultanément
et conditionnés sur la classe (LH/RH). Cela garantit un feature vector
cohérent et comparable aux données originales — sans simulation artificielle.

**CSP vs features manuelles**
Le CSP exploite les 64 canaux pour trouver les filtres spatiaux optimaux.
Les features FEATURE_FUNCS sont extraites uniquement sur C3/Cz/C4 —
plus interprétables cliniquement mais moins exhaustives spatialement.

---

## 👥 Auteurs

- **Nadine Snoussi** Etudiante en cycle ingenieur en informatique spécialité IA et Data Science 

---

## 📚 Références

- Schalk, G. et al. (2004). BCI2000: A General-Purpose Brain-Computer Interface System. *IEEE Transactions on Biomedical Engineering*.
- PhysioNet EEG Motor Movement/Imagery Dataset — https://physionet.org/content/eegmmidb/
- MNE-Python — https://mne.tools
- Blankertz, B. et al. (2008). Optimizing Spatial Filters for Robust EEG Single-Trial Analysis. *IEEE Signal Processing Magazine*.
