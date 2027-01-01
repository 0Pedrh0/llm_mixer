# llm_mixer

## Projet

L'objectif du projet est de modifier les réponses d'un LLM. Grâce à des curseurs, l'utilisateur doit pouvoir régler le ton du LLM (humoristique, sarcastique, etc.). L'idéal serait d'ajouter des « personnalités » au LLM, à partir d'extraits de discussions.

À terme, une interface graphique proposera, à gauche, des curseurs pour choisir le ton et des boutons pour choisir la personnalité et, à droite, la conversation avec le LLM.

## Comment ça marche

Un LLM transforme chaque mot en vecteurs de nombres, les activations, qui passent de couche en couche. Le projet modifie ces activations pendant que le modèle écrit : le prompt reste le même et le modèle n'est pas réentraîné.

1. **Écrire des réponses.** Qwen3-4B répond aux mêmes questions sur un ton neutre, puis sarcastique.
2. **Calculer le vecteur du ton.** Le modèle relit ces réponses. Le vecteur « sarcasme » est la moyenne des activations des réponses sarcastiques, moins celle des réponses neutres.
3. **Ajouter le vecteur.** Pendant la génération, `coefficient × vecteur` est ajouté à la sortie d'une couche. Le coefficient est le curseur : à 0, la réponse est celle d'origine.

Exemple à la couche 16, avec la question « Que penses-tu des réunions de trois heures ? » :

| Coefficient | Réponse (extrait) |
|---|---|
| 0 | « Les réunions de trois heures peuvent être efficaces si elles sont bien structurées […] » |
| 2,5 | « C'est comme un repas où tout le monde est là, mais personne n'a faim. » |
| 3 | « C'est comme un film de Bresson, mais avec des gens qui se parlent. » |

Limites actuelles : aux coefficients élevés, le français devient parfois bancal et le contenu peut être déformé. Le réglage n'a été essayé que sur 5 questions.

## Installation

Prérequis : Git et Python 3.11. Les commandes sont données pour Windows PowerShell.

1. Cloner le dépôt et entrer dans son dossier :

   ```powershell
   git clone https://github.com/0Pedrh0/llm_mixer.git
   cd llm_mixer
   ```

2. Créer un environnement virtuel et l'activer :

   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```

3. Installer les dépendances :

   ```powershell
   pip install -r requirements.txt
   ```

## Utilisation

### Essayer le curseur « sarcasme » (Google Colab)

Qwen3-4B pèse environ 8 Go et a besoin d'un GPU. Aucune installation n'est nécessaire sur Colab.

1. Ouvrir [le notebook 06 dans Colab](https://colab.research.google.com/github/0Pedrh0/llm_mixer/blob/main/notebooks/06_response_vector.ipynb).
2. Choisir un GPU T4 dans « Exécution », puis « Modifier le type d'exécution ».
3. Exécuter toutes les cellules : les réponses s'affichent pour chaque coefficient.

Pour essayer autre chose, modifier `questions` et `settings` (couche, coefficient) dans la dernière cellule de code.

### Faire répondre Qwen sur son ordinateur

Le notebook 01 utilise un modèle plus petit, Qwen2.5-1.5B-Instruct (environ 3 Go), et fonctionne sans GPU.

1. Suivre l'installation ci-dessus.
2. Ouvrir `notebooks/01_generate_text.ipynb`, par exemple dans VS Code avec les extensions Python et Jupyter.
3. Choisir l'environnement `.venv` comme kernel, puis exécuter la cellule.

Pour poser une autre question, modifier la variable `prompt`.

## Structure

```text
llm_mixer/
├── data/
│   ├── sarcasm_pairs.csv                  50 paires de phrases neutre/sarcastique
│   ├── questions.csv                      51 questions posées à Qwen3-4B
│   ├── sarcasm_responses_raw.csv          ses réponses brutes, neutres et sarcastiques
│   └── qwen_answers.csv                   les 41 paires de réponses gardées et nettoyées
├── notebooks/
│   ├── 01_generate_text.ipynb             fait répondre Qwen à un prompt
│   ├── 02_explore_embeddings.ipynb        explore les vecteurs des mots, couche par couche
│   ├── 03_compute_sarcasm_vector.ipynb    calcule un vecteur à partir des 50 paires
│   ├── 04_apply_sarcasm.ipynb             ajoute ce vecteur au modèle
│   ├── 05_rectify_sarcasm.ipynb           compare l'effet selon la couche
│   └── 06_response_vector.ipynb           calcule et essaie le vecteur tiré des réponses
├── vectors/
│   ├── sarcasm_vector.npy                 notebook 03, Qwen2.5-1.5B, une seule couche
│   ├── sarcasm_matrix.npy                 notebook 05, Qwen2.5-1.5B, toutes les couches
│   └── sarcasm_matrix_qwen3.npy           notebook 06, Qwen3-4B, toutes les couches
├── .gitignore                             fichiers ignorés par git
├── README.md                              présentation du projet
└── requirements.txt                       dépendances Python
```

Les notebooks 01 à 05 utilisent Qwen2.5-1.5B-Instruct. Leurs vecteurs donnaient un ton lyrique plutôt que sarcastique, d'où le changement de modèle et de méthode dans le notebook 06. Un vecteur ne fonctionne qu'avec le modèle qui a servi à le calculer.

## Avancement

### Jalon 1 : un premier ton

- [x] Qwen répond à un prompt dans un notebook
- [x] 50 paires de phrases neutre/sarcastique sont écrites
- [x] Le vecteur « sarcasme » est calculé
- [x] Le ton change visiblement sur 5 prompts

### Jalon 2 : plusieurs tons réglables

- [ ] Le code du notebook est devenu un module Python testé
- [ ] Trois tons sont disponibles : sarcasme, humour et joie
- [ ] L'intensité de chaque ton est réglable, et 0 redonne la réponse d'origine
- [ ] Plusieurs tons peuvent être combinés

### Jalon 3 : curseurs et mesures

- [ ] Une interface locale propose un curseur par ton
- [ ] La réponse d'origine s'affiche à côté de la réponse modifiée
- [ ] L'effet est mesuré et comparé à un simple prompt et à un vecteur aléatoire

### Jalon 4 : livraison

- [ ] Le projet s'installe et se relance depuis zéro
- [ ] La démo est en ligne, ou une vidéo est publiée
- [ ] Les résultats et les limites sont présentés

### Jalon 5 : personnalités (exploration)

- [ ] Une personnalité est extraite à partir d'extraits de discussions
- [ ] Elle est comparée à un mélange de tons existants
