# llm_mixer

## Projet

L'objectif du projet est de modifier les réponses d'un LLM. Grâce à des curseurs, l'utilisateur doit pouvoir régler le ton du LLM (humoristique, sarcastique, etc.). L'idéal serait d'ajouter des « personnalités » au LLM, à partir d'extraits de discussions.

À terme, une interface graphique proposera, à gauche, des curseurs pour choisir le ton et des boutons pour choisir la personnalité et, à droite, la conversation avec le LLM.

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

Pour l'instant, le projet contient un notebook qui envoie un prompt à Qwen2.5-1.5B-Instruct et affiche sa réponse.

1. Ouvrir `notebooks/01_generate_text.ipynb`, par exemple dans VS Code avec les extensions Python et Jupyter.
2. Choisir l'environnement `.venv` comme kernel.
3. Exécuter la cellule : la réponse de Qwen s'affiche en dessous.

Le premier lancement télécharge le modèle (environ 3 Go). Pour poser une autre question, modifier la variable `prompt`.

## Structure

```text
llm_mixer/
├── notebooks/
│   └── 01_generate_text.ipynb    fait répondre Qwen à un prompt
├── .gitignore                    fichiers ignorés par git
├── README.md                     présentation du projet
└── requirements.txt              dépendances Python
```

## Avancement

### Jalon 1 : un premier ton

- [x] Qwen répond à un prompt dans un notebook
- [ ] 50 paires de phrases neutre/sarcastique sont écrites
- [ ] Le vecteur « sarcasme » est calculé
- [ ] Le ton change visiblement sur 5 prompts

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
