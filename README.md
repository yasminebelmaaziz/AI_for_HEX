# Projet Hex – INF8175 (A2025)

Agent intelligent pour le jeu de **Hex** (plateau 14×14), développé dans le cadre du cours INF8175 (Intelligence artificielle) à Polytechnique Montréal. Le projet repose sur le framework [`seahorse`](https://pypi.org/project/seahorse/) fourni par le cours.

- Énoncé : [`Projet_Hex_A2025.pdf`](Projet_Hex_A2025.pdf)
- Rapport : [`Report_Project.pdf`](Report_Project.pdf) (conception, évolution V1 → V6, résultats)

**Équipe** : Yasmine Belmaaziz et Simon Machraoui (équipe Challonge : *Mégalodon de l'Atlantide*).

## Règles du jeu

- Le premier joueur joue les pions **rouges (R)** et doit relier le **haut** et le **bas** du plateau.
- Le second joueur joue les pions **bleus (B)** et doit relier la **gauche** et la **droite**.
- À chaque tour, un joueur pose un pion de sa couleur sur une case vide. Il n'y a pas de match nul.
- Temps limite par joueur : 15 minutes pour toute la partie.

## Structure du dépôt

```
.
├── final_player.py           # ⭐ Agent final (V6, "DeepHexMaster") – version rendue
├── Report_Project.pdf        # Rapport du projet
├── Projet_Hex_A2025.pdf      # Énoncé du projet
└── Hex/
    ├── my_player.py          # Version antérieure de l'agent (minimax + heuristique d'adjacence/bridges)
    ├── master3.py            # Variante intermédiaire de l'agent (cost scaling, BFS strict, défense de ponts)
    ├── main_hex.py           # Point d'entrée pour lancer les parties
    ├── player_hex.py         # Classe de base des joueurs (fournie)
    ├── game_state_hex.py     # État de jeu (fourni)
    ├── board_hex.py          # Plateau et voisinage hexagonal (fourni)
    ├── master_hex.py         # Maître de jeu (fourni)
    ├── random_player_hex.py  # Agent aléatoire (fourni)
    ├── greedy_player_hex.py  # Agent glouton (fourni)
    ├── GUI/                  # Interface graphique web
    └── requirements.txt
```

> `final_player.py` importe `player_hex` : pour le lancer, il doit se trouver dans le dossier `Hex/` (copie, ou chemin relatif depuis `Hex/`, voir ci-dessous).

## Installation

Python **3.11** est requis.

```bash
cd Hex
python -m venv venv
# Windows : venv\Scripts\activate      Linux/macOS : source venv/bin/activate
pip install -r requirements.txt
```

## Utilisation

Toutes les commandes se lancent depuis le dossier `Hex/`. Copier d'abord l'agent final :

```bash
cp ../final_player.py ./final_player.py     # Windows : copy ..\final_player.py .
```

| Mode | Commande |
|------|----------|
| Humain vs humain | `python main_hex.py -t human_vs_human` |
| Humain vs notre agent | `python main_hex.py -t human_vs_computer final_player.py` |
| Notre agent vs agent aléatoire | `python main_hex.py -t local final_player.py random_player_hex.py` |
| Notre agent vs agent glouton | `python main_hex.py -t local final_player.py greedy_player_hex.py` |
| Ancienne version vs version finale | `python main_hex.py -t local my_player.py final_player.py` |
| Héberger une partie réseau | `python main_hex.py -t host_game -a <ip> final_player.py` |
| Rejoindre une partie réseau | `python main_hex.py -t connect -a <ip> final_player.py` |

Options utiles : `-g` (mode sans interface), `-r` (enregistrer les états en JSON), `-p <port>` (port, 16001 par défaut), `-l DEBUG|INFO` (niveau de logs).

## Approche de l'agent final (V6)

L'agent combine une **architecture en couches** (réflexes tactiques puis recherche profonde) et une **heuristique de connectivité** :

**Décision à chaque tour** (ordre strict) :
1. **Victoire immédiate** : un BFS strict (connexions réelles seulement) joue le coup gagnant s'il existe.
2. **Blocage forcé** : si l'adversaire gagne au prochain coup, on le bloque.
3. **Ouverture** : centre en premier joueur, coup « anti-centre » codé en dur en second joueur.
4. **Bridge Rescue** : si l'adversaire s'introduit dans un pont, on joue immédiatement l'autre case pour le conserver.
5. **Recherche profonde** : Negamax + alpha-bêta avec approfondissement itératif.

**Évaluation (two-distance avec Dijkstra pondéré)** :

| Type de case | Coût |
|---|---|
| Pion à soi (connexion solide) | 0 |
| Pont virtuel (2 cases libres communes) | 10 |
| Case vide | 1000 |
| Pion adverse | infranchissable |

Le différentiel pont/vide pousse l'agent à progresser vite via des ponts, puis à les consolider quand la menace adverse augmente. Le mode bascule entre « Constructeur » (son propre chemin) et « Saboteur » (blocage) selon l'avance de l'adversaire.

**Optimisations de la recherche** :
- Table de transposition avec hachage d'état
- Killer heuristic et move ordering dynamique (historique + centralité)
- Génération de coups restreinte aux cases pertinentes
- Pré-calcul statique du voisinage et des ponts au premier coup
- Gestion dynamique du temps : budget par coup (2 à 25 s) calculé sur le temps restant, avec plus de temps en milieu de partie

**Statistiques** : des sections `# --- sauvegarde ---` enregistrent temps par coup, nœuds explorés et facteur de branchement (sans effet sur la stratégie). L'écriture JSON est commentée dans la version finale (`record_stats`).

## Évolution des versions et résultats

| Version | Idée principale | Victoires | Temps moyen / coup |
|---|---|---|---|
| V1 | Minimax d = 3, BFS 0-1 | 32 % | 1,89 s |
| V2 | Coups limités au voisinage + Dijkstra | 77 % | 0,12 s |
| V3 | Cartes d'influence | 50 % | 6,28 s |
| V4 | Heuristique plus poussée | 7 % | 29,29 s |
| V5 | Negamax + IDDFS + table de transposition + two-distance | 92 % | 13,64 s |
| **V6** | Cost scaling, BFS strict, Bridge Rescue, killer moves, hybridation | **100 %** | 9,52 s |

Protocole : 10 parties par duel (5 par couleur) contre chacune des autres versions et les agents fournis. Détails et analyses dans le rapport.

## Dépendances

`aiohttp`, `colorama`, `loguru`, `seahorse`, `numpy` (voir `Hex/requirements.txt`).
