from __future__ import annotations

import math
import heapq
from typing import Dict, Generator, Iterable, List, Optional, Tuple
from seahorse.game.light_action import LightAction
from seahorse.game.game_layout.board import Board, Piece
from collections import deque


from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.game_state import GameState
from game_state_hex import GameStateHex
from seahorse.utils.custom_exceptions import MethodNotImplementedError


INF = 10**9         # Valeur "infinie" utilisée pour les coûts bloqués



class MyPlayer(PlayerHex):
    """
    Player class for Hex game

    Attributes:
        piece_type (str): piece type of the player "R" for the first player and "B" for the second player
    """

    def __init__(self, piece_type: str, name: str = "MyPlayer"):
        """
        Initialize the PlayerHex instance.

        Args:
            piece_type (str): Type of the player's game piece
            name (str, optional): Name of the player (default is "bob")
        """
        super().__init__(piece_type, name)
        # Paramètres ajustables
        self.max_depth = 3          # Profondeur maximale de recherche (minimax)
        self.win_score = 10**6      # Valeur attribuée à une victoire/défaite
        self._cost_cache: Dict[Tuple[int, str], int] = {} # Cache pour les coûts de connexion les plus courts

    
    # --------- calcule de la prochaine action (par minimax + alpha-bêta) ---------

    def compute_action(self, current_state: GameState, remaining_time: int = 1e9, **kwargs) -> Action:
        """
        Use the minimax algorithm to choose the best action based on the heuristic evaluation of game states.

        Args:
            current_state (GameState): The current game state.

        Returns:
            Action: The best action as determined by minimax.
        """
        self._cost_cache.clear() # vider le cache avant chaque calcul d'action
        depth = self.max_depth

        # Récupération des coups légaux disponibles
        try:
            actions: Iterable[LightAction] = current_state.get_possible_light_actions()
        except AttributeError:
            # Méthode de secours si l’interface ne définit pas get_possible_light_actions()
            actions = current_state.generate_possible_light_actions()

        actions = list(actions)
        if not actions:
            # Aucun coup possible (devrait être rare) → coup de secours
            return self._first_empty_as_action(current_state)


        # Trier les coups pour améliorer les coupes alpha-bêta
        actions = self._ordered_actions(current_state, actions)

        alpha, beta = -math.inf, math.inf
        best_val = -math.inf
        best_action = actions[0]

        # Boucle principale sur tous les coups
        for a in actions:
            next_state = current_state.apply_action(a)
            val = - self.minmax(next_state, depth - 1, -beta, -alpha, self._opponent(self.piece_type))
            if val > best_val:
                best_val = val
                best_action = a
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Élagage alpha-bêta : on coupe la recherche inutile
                break

        return best_action


    # --------- Recherche par minmax récursif ---------

    def minmax(self, state: GameStateHex, depth: int, alpha: float, beta: float, to_play: str) -> float:
        """
        Fonction récursive du minmax.

        Args:
            state (GameStateHex): État courant du jeu.
            depth (int): Profondeur restante.
            alpha, beta (float): Fenêtre alpha-bêta.
            to_play (str): Couleur du joueur à jouer ('R' ou 'B').

        Returns:
            float: Valeur évaluée de cet état pour le joueur à jouer.
        """
        # Vérifie si l’état est terminal (gagnant/perdant)
        winner_player = self._winner_player(state)
        if winner_player is not None:
            if winner_player == to_play:
                return self.win_score
            else:
                return -self.win_score

        # Si profondeur atteinte → évaluation heuristique
        if depth == 0:
            return self._evaluation(state)

        best_val = -math.inf

        # Génère tous les coups possibles
        try:
            actions: Iterable[LightAction] = state.get_possible_light_actions()
        except AttributeError:
            actions = state.generate_possible_light_actions()
        actions = list(actions)

        if not actions:
            # Aucun coup possible → évaluation simple
            return self._evaluation(state)

        # Trier les coups pour améliorer les coupes alpha-bêta
        actions = self._ordered_actions(state, actions)

        for a in actions:
            next_state = state.apply_action(a)
            val = - self.minmax(next_state, depth - 1, -beta, -alpha, self._opponent(to_play))
            if val > best_val:
                best_val = val
            if val > alpha:
                alpha = val
            if alpha >= beta:
                # Élagage : on interrompt la boucle
                break

        return best_val


    # --------- Fonction pour l'heuristique ---------
    
    def _evaluation(self, state: GameStateHex) -> float:
        """
        Évalue un état du jeu pour le joueur `to_play`.

        Principe :
            - On estime la longueur minimale du chemin reliant les deux côtés du joueur.
            - Plus ce chemin est court pour moi et long pour l’adversaire, mieux c’est.
        """
        me = self.piece_type
        opp = self._opponent(me)

        # Si l’état est terminal, on renvoie directement un score extrême
        winner_player = self._winner_player(state)
        if winner_player is not None:
            return self.win_score if winner_player == me else -self.win_score

        env, dims = self._env_and_dims(state)

        # Coûts de connexion calculés par BFS 0-1
        my_cost = self._shortest_path_cached(state, env, dims, me)
        opp_cost = self._shortest_path_cached(state, env, dims, opp)

        # Gestion des cas limites
        if my_cost >= INF and opp_cost >= INF:
            return 0.0
        if my_cost >= INF:
            return -10_000.0
        if opp_cost >= INF:
            return +10_000.0

        # Plus la différence (opp - moi) est grande, mieux c’est pour moi
        return float(opp_cost - my_cost)


    # --------- Calcul du chemin le plus court avec 0-1 BFS ---------
    def _shortest_path_cached(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], "Piece"],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        """
        Version avec cache local : évite de recalculer le coût de connexion
        pour le même état (rep) et la même couleur.
        """
        # On utilise l'objet rep comme identifiant d'état interne
        rep = getattr(state, "rep", None)
        key = (id(rep), color)

        if key in self._cost_cache:
            return self._cost_cache[key]

        # Pas encore calculé : on appelle la vraie fonction
        val = self._shortest_path(state, env, dims, color)
        self._cost_cache[key] = val
        return val

    def _shortest_path(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        """
        0-1 BFS du bord de départ au bord opposé :
        - 'R' : haut -> bas
        - 'B' : gauche -> droite
        Coûts : allié = 0, vide = 1, ennemi = INF (infranchissable).
        """
        nrows, ncols = dims
        dist = [[INF] * ncols for _ in range(nrows)]
        dq = deque()  # (r, c)

        def cell_cost(r: int, c: int, me: str) -> int:
            v = env.get((r, c))
            if v is None:
                return 1  # case vide => il faudra jouer ici un coup
            if getattr(v, "piece_type", None) == me:
                return 0  # déjà à moi
            return INF    # ennemi : bloqué

        if color == "R":
            # sources : ligne du haut (r = 0)
            for j in range(ncols):
                cc = cell_cost(0, j, "R")
                if cc >= INF:
                    continue
                dist[0][j] = cc
                if cc == 0:
                    dq.appendleft((0, j))
                else:
                    dq.append((0, j))

            def is_target(r: int, c: int) -> bool:
                return r == nrows - 1

        else:  # color == 'B'
            # sources : colonne de gauche (c = 0)
            for i in range(nrows):
                cc = cell_cost(i, 0, "B")
                if cc >= INF:
                    continue
                dist[i][0] = cc
                if cc == 0:
                    dq.appendleft((i, 0))   #exploration prioritairedes cases avec cout 0
                else:
                    dq.append((i, 0))

            def is_target(r: int, c: int) -> bool:
                return c == ncols - 1

        while dq:
            r, c = dq.popleft()
            d = dist[r][c]
            if is_target(r, c):
                return d
            for nr, nc in self._neigh_positions(state, r, c):
                w = cell_cost(nr, nc, color)
                if w >= INF:
                    continue  # ne pas traverser les ennemis
                nd = d + w
                if nd < dist[nr][nc]:
                    dist[nr][nc] = nd
                    if w == 0:
                        dq.appendleft((nr, nc))
                    else:
                        dq.append((nr, nc))

        return INF


    # --------- petites Fonctions permetant d'automatiser  ---------

    def _ordered_actions(self, state: GameStateHex, actions: List[LightAction]) -> List[LightAction]:
        """
        Move ordering basé sur l'effet estimé du coup :
        trie les actions par la valeur heuristique qu'elles produisent.
        """
        me = self.piece_type

        scored = []
        for a in actions:
            ns = state.apply_action(a)
            env,dims = self._env_and_dims(ns)

            opp = self._opponent(me)

            # coût avec cache
            my_cost  = self._shortest_path_cached(ns, env, dims, me)
            opp_cost = self._shortest_path_cached(ns, env, dims, opp)

            # Heuristique locale
            if my_cost >= INF and opp_cost >= INF:
                h = 0
            elif my_cost >= INF:
                h = -10_000
            elif opp_cost >= INF:
                h = 10_000
            else:
                h = opp_cost - my_cost

            scored.append((h, a))

        # Le meilleur score d'abord (reverse=True)
        scored.sort(key=lambda x: x[0], reverse=True)
        return [a for (_, a) in scored]


    def _opponent(self, p: str) -> str:
        """Retourne la couleur opposée ('R' ↔ 'B')."""
        return "B" if p == "R" else "R"
    


    def _winner_player(self, state: GameStateHex) -> Optional[str]:
        """
        Si la partie est terminée, renvoie le type de pièce du gagnant ('R' ou 'B'), sinon None.
        """
        try:
            if not state.is_done():
                return None
        except Exception:
            return None

        # Cherche le joueur gagnant via les scores
        scores = getattr(state, "scores", None)
        players = getattr(state, "players", None)
        if not isinstance(scores, dict) or not isinstance(players, list) or len(players) < 2:
            return None

        for pl in players:
            pl_id = getattr(pl, "id", None)
            if pl_id is not None and scores.get(pl_id, 0.0) == 1:
                return getattr(pl, "piece_type", None)

        return None

    def _neigh_positions(self, state: GameStateHex, r: int, c: int) -> Generator[Tuple[int, int], None, None]:
        """
        Retourne les positions voisines d’une cellule (r, c).
        Utilise l’API du jeu si disponible.
        """
        neigh = state.get_neighbours(r, c)  # Dictionnaire {direction: (is_edge, (nr, nc))}
        nrows, ncols = self._dims(state)
        for _, (is_edge, pos) in neigh.items():
            if is_edge:
                continue  # On ignore les bords virtuels
            nr, nc = pos
            if 0 <= nr < nrows and 0 <= nc < ncols:
                yield (nr, nc)
        return

    def _env_and_dims(self, state: GameStateHex):
        """
        Récupère l’environnement du plateau et ses dimensions.
        """
        rep = getattr(state, "rep", None)
        try:
            env = rep.get_env()
        except Exception:
            env = getattr(rep, "env", {})
        try:
            dims = rep.get_dimensions()
        except Exception:
            dims = getattr(rep, "dimensions", (0, 0))
        return env, dims

    def _dims(self, state: GameStateHex) -> Tuple[int, int]:
        """Renvoie uniquement les dimensions du plateau."""
        _, dims = self._env_and_dims(state)
        return dims

    def _first_empty_as_action(self, state: GameStateHex) -> LightAction:
        """
        Méthode de secours : renvoie une action sur la première case vide trouvée.
        """
        env, (nrows, ncols) = self._env_and_dims(state)
        for i in range(nrows):
            for j in range(ncols):
                if env.get((i, j)) is None:
                    return LightAction({
                        "piece": self.piece_type,
                        "position": (i, j)
                    })
        # Si le plateau est plein (cas théorique)
        return LightAction({
            "piece": self.piece_type,
            "position": (0, 0)
        })
