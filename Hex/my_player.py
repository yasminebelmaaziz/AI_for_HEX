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
Total_time_per_player = 60.0*15  # Temps total alloué par joueur (en secondes)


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
        self.max_depth = 2          # Profondeur maximale de recherche (minimax)
        self.win_score = 10**6      # Valeur attribuée à une victoire/défaite
        self._cost_cache: Dict[Tuple[str, str], int] = {} # Cache pour les coûts de connexion les plus courts
        self.current_remaining_time: float = 0.0
        self.connection_weight = 150.0
        self.adjacency_weight = 15.0
        self.bridge_weight = 8.0
    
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

        # 1) Si plateau presque vide -> ouverture automatique
        env, (nrows, ncols) = self._env_and_dims(current_state)
        not_empty_cells = len(env.values())
        print(len(env.values()))

        # Coup 1 : jouer le centre
        if not_empty_cells == 0:
            center = (nrows // 2, ncols // 2)
            return LightAction({"piece": self.piece_type, "position": center})

        # Coup 2-3 : patterns d'ouverture simples
        if not_empty_cells <= 2:
            # on essaie de jouer autour du centre
            center = (nrows // 2, ncols // 2)
            candidates = [
                (center[0]-1, center[1]),
                (center[0]+1, center[1]),
                (center[0], center[1]-1),
                (center[0], center[1]+1),
            ]
            for r, c in candidates:
                if (r, c) in env and env[(r, c)] is None:
                    return LightAction({"piece": self.piece_type, "position": (r, c)})


        # --- gestion du temps ---
        self.current_remaining_time = float(remaining_time)

        # ratio de temps restant (entre 0 et 1)
        ratio = self.current_remaining_time / Total_time_per_player

        # profondeur adaptative (à ajuster selon la taille du plateau et les perfs)
        if ratio > 0.6:
            depth = 4          # début de partie : on peut se permettre plus profond
        elif ratio > 0.25:
            depth = 3          # milieu de partie
            print(f"Remaining time: {self.current_remaining_time:.2f}s, ratio: {ratio:.2f}, depth: {depth}")
        elif ratio > 0.10:
            depth = 2          # un peu en pression
        else:
            depth = 1          # gros zeitnot : jouer très vite

        depth = min(depth, self.max_depth)

        # Récupération des coups légaux disponibles
        try:
            actions: Iterable[LightAction] = current_state.get_possible_light_actions()
        except AttributeError:
            # Méthode de secours si l’interface ne définit pas get_possible_light_actions()
            actions = current_state.generate_possible_light_actions()

        actions = list(actions)
        if not actions:
            # Aucun coup possible (devrait être rare) -> coup de secours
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

        # Si profondeur atteinte -> évaluation heuristique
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
            # Aucun coup possible -> évaluation simple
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
        Évalue un état du jeu pour le joueur self.piece_type via une heuristique d'influence.

        Principe :
            - On propage l'influence de chaque joueur à partir de :
                * ses bords
                * ses pierres
            - On fait la somme de (influence_moi - influence_adversaire) sur tout le plateau.
        """
        me = self.piece_type
        opp = self._opponent(me)

        # Si l’état est terminal, on renvoie directement un score extrême
        winner_player = self._winner_player(state)
        if winner_player is not None:
            return self.win_score if winner_player == me else -self.win_score

        env, dims = self._env_and_dims(state)

        # Score d'influence brut
        influence_term = self._influence_score(state, env, dims, me)

        # Coût minimal pour relier les deux bords (type Dijkstra)
        conn_me = self._connection_cost(state, env, dims, me)
        conn_opp = self._connection_cost(state, env, dims, opp)

        def _normalize_connection(cost: int) -> float:
            if cost >= INF:
                return 0.0
            return 1.0 / (1.0 + cost)

        conn_term = self.connection_weight * (
            _normalize_connection(conn_me) - _normalize_connection(conn_opp)
        )

        # Légère récompense pour les groupes denses et les ponts virtuels
        adj_me = self._adjacency_score(state, env, dims, me)
        adj_opp = self._adjacency_score(state, env, dims, opp)
        adjacency_term = self.adjacency_weight * (adj_me - adj_opp)

        bridge_me = self._bridge_potential(state, env, dims, me)
        bridge_opp = self._bridge_potential(state, env, dims, opp)
        bridge_term = self.bridge_weight * (bridge_me - bridge_opp)

        return influence_term + conn_term + adjacency_term + bridge_term



    # --------- Calcul de la carte de densité  ---------
    def _influence_score(
            self,
            state: GameStateHex,
            env: Dict[Tuple[int, int], Piece],
            dims: Tuple[int, int],
            me: str,
        ) -> float:
            """
            Score global basé sur la différence d'influence entre `me` et son adversaire.
            """
            opp = self._opponent(me)
            infl_me = self._influence_map(state, env, dims, me, use_edges=True)
            infl_opp = self._influence_map(state, env, dims, opp, use_edges=False)

            OPP_DOM_WEIGHT = 0.5  # pénalité quand l'adversaire domine

            nrows, ncols = dims
            score = 0.0
            for r in range(nrows):
                for c in range(ncols):
                    my_val = infl_me[r][c]
                    opp_val = infl_opp[r][c]

                    # score de base : mon influence
                    cell_score = my_val

                    # si l’adversaire a plus d’influence sur cette case, on pénalise
                    if opp_val > my_val:
                        cell_score -= OPP_DOM_WEIGHT * (opp_val - my_val)

                    score += cell_score

            return score

    def _influence_map(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
        use_edges: bool = True,
    ) -> List[List[float]]:
        """
        Calcule une carte d'influence pour `color`.

        - Sources : 
            * pierres de `color` (influence de base 1.0)
            * éventuellement : cases sur les 2 bords à connecter (base_edge) si use_edges=True
        - Propagation :
            * décroissance exponentielle par distance (facteur decay < 1)
            * ne traverse pas les pierres adverses
        """
        nrows, ncols = dims
        opp = self._opponent(color)

        # Paramètres (à ajuster)
        decay = 0.8       # facteur de décroissance par pas
        min_influence = 0.05  # seuil sous lequel on arrête de propager
        base_stone = 1.0
        base_edge = 0.8

        influence = [[0.0 for _ in range(ncols)] for _ in range(nrows)]
        q = deque()

        # 1. Sources = pierres existantes de ce joueur
        for r in range(nrows):
            for c in range(ncols):
                v = env.get((r, c))
                if v is not None and getattr(v, "piece_type", None) == color:
                    if base_stone > influence[r][c]:
                        influence[r][c] = base_stone
                        q.append((r, c, base_stone, 0))  # (r, c, base, distance)

        # 2. Sources = bords que le joueur doit connecter (si use_edges=True)
        if use_edges:
            if color == "R":
                # haut et bas
                edges = [(0, c) for c in range(ncols)] + [(nrows - 1, c) for c in range(ncols)]
            else:  # "B"
                # gauche et droite
                edges = [(r, 0) for r in range(nrows)] + [(r, ncols - 1) for r in range(nrows)]

            for (r, c) in edges:
                v = env.get((r, c))
                # On évite de mettre une source sur une pierre ennemie
                if v is not None and getattr(v, "piece_type", None) == opp:
                    continue
                if base_edge > influence[r][c]:
                    influence[r][c] = base_edge
                    q.append((r, c, base_edge, 0))

        # 3. Propagation BFS avec décroissance
        while q:
            r, c, base, dist = q.popleft()
            # influence actuelle à cette distance
            cur_inf = base * (decay ** dist)
            if cur_inf < min_influence:
                continue

            for nr, nc in self._neigh_positions(state, r, c):
                cell = env.get((nr, nc))
                # On ne traverse pas les pierres adverses
                if cell is not None and getattr(cell, "piece_type", None) == opp:
                    continue

                new_inf = base * (decay ** (dist + 1))
                if new_inf < min_influence:
                    continue

                if new_inf > influence[nr][nc] + 1e-9: # tolérance numérique on ajout 1e-9 pour éviter les égalités flottantes
                    influence[nr][nc] = new_inf
                    q.append((nr, nc, base, dist + 1))

        return influence
    def _connection_cost(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        """Retourne le coût minimal (nombre de pierres manquantes) pour connecter les bords."""
        sig = self._board_signature(env, dims)
        key = (sig, color)
        if key in self._cost_cache:
            return self._cost_cache[key]

        cost = self._shortest_connection_cost(state, env, dims, color)
        self._cost_cache[key] = cost
        return cost

    def _shortest_connection_cost(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        nrows, ncols = dims
        opp = self._opponent(color)
        dist = [[math.inf for _ in range(ncols)] for _ in range(nrows)]
        pq: List[Tuple[int, Tuple[int, int]]] = []

        if color == "R":
            starts = [(0, c) for c in range(ncols)]
            objectives = {(nrows - 1, c) for c in range(ncols)}
        else:
            starts = [(r, 0) for r in range(nrows)]
            objectives = {(r, ncols - 1) for r in range(nrows)}

        for r, c in starts:
            cell = env.get((r, c))
            if cell is not None and getattr(cell, "piece_type", None) == opp:
                continue
            base_cost = 0 if cell is not None and getattr(cell, "piece_type", None) == color else 1
            dist[r][c] = base_cost
            heapq.heappush(pq, (base_cost, (r, c)))

        if not pq:
            return INF

        while pq:
            cost, (r, c) = heapq.heappop(pq)
            if cost > dist[r][c]:
                continue
            if (r, c) in objectives:
                return cost

            for nr, nc in self._neigh_positions(state, r, c):
                cell = env.get((nr, nc))
                if cell is not None:
                    piece_type = getattr(cell, "piece_type", None)
                    if piece_type == opp:
                        continue
                    step_cost = 0 if piece_type == color else 1
                else:
                    step_cost = 1

                new_cost = cost + step_cost
                if new_cost < dist[nr][nc]:
                    dist[nr][nc] = new_cost
                    heapq.heappush(pq, (new_cost, (nr, nc)))

        return INF

    def _board_signature(
        self,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
    ) -> str:
        nrows, ncols = dims
        chars: List[str] = []
        for r in range(nrows):
            for c in range(ncols):
                cell = env.get((r, c))
                if cell is None:
                    chars.append(".")
                else:
                    chars.append(getattr(cell, "piece_type", "?"))
        return "".join(chars)



    # --------- petites Fonctions permetant d'automatiser  ---------

    def _ordered_actions(self, state: GameStateHex, actions: List[LightAction]) -> List[LightAction]:
        """
        Move ordering basé sur la valeur heuristique de l'état résultant.
        Utilise la même fonction d'évaluation que le minimax.
        """
        scored = []
        for a in actions:
            ns = state.apply_action(a)
            h = self._evaluation(ns)
            scored.append((h, a))

        # On met d'abord les coups jugés meilleurs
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
    
    def _adjacency_score(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        nrows, ncols = dims
        seen_pairs = set()
        score = 0

        for r in range(nrows):
            for c in range(ncols):
                v = env.get((r, c))
                if v is None or getattr(v, "piece_type", None) != color:
                    continue
                for nr, nc in self._neigh_positions(state, r, c):
                    if (nr, nc) <= (r, c):
                        # éviter de compter deux fois la même paire (A,B) / (B,A)
                        continue
                    nv = env.get((nr, nc))
                    if nv is not None and getattr(nv, "piece_type", None) == color:
                        pair = ((r, c), (nr, nc))
                        if pair not in seen_pairs:
                            seen_pairs.add(pair)
                            score += 1
        return score

    def _bridge_potential(
        self,
        state: GameStateHex,
        env: Dict[Tuple[int, int], Piece],
        dims: Tuple[int, int],
        color: str,
    ) -> int:
        nrows, ncols = dims
        bonus = 0
        for r in range(nrows):
            for c in range(ncols):
                if env.get((r, c)) is not None:
                    continue
                allies = 0
                for nr, nc in self._neigh_positions(state, r, c):
                    neighbour = env.get((nr, nc))
                    if neighbour is not None and getattr(neighbour, "piece_type", None) == color:
                        allies += 1
                if allies >= 2:
                    bonus += 1
        return bonus
