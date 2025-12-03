from __future__ import annotations
import json
import time

from game_state_hex import GameStateHex
from seahorse.utils.custom_exceptions import MethodNotImplementedError


import heapq
import math
from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.game_state import GameState
from seahorse.game.light_action import LightAction

class MyPlayer(PlayerHex):
    """
    Joueur IA pour Hex utilisant Minimax Alpha-Beta et une heuristique de chemin (Dijkstra).
    """

    def __init__(self, piece_type: str, name: str = "MasterAI", *args) -> None:
        super().__init__(piece_type, name, *args)
        # Définition de l'adversaire
        self.opponent_type = "B" if piece_type == "R" else "R"
        # Profondeur de recherche (2 ou 3 est recommandé pour Python sur 14x14)
        self.search_depth = 2
        
        # --- INITIALISATION STATS ---
        self.history = []

    def compute_action(self, current_state: GameState, **kwargs) -> Action:
        """
        Détermine le meilleur coup à jouer.
        """
        # --- DEBUT MESURE STATS ---
        start_time = time.time()
        self.node_count = 0
        self.total_branches = 0
        self.search_calls = 0

        # Si c'est le tout premier coup, on joue au centre pour gagner du temps
        if current_state.get_step() == 0:
             dim = current_state.rep.dimensions[0]
             center = (dim // 2, dim // 2)
             return LightAction({"piece": self.piece_type, "position": center})

        # Lancer l'algorithme Minimax Alpha-Beta
        # On maximise notre score
        best_val = -math.inf
        best_move = None
        
        # On récupère les coups "intéressants" (voisins des pions existants) pour éviter de tout scanner
        candidates = self.get_promising_moves(current_state)

        # Alpha = meilleur score assuré pour nous, Beta = meilleur score assuré pour l'ennemi
        alpha = -math.inf
        beta = math.inf

        for move in candidates:
            # Simulation du coup
            next_state = self.simulate_move(current_state, move, self.piece_type)
            
            # Appel récursif (Min)
            val = self.min_value(next_state, self.search_depth - 1, alpha, beta)
            
            if val > best_val:
                best_val = val
                best_move = move
            
            # Mise à jour Alpha
            alpha = max(alpha, best_val)
            
        # Si aucun coup n'a été trouvé (cas rare de fin de partie ou bug), on prend un coup au hasard
        if best_move is None and candidates:
            best_move = candidates[0]
        elif best_move is None:
             # Fallback ultime
             for act in current_state.generate_possible_light_actions():
                 return act

        # --- FIN MESURE ET SAUVEGARDE ---
        elapsed_time = time.time() - start_time
        # Calcul de la moyenne des branches explorées
        avg_branching = (self.total_branches / self.search_calls) if self.search_calls > 0 else 0
        
        self.history.append({
            "tour": current_state.get_step(),
            "temps": elapsed_time,
            "noeuds": self.node_count,
            "branchement": avg_branching
        })

        # Sauvegarde dans le fichier JSON
        try:
            with open(f"stats_2{self.get_name()}.json", 'w') as f:
                json.dump(self.history, f, indent=4)
        except Exception as e:
            print(f"Erreur lors de la sauvegarde des stats: {e}")

        return LightAction({"piece": self.piece_type, "position": best_move})

    def min_value(self, state, depth, alpha, beta):
        # --- STATS: Compteur de noeuds ---
        self.node_count += 1
        
        if depth == 0 or state.is_done():
            return self.evaluate(state)
        
        value = math.inf
        # Au tour de l'adversaire (Min)
        candidates = self.get_promising_moves(state)
        
        # --- STATS: Facteur de branchement ---
        self.total_branches += len(candidates)
        self.search_calls += 1
        
        for move in candidates:
            next_state = self.simulate_move(state, move, self.opponent_type)
            value = min(value, self.max_value(next_state, depth - 1, alpha, beta))
            
            if value <= alpha:
                return value # Élagage Alpha
            beta = min(beta, value)
            
        return value

    def max_value(self, state, depth, alpha, beta):
        # --- STATS: Compteur de noeuds ---
        self.node_count += 1
        
        if depth == 0 or state.is_done():
            return self.evaluate(state)
        
        value = -math.inf
        # A mon tour (Max)
        candidates = self.get_promising_moves(state)
        
        # --- STATS: Facteur de branchement ---
        self.total_branches += len(candidates)
        self.search_calls += 1
        
        for move in candidates:
            next_state = self.simulate_move(state, move, self.piece_type)
            value = max(value, self.min_value(next_state, depth - 1, alpha, beta))
            
            if value >= beta:
                return value # Élagage Beta
            alpha = max(alpha, value)
            
        return value

    def simulate_move(self, state, position, p_type):
        """
        Simule un coup sans utiliser les HeavyActions (trop lent).
        On créé un 'faux' état léger pour l'évaluation.
        ATTENTION : Cette méthode dépend de la structure interne de GameStateHex.
        Pour être propre, on devrait utiliser state.apply_action(), mais on fait ici
        une simulation légère pour la performance.
        """
        # On utilise la méthode officielle apply_action car elle gère la logique de copie
        # C'est un peu coûteux mais sûr.
        return state.apply_action(LightAction({"piece": p_type, "position": position}))

    def get_promising_moves(self, state):
        """
        Génère uniquement les coups adjacents aux pions existants.
        Cela réduit drastiquement le facteur de branchement (de 196 à ~10-20).
        """
        env = state.rep.env
        dim = state.rep.dimensions
        candidates = set()
        
        # Si le plateau est vide, on retourne tout (mais géré par le cas initial normalement)
        if not env:
            return [(dim[0]//2, dim[1]//2)]

        # On regarde tous les pions posés
        for (r, c), piece in env.items():
            # On regarde leurs voisins
            neighbors = state.rep.get_neighbours(r, c)
            for _, (_, (nr, nc)) in neighbors.items():
                # Si le voisin est dans le plateau et vide
                if 0 <= nr < dim[0] and 0 <= nc < dim[1]:
                    if (nr, nc) not in env:
                        candidates.add((nr, nc))
        
        # S'il n'y a pas de voisins vides (plateau plein ?), on renvoie les actions légales restantes
        if not candidates:
            return [act.data["position"] for act in state.generate_possible_light_actions()]
            
        return list(candidates)

    def evaluate(self, state):
        """
        Fonction heuristique :
        Score = (Distance la plus courte de l'ennemi) - (Ma distance la plus courte)
        Si Score est positif, je suis en avance.
        """
        my_dist = self.dijkstra_distance(state, self.piece_type)
        opp_dist = self.dijkstra_distance(state, self.opponent_type)

        # Si ma distance est 0, j'ai gagné (score max)
        if my_dist == 0:
            return 10000
        # Si distance ennemie est 0, j'ai perdu (score min)
        if opp_dist == 0:
            return -10000
            
        # On veut minimiser notre distance et maximiser celle de l'adversaire
        return opp_dist - my_dist

    def dijkstra_distance(self, state, player_type):
        """
        Calcule la distance minimale pour relier les deux bords pour un joueur donné.
        Coût : 
        - Case vide = 1
        - Case occupée par moi = 0
        - Case occupée par adversaire = Infini
        """
        env = state.rep.env
        rows, cols = state.rep.dimensions
        pq = [] # Priority Queue
        dist_map = {} # Stocke la distance min pour chaque case

        # Initialisation selon la couleur (R = Vertical, B = Horizontal)
        if player_type == 'R':
            # Rouge veut relier Haut (row 0) vers Bas (row max)
            # On ajoute toute la première ligne dans la file
            target_row = rows - 1
            for c in range(cols):
                pos = (0, c)
                cost = self.get_node_cost(pos, env, player_type)
                if cost < math.inf:
                    heapq.heappush(pq, (cost, pos))
                    dist_map[pos] = cost
        else: # 'B'
            # Bleu veut relier Gauche (col 0) vers Droite (col max)
            target_col = cols - 1
            for r in range(rows):
                pos = (r, 0)
                cost = self.get_node_cost(pos, env, player_type)
                if cost < math.inf:
                    heapq.heappush(pq, (cost, pos))
                    dist_map[pos] = cost

        while pq:
            d, (r, c) = heapq.heappop(pq)

            # Si on a trouvé un chemin plus court avant, on ignore
            if d > dist_map.get((r, c), math.inf):
                continue

            # Vérification de victoire (bords opposés atteints)
            if player_type == 'R' and r == target_row:
                return d
            if player_type == 'B' and c == target_col:
                return d

            # Exploration des voisins
            neighbors = state.rep.get_neighbours(r, c)
            for _, (_, (nr, nc)) in neighbors.items():
                if 0 <= nr < rows and 0 <= nc < cols: # Dans le plateau
                    step_cost = self.get_node_cost((nr, nc), env, player_type)
                    if step_cost == math.inf:
                        continue
                    
                    new_dist = d + step_cost
                    if new_dist < dist_map.get((nr, nc), math.inf):
                        dist_map[(nr, nc)] = new_dist
                        heapq.heappush(pq, (new_dist, (nr, nc)))
        
        return 999 # Pas de chemin possible (bloqué)

    def get_node_cost(self, pos, env, player_type):
        piece = env.get(pos)
        if piece is None:
            return 1 # Case vide : coûte 1 coup pour la prendre
        if piece.piece_type == player_type:
            return 0 # Déjà à moi : coûte 0 (autoroute)
        return math.inf # À l'adversaire : mur infranchissable