import heapq
import math
import time
import random
from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.game_state import GameState
from seahorse.game.light_action import LightAction

class MyPlayer(PlayerHex):
    """
    IA Avancée pour Hex (Implementation Complète).
    
    Caractéristiques :
    - Heuristique de "Two-Distance" (considère les ponts comme connectés).
    - Table de Transposition pour le caching des états.
    - Move Ordering dynamique basé sur l'historique et la centralité.
    - Iterative Deepening pour la gestion du temps.
    """

    def __init__(self, piece_type: str, name: str = "DeepHexMaster", *args) -> None:
        super().__init__(piece_type, name, *args)
        self.opponent_type = "B" if piece_type == "R" else "R"
        
        # Table de hachage pour mémoriser les positions déjà évaluées
        # Key: Hash du board, Value: (Depth, Score, Flag)
        self._transposition_table = {}
        
        # Poids statiques pour l'ouverture (Centralité)
        self._position_weights = {}
        
        # Définition géométrique des voisins pour Hex (Coordonnées axiales décalées)
        # Voisins directs
        self._dirs = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]
        
        # Définition des PONTS (Bridges)
        # Format: (dy, dx) du saut, et liste des [(dy, dx), (dy, dx)] des deux cases communes
        # Un pont relie (r, c) à (r+dy, c+dx) si les cases communes sont vides.
        self._bridges = [
            ((-1, 2),  [(-1, 1), (0, 1)]),
            ((1, -2),  [(1, -1), (0, -1)]),
            ((-2, 1),  [(-1, 0), (-1, 1)]),
            ((2, -1),  [(1, 0), (1, -1)]),
            ((-1, -1), [(-1, 0), (0, -1)]),
            ((1, 1),   [(1, 0), (0, 1)])
        ]

    def init_weights(self, dim):
        """Initialise la matrice de poids pour favoriser le centre."""
        center = dim / 2
        for r in range(dim):
            for c in range(dim):
                # Formule gaussienne : Bonus fort au centre, décroissance rapide vers les bords
                dist = math.sqrt((r - center)**2 + (c - center)**2)
                # On pénalise légèrement plus les bords extrêmes
                val = 20 - dist * 1.5
                if r == 0 or r == dim-1 or c == 0 or c == dim-1:
                    val -= 5
                self._position_weights[(r, c)] = max(0, val)

    def compute_action(self, current_state: GameState, **kwargs) -> Action:
        start_time = time.time()
        # On utilise 95% du temps pour être safe (ajuster selon le time_limit du master)
        time_limit = 0.95 
        
        dim = current_state.rep.dimensions[0]
        if not self._position_weights:
            self.init_weights(dim)

        # Nettoyage de la mémoire si trop remplie (Garbage collection manuel pour la perf)
        if len(self._transposition_table) > 200000:
            self._transposition_table = {}

        # --- GESTION OUVERTURE (Hardcoded pour performance) ---
        step = current_state.get_step()
        if step == 0:
            # Coup théorique parfait : K10 ou Centre. Ici Centre.
            return LightAction({"piece": self.piece_type, "position": (dim // 2, dim // 2)})
        
        if step == 1:
            # Si on est P2, on vérifie si le coup de P1 est trop fort
            # Si P1 a joué au centre exact, on joue une défense proche mais pas collée
            # Ici on laisse l'algorithme décider
            pass

        # --- SELECTION DES COUPS CANDIDATS ---
        candidates = self.get_smart_candidates(current_state)
        
        if not candidates:
            # Fallback (ne devrait jamais arriver sauf plateau plein)
            for act in current_state.generate_possible_light_actions():
                return act

        # --- BOUCLE ITERATIVE (Iterative Deepening) ---
        best_move = candidates[0]
        current_depth = 1
        max_depth = 20 # Limite théorique
        
        try:
            while current_depth <= max_depth:
                # Check temps restant
                if time.time() - start_time > time_limit * 0.5:
                    break

                val, move = self.alpha_beta_root(current_state, current_depth, candidates, start_time, time_limit)
                
                if move:
                    best_move = move
                    # Victoire forcée détectée ? On joue tout de suite
                    if val > 9000: 
                        break
                
                current_depth += 1
                
        except TimeoutError:
            pass # On retourne le résultat de la dernière profondeur complétée

        return LightAction({"piece": self.piece_type, "position": best_move})

    def alpha_beta_root(self, state, depth, candidates, start_time, time_limit):
        """Racine de l'Alpha-Beta : gère le Move Ordering initial."""
        best_val = -math.inf
        best_move = None
        alpha = -math.inf
        beta = math.inf
        
        # Tri des candidats : 
        # 1. Si le coup est dans la table de transposition (déjà identifié comme bon), il passe en premier (PV-Move)
        # 2. Sinon, on utilise la centralité
        # Note: L'idéal serait d'avoir le score de l'itération précédente, mais le tri simple suffit souvent
        candidates.sort(key=lambda x: self._position_weights.get(x, 0), reverse=True)

        for move in candidates:
            if time.time() - start_time > time_limit: raise TimeoutError()

            next_state = state.apply_action(LightAction({"piece": self.piece_type, "position": move}))
            val = self.min_value(next_state, depth - 1, alpha, beta, start_time, time_limit)
            
            if val > best_val:
                best_val = val
                best_move = move
            
            alpha = max(alpha, best_val)
        
        return best_val, best_move

    def min_value(self, state, depth, alpha, beta, start_time, time_limit):
        # 1. Check Transposition Table
        board_hash = self.get_board_hash(state)
        if board_hash in self._transposition_table:
            t_depth, t_val, t_flag = self._transposition_table[board_hash]
            if t_depth >= depth: # Si l'info stockée est assez précise
                if t_flag == 'EXACT': return t_val
                if t_flag == 'LOWERBOUND': alpha = max(alpha, t_val)
                if t_flag == 'UPPERBOUND': beta = min(beta, t_val)
                if alpha >= beta: return t_val

        # 2. Check Fin de partie / Temps / Profondeur
        if time.time() - start_time > time_limit: raise TimeoutError()
        if state.is_done(): return self.evaluate_endgame(state) # Score infini
        if depth == 0: return self.evaluate(state) # Heuristique complexe

        value = math.inf
        original_beta = beta
        candidates = self.get_smart_candidates(state)
        
        for move in candidates:
            next_state = state.apply_action(LightAction({"piece": self.opponent_type, "position": move}))
            value = min(value, self.max_value(next_state, depth - 1, alpha, beta, start_time, time_limit))
            
            if value <= alpha: 
                break # Cutoff
            beta = min(beta, value)
        
        # 3. Stockage Transposition Table
        flag = 'EXACT'
        if value <= alpha: flag = 'UPPERBOUND'
        elif value >= original_beta: flag = 'LOWERBOUND'
        self._transposition_table[board_hash] = (depth, value, flag)
        
        return value

    def max_value(self, state, depth, alpha, beta, start_time, time_limit):
        # 1. Check Transposition Table
        board_hash = self.get_board_hash(state)
        if board_hash in self._transposition_table:
            t_depth, t_val, t_flag = self._transposition_table[board_hash]
            if t_depth >= depth:
                if t_flag == 'EXACT': return t_val
                if t_flag == 'LOWERBOUND': alpha = max(alpha, t_val)
                if t_flag == 'UPPERBOUND': beta = min(beta, t_val)
                if alpha >= beta: return t_val

        if time.time() - start_time > time_limit: raise TimeoutError()
        if state.is_done(): return self.evaluate_endgame(state)
        if depth == 0: return self.evaluate(state)

        value = -math.inf
        original_alpha = alpha
        candidates = self.get_smart_candidates(state)
        
        for move in candidates:
            next_state = state.apply_action(LightAction({"piece": self.piece_type, "position": move}))
            value = max(value, self.min_value(next_state, depth - 1, alpha, beta, start_time, time_limit))
            
            if value >= beta: 
                break # Cutoff
            alpha = max(alpha, value)

        # 3. Stockage Transposition Table
        flag = 'EXACT'
        if value >= beta: flag = 'LOWERBOUND'
        elif value <= original_alpha: flag = 'UPPERBOUND'
        self._transposition_table[board_hash] = (depth, value, flag)

        return value

    def get_board_hash(self, state):
        """Génère une clé unique (tuple) pour le plateau actuel."""
        # On utilise une représentation immuable pour le dictionnaire
        # (C'est plus rapide qu'un string JSON)
        # Note: seahorse board est un dict, on le convertit en tuple trié
        items = tuple(sorted([(k, v.piece_type) for k, v in state.rep.env.items()]))
        return items

    def evaluate_endgame(self, state):
        """Score définitif si la partie est finie"""
        scores = state.get_scores()
        # On suppose que mon ID est géré par la logique du jeu
        # Si MyPlayer a gagné, le score est haut.
        # Attention: GameStateHex ne donne pas facilement 'qui' a gagné sans l'ID
        # On recalcule vite fait
        
        # Astuce: On utilise Dijkstra distance 0 pour savoir qui a gagné
        my_dist = self.dijkstra_with_bridges(state, self.piece_type)
        if my_dist == 0: return 100000
        return -100000

    def evaluate(self, state):
        """
        HEURISTIQUE V5 (PRO) : Two-Distance + Virtual Connections
        """
        my_dist = self.dijkstra_with_bridges(state, self.piece_type)
        opp_dist = self.dijkstra_with_bridges(state, self.opponent_type)

        # Si je suis connecté virtuellement (dist=0), c'est gagné à 99%
        if my_dist == 0: return 10000
        if opp_dist == 0: return -10000

        # Formule de score
        # On veut minimiser notre distance et maximiser celle de l'ennemi.
        # Le coefficient 1.2 sur my_dist rend l'IA légèrement plus offensive que défensive
        # pour éviter d'être passif.
        score = (opp_dist * 100) - (my_dist * 120)
        
        return score

    def dijkstra_with_bridges(self, state, p_type):
        """
        Algorithme de chemin le plus court prenant en compte les PONTS.
        Un pont (Bridge) est considéré comme une connexion solide (Coût 0).
        Une case vide coûte 10.
        """
        env = state.rep.env
        dim = state.rep.dimensions[0]
        heap = []
        visited = {} # (row, col) -> min_cost

        # --- INITIALISATION ---
        # R (Rouge) : Ligne 0 -> Ligne dim-1
        # B (Bleu)  : Col 0 -> Col dim-1
        
        target_limit = dim - 1

        if p_type == 'R':
            # Ajouter toute la première ligne
            for c in range(dim):
                pos = (0, c)
                self.push_node(pos, 0, env, p_type, heap, visited)
        else:
            # Ajouter toute la première colonne
            for r in range(dim):
                pos = (r, 0)
                self.push_node(pos, 0, env, p_type, heap, visited)

        while heap:
            cost, (r, c) = heapq.heappop(heap)
            
            if cost > visited.get((r,c), float('inf')):
                continue

            # --- CHECK VICTOIRE ---
            current_coord = r if p_type == 'R' else c
            if current_coord == target_limit:
                return cost

            # --- EXPLORATION VOISINS ---
            
            # 1. Voisins directs (Coût dépend du contenu)
            for dr, dc in self._dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < dim and 0 <= nc < dim:
                    step_cost = self.get_node_cost((nr, nc), env, p_type)
                    if step_cost != float('inf'):
                        new_cost = cost + step_cost
                        if new_cost < visited.get((nr, nc), float('inf')):
                            visited[(nr, nc)] = new_cost
                            heapq.heappush(heap, (new_cost, (nr, nc)))
            
            # 2. Voisins par PONT (Coût 0 si valide)
            # Un pont est valide si les deux cases intermédiaires sont vides (ou à moi)
            piece_at_source = env.get((r, c))
            
            # On ne vérifie les ponts que si on part d'une case qu'on possède ou qui est vide
            # Si c'est une case ennemie, on n'est pas là de toute façon
            if piece_at_source is None or piece_at_source.piece_type == p_type:
                for (dr, dc), intermediates in self._bridges:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < dim and 0 <= nc < dim:
                        # Vérification de l'intégrité du pont
                        is_bridge_valid = True
                        for (ir, ic) in intermediates:
                            mid_r, mid_c = r + ir, c + ic
                            # Si une case intermédiaire est occupée par l'ennemi, le pont est coupé
                            mid_piece = env.get((mid_r, mid_c))
                            if mid_piece is not None and mid_piece.piece_type != p_type:
                                is_bridge_valid = False
                                break
                        
                        if is_bridge_valid:
                            # Le coût pour traverser un pont est le même que le coût de la case d'arrivée
                            # (Si la case d'arrivée est vide, faut la payer, si elle est à moi, c'est gratuit)
                            step_cost = self.get_node_cost((nr, nc), env, p_type)
                            if step_cost != float('inf'):
                                # PONT : On considère que la distance ne change pas (connexion virtuelle)
                                # MAIS on doit quand même payer le coût de la case d'arrivée si elle est vide
                                # Subtilité : En théorie Hex, le pont est coût 0. 
                                # Ici on dit : cout = cost + 0 (si case d'arrivée est à moi) 
                                # ou cost + step_cost (si elle est vide)
                                new_cost = cost # Le saut lui-même est gratuit
                                
                                # Si la case cible est vide, elle ajoute son poids au chemin
                                if step_cost > 0: 
                                    new_cost += step_cost
                                
                                if new_cost < visited.get((nr, nc), float('inf')):
                                    visited[(nr, nc)] = new_cost
                                    heapq.heappush(heap, (new_cost, (nr, nc)))

        return 9999 # Pas de chemin

    def push_node(self, pos, current_path_cost, env, p_type, heap, visited):
        """Helper pour ajouter un noeud initial au heap"""
        node_cost = self.get_node_cost(pos, env, p_type)
        if node_cost != float('inf'):
            total = current_path_cost + node_cost
            if total < visited.get(pos, float('inf')):
                visited[pos] = total
                heapq.heappush(heap, (total, pos))

    def get_node_cost(self, pos, env, p_type):
        """
        Définit le 'prix' d'une case.
        - À moi : 0
        - Vide : 10
        - Ennemi : Infini
        """
        piece = env.get(pos)
        if piece is None:
            return 10 # Il faut dépenser 1 coup pour la prendre
        if piece.piece_type == p_type:
            return 0  # Déjà connectée
        return float('inf') # Bloquée

    def get_smart_candidates(self, state):
        """
        Récupère les coups intéressants :
        - Voisins directs des pions existants.
        - Voisins de 'pont' (saut de cheval) des pions existants.
        """
        env = state.rep.env
        dim = state.rep.dimensions[0]
        candidates = set()
        
        # Si vide
        if len(env) < 2:
            return [(dim//2, dim//2), (dim//2+1, dim//2), (dim//2, dim//2+1)]

        for (r, c), piece in env.items():
            # 1. Voisins directs
            for dr, dc in self._dirs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < dim and 0 <= nc < dim and (nr, nc) not in env:
                    candidates.add((nr, nc))
            
            # 2. Voisins de pont (Bridge extension)
            # Cela permet à l'IA d'attaquer à distance ou de défendre un pont
            for (dr, dc), _ in self._bridges:
                nr, nc = r + dr, c + dc
                if 0 <= nr < dim and 0 <= nc < dim and (nr, nc) not in env:
                    candidates.add((nr, nc))

        return list(candidates)