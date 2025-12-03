import heapq
import math
import time
import random
import json
from collections import deque
from player_hex import PlayerHex
from seahorse.game.action import Action
from seahorse.game.game_layout.board import Piece
from seahorse.game.game_state import GameState
from seahorse.game.light_action import LightAction

class MyPlayer(PlayerHex):
    """
    IA Hex "DeepHexMaster" - Version Architecte (Consolidator).
    
    Améliorations Stratégiques :
    1. Cost Scaling (Échelle de Coûts) : 
       - Pont = Coût faible (10) mais non nul.
       - Solide = Coût 0.
       Cela incite l'IA à transformer les ponts en murs solides pour améliorer son score.
    2. BFS Strict : Pour le coup de grâce (ne rate jamais une victoire immédiate).
    3. Défense de Ponts : Réaction réflexe si un pont est menacé.
    """

    def __init__(self, piece_type: str, name: str = "DeepHexMaster", *args) -> None:
        super().__init__(piece_type, name, *args)
        self.opponent_type = "B" if piece_type == "R" else "R"
        
        # Structures de données
        self._tt = {} 
        self._killer_moves = []
        self._dims = None
        self._neighbors_cache = {} 
        self._bridges_cache = {}   
        self._center_weights = {}
        
        # Configuration
        self.INF = 999999
        self.GLOBAL_TIME_LIMIT = 15 * 60  
        self.time_spent = 0
        
        # Statistiques
        self.history = []
        self.node_count = 0
        self.search_calls = 0

    def precompute_geometry(self, dim):
        """Pré-calcul du graphe statique du plateau."""
        self._dims = dim
        self._killer_moves = [[None] * 2 for _ in range(100)]
        
        directions = [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)]
        # Sauts de cheval pour les ponts
        bridge_offsets = [
            ((-1, 2), [(-1, 1), (0, 1)]), ((1, -2), [(1, -1), (0, -1)]), 
            ((-2, 1), [(-1, 0), (-1, 1)]), ((2, -1), [(1, 0), (1, -1)]), 
            ((-1, -1), [(-1, 0), (0, -1)]), ((1, 1), [(1, 0), (0, 1)])
        ]

        center = (dim - 1) / 2
        for r in range(dim):
            for c in range(dim):
                pos = (r, c)
                
                # Voisins directs
                nb = []
                for dr, dc in directions:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < dim and 0 <= nc < dim: 
                        nb.append((nr, nc))
                self._neighbors_cache[pos] = nb
                
                # Ponts valides
                br = []
                for (dr, dc), inters in bridge_offsets:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < dim and 0 <= nc < dim:
                        i1 = (r + inters[0][0], c + inters[0][1])
                        i2 = (r + inters[1][0], c + inters[1][1])
                        # Vérifier que les intermédiaires sont dans le plateau
                        if (0 <= i1[0] < dim and 0 <= i1[1] < dim) and \
                           (0 <= i2[0] < dim and 0 <= i2[1] < dim):
                            br.append(((nr, nc), i1, i2))
                self._bridges_cache[pos] = br
                
                # Poids centralité
                self._center_weights[pos] = 20 - math.sqrt((r - center)**2 + (c - center)**2)

    def compute_action(self, current_state: GameState, **kwargs) -> Action:
        turn_start_time = time.time()
        
        # Reset stats par tour
        self.node_count = 0
        self.search_calls = 0
        
        dim = current_state.rep.dimensions[0]
        if self._dims is None: self.precompute_geometry(dim)

        # Gestion du temps dynamique
        remaining_global_time = self.GLOBAL_TIME_LIMIT - self.time_spent
        step = current_state.get_step()
        # On alloue plus de temps au milieu de partie
        moves_left_est = max(10, (dim*dim)/3 - step/2)
        time_limit = max(2.0, min(25.0, remaining_global_time / (moves_left_est * 0.6)))

        # 1. VICTOIRE IMMÉDIATE (Check Mate)
        # On utilise le BFS strict qui ne voit que les connexions réelles
        win_move = self.solve_immediate_win(current_state.rep.env)
        if win_move:
            self.finalize_turn(turn_start_time, step)
            return LightAction({"piece": self.piece_type, "position": win_move})

        # 2. BLOQUAGE IMMÉDIAT
        # Si l'adversaire gagne au prochain tour, on bloque
        block_move = self.solve_immediate_loss(current_state.rep.env)
        if block_move:
            self.finalize_turn(turn_start_time, step)
            return LightAction({"piece": self.piece_type, "position": block_move})

        # 3. OUVERTURE
        if step == 0:
            self.finalize_turn(turn_start_time, step)
            return LightAction({"piece": self.piece_type, "position": (dim // 2, dim // 2)})

        # 4. SAUVETAGE DE PONTS
        # Si un pont est attaqué, on le ferme immédiatement
        bridge_save = self.check_bridge_threats(current_state.rep.env)
        if bridge_save:
            self.finalize_turn(turn_start_time, step)
            return LightAction({"piece": self.piece_type, "position": bridge_save})

        # 5. RECHERCHE ALPHA-BETA
        candidates = self.get_candidates(current_state.rep.env)
        if not candidates: candidates = list(current_state.rep.get_empty())
        
        best_move = candidates[0]
        current_depth = 1
        max_depth = 100
        
        try:
            while current_depth <= max_depth:
                # Check temps: Si on a utilisé > 60% du temps, on n'entame pas une nouvelle profondeur
                if time.time() - turn_start_time > time_limit * 0.6: 
                    break 
                
                score, move = self.alpha_beta_root(current_state, current_depth, turn_start_time, time_limit)
                
                if move:
                    best_move = move
                    # Victoire forcée détectée dans l'arbre
                    if score > 40000: break
                
                current_depth += 1
        except TimeoutError:
            pass # On garde le meilleur coup trouvé jusqu'ici

        self.finalize_turn(turn_start_time, step)
        return LightAction({"piece": self.piece_type, "position": best_move})

    def finalize_turn(self, start_time, step):
        elapsed = time.time() - start_time
        self.time_spent += elapsed
        # Logging optionnel
        # print(f"Turn {step}: {elapsed:.2f}s, Depth reached: ?, Nodes: {self.node_count}")

    # ---------------------------------------------------------
    #  HEURISTIQUE CORRIGÉE (COST SCALING)
    # ---------------------------------------------------------
    def dijkstra_heuristic(self, env, p_type):
        """
        Dijkstra avec pondération pour différencier Ponts vs Solide.
        Coûts :
        - Solide (Moi) : 0
        - Pont (Virtuel) : 10  <-- C'est la clé ! Combler un pont rapporte 10 points.
        - Vide : 1000
        - Ennemi : Infini
        """
        dim = self._dims
        q = []
        visited = {}
        target_idx = dim - 1
        
        # Initialisation des bords
        if p_type == 'R': # Haut -> Bas
            for c in range(dim):
                pos = (0, c)
                piece = env.get(pos)
                if piece and piece.piece_type == 'B': continue # Bloqué
                # Si j'ai la pièce c'est 0, sinon c'est le coût d'une case vide (1000)
                cost = 0 if (piece and piece.piece_type == 'R') else 1000
                heapq.heappush(q, (cost, pos))
                visited[pos] = cost
        else: # Gauche -> Droite
            for r in range(dim):
                pos = (r, 0)
                piece = env.get(pos)
                if piece and piece.piece_type == 'R': continue
                cost = 0 if (piece and piece.piece_type == 'B') else 1000
                heapq.heappush(q, (cost, pos))
                visited[pos] = cost
        
        while q:
            cost, (r, c) = heapq.heappop(q)
            
            if cost > visited.get((r,c), self.INF): continue
            
            # Check arrivée
            curr_coord = r if p_type == 'R' else c
            if curr_coord == target_idx:
                return cost
            
            # 1. Voisins Directs (Solid connection possible)
            if (r,c) in self._neighbors_cache:
                for nr, nc in self._neighbors_cache[(r,c)]:
                    piece = env.get((nr, nc))
                    
                    added_cost = 1000 # Par défaut case vide
                    if piece:
                        if piece.piece_type == p_type: added_cost = 0 # Connexion solide = gratuit
                        else: continue # Ennemi = mur
                    
                    new_cost = cost + added_cost
                    if new_cost < visited.get((nr, nc), self.INF):
                        visited[(nr, nc)] = new_cost
                        heapq.heappush(q, (new_cost, (nr, nc)))

            # 2. Ponts (Connexion Virtuelle)
            # Un pont n'est traversable que si la source est à moi (ou vide/payée)
            # et les intermédiaires sont vides.
            if (r,c) in self._bridges_cache:
                for target, i1, i2 in self._bridges_cache[(r,c)]:
                    p1 = env.get(i1)
                    p2 = env.get(i2)
                    
                    # Si intermédiaires pris par ennemi, pont coupé
                    if (p1 and p1.piece_type != p_type) or (p2 and p2.piece_type != p_type):
                        continue
                    
                    target_piece = env.get(target)
                    bridge_cost = 1000 # Coût de la case cible si vide
                    
                    if target_piece:
                        if target_piece.piece_type == p_type: bridge_cost = 0
                        else: continue # Cible ennemie
                    
                    # LE CORRECTIF EST ICI :
                    # Traverser le pont coûte 10 points de "pénalité d'instabilité"
                    # total = cost (chemin actuel) + 10 (traversée pont) + bridge_cost (prix case arrivée)
                    new_cost = cost + 10 + bridge_cost
                    
                    if new_cost < visited.get(target, self.INF):
                        visited[target] = new_cost
                        heapq.heappush(q, (new_cost, target))

        return self.INF

    def evaluate_node(self, state, player_type):
        """Fonction d'évaluation utilisant les nouveaux coûts scalés."""
        opp_type = "B" if player_type == "R" else "R"
        
        my_dist = self.dijkstra_heuristic(state.rep.env, player_type)
        opp_dist = self.dijkstra_heuristic(state.rep.env, opp_type)

        # Victoires/Défaites (seuils adaptés aux nouveaux coûts > 1000)
        # Une vraie victoire solide c'est 0.
        # Une victoire "virtuelle" (que des ponts) serait par exemple 50 ou 60.
        
        # Si distance très petite, c'est presque gagné/perdu
        if my_dist < 1000: return 50000 - my_dist # On privilégie 0 (solide) à 10 (pont)
        if opp_dist < 1000: return -50000 + opp_dist

        # Sinon, on maximise la différence
        # On veut minimiser my_dist et maximiser opp_dist
        return (opp_dist * 2) - (my_dist * 2.5)

    # ---------------------------------------------------------
    #  LOGIQUE DE JEU & SEARCH
    # ---------------------------------------------------------

    def solve_immediate_win(self, env):
        """Cherche un coup qui connecte physiquement les bords (BFS Strict)."""
        candidates = self.get_candidates(env)
        my_piece = Piece(piece_type=self.piece_type)
        for move in candidates:
            env[move] = my_piece
            if self.has_physical_path(env, self.piece_type):
                del env[move]
                return move
            del env[move]
        return None

    def solve_immediate_loss(self, env):
        """Cherche si l'adversaire peut gagner tout de suite et le bloque."""
        candidates = self.get_candidates(env)
        opp_piece = Piece(piece_type=self.opponent_type)
        for move in candidates:
            env[move] = opp_piece
            if self.has_physical_path(env, self.opponent_type):
                del env[move]
                return move
            del env[move]
        return None

    def has_physical_path(self, env, p_type):
        """BFS binaire : Vrai si chemin solide, Faux sinon. Ignore les ponts."""
        dim = self._dims
        queue = deque()
        visited = set()
        
        target_line = dim - 1
        
        # Init
        if p_type == 'R': # Row 0 -> Row max
            for c in range(dim):
                pos = (0, c)
                if pos in env and env[pos].piece_type == 'R':
                    queue.append(pos)
                    visited.add(pos)
        else: # Col 0 -> Col max
            for r in range(dim):
                pos = (r, 0)
                if pos in env and env[pos].piece_type == 'B':
                    queue.append(pos)
                    visited.add(pos)
        
        while queue:
            curr = queue.popleft()
            r, c = curr
            
            # Check Victory condition
            check_coord = r if p_type == 'R' else c
            if check_coord == target_line:
                return True
                
            for n in self._neighbors_cache[curr]:
                if n not in visited and n in env and env[n].piece_type == p_type:
                    visited.add(n)
                    queue.append(n)
        return False

    def check_bridge_threats(self, env):
        """Si l'adversaire joue DANS un pont, on prend l'autre case."""
        my_pieces = [pos for pos, p in env.items() if p.piece_type == self.piece_type]
        for pos in my_pieces:
            if pos not in self._bridges_cache: continue
            for target, i1, i2 in self._bridges_cache[pos]:
                target_piece = env.get(target)
                if target_piece and target_piece.piece_type == self.piece_type:
                    p1 = env.get(i1)
                    p2 = env.get(i2)
                    if p1 and p1.piece_type == self.opponent_type and p2 is None: return i2
                    if p2 and p2.piece_type == self.opponent_type and p1 is None: return i1
        return None

    def alpha_beta_root(self, state, depth, start_time, time_limit):
        candidates = self.get_candidates(state.rep.env)
        candidates.sort(key=lambda m: self._center_weights.get(m, 0), reverse=True)
        
        best_val = -self.INF
        best_move = candidates[0] if candidates else None
        alpha, beta = -self.INF, self.INF

        for move in candidates:
            if time.time() - start_time > time_limit: raise TimeoutError()
            
            new_state = state.apply_action(LightAction({"piece": self.piece_type, "position": move}))
            val = -self.negamax(new_state, depth - 1, -beta, -alpha, self.opponent_type, start_time, time_limit)
            
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, val)
            
        return best_val, best_move

    def negamax(self, state, depth, alpha, beta, current_player_type, start_time, time_limit):
        self.node_count += 1
        
        # TT Lookup
        board_hash = self.get_hash(state.rep.env, current_player_type)
        if board_hash in self._tt:
            t_depth, t_val, t_flag, t_move = self._tt[board_hash]
            if t_depth >= depth:
                if t_flag == 'EXACT': return t_val
                if t_flag == 'LOWER': alpha = max(alpha, t_val)
                elif t_flag == 'UPPER': beta = min(beta, t_val)
                if alpha >= beta: return t_val

        if time.time() - start_time > time_limit: raise TimeoutError()
        if state.is_done(): return 50000 + depth 
        if depth == 0: return self.evaluate_node(state, current_player_type)

        candidates = self.get_candidates(state.rep.env)
        
        # Move Ordering: TT > Killer > Centrality
        killers = self._killer_moves[depth] if depth < len(self._killer_moves) else []
        tt_move = self._tt[board_hash][3] if board_hash in self._tt else None
        
        def sort_key(m):
            if m == tt_move: return 10000
            if m in killers: return 1000
            return self._center_weights.get(m, 0)
        candidates.sort(key=sort_key, reverse=True)

        best_val = -self.INF
        best_move = None
        next_player = "B" if current_player_type == "R" else "R"

        for move in candidates:
            new_state = state.apply_action(LightAction({"piece": current_player_type, "position": move}))
            val = -self.negamax(new_state, depth - 1, -beta, -alpha, next_player, start_time, time_limit)
            
            if val > best_val:
                best_val = val
                best_move = move
            alpha = max(alpha, val)
            if alpha >= beta:
                # Store Killer
                if depth < len(self._killer_moves):
                    if self._killer_moves[depth][0] != move:
                        self._killer_moves[depth][1] = self._killer_moves[depth][0]
                        self._killer_moves[depth][0] = move
                break 

        flag = 'EXACT'
        if best_val <= alpha: flag = 'UPPER'
        elif best_val >= beta: flag = 'LOWER'
        self._tt[board_hash] = (depth, best_val, flag, best_move)
        
        return best_val

    def get_candidates(self, env):
        occupied = env.keys()
        if not occupied: return [(self._dims//2, self._dims//2)]
        candidates = set()
        for pos in occupied:
            # Voisins
            if pos in self._neighbors_cache:
                for n in self._neighbors_cache[pos]:
                    if n not in env: candidates.add(n)
            # Ponts
            if pos in self._bridges_cache:
                for bridge_end, _, _ in self._bridges_cache[pos]:
                    if bridge_end not in env: candidates.add(bridge_end)
        return list(candidates)

    def get_hash(self, env, turn):
        r_pos = tuple(sorted([k for k,v in env.items() if v.piece_type == 'R']))
        b_pos = tuple(sorted([k for k,v in env.items() if v.piece_type == 'B']))
        return (r_pos, b_pos, turn)