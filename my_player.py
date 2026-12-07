######## ** Les auteurs ** ######

# Yasmine BELMAAZIZ (2484178)
# Simon MACHRAOUI (2487824)


##### imports -------------------------------------------------------------------------------------------------------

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

##### -------------------------------------------------------------------------------------------------------



class MyPlayer(PlayerHex):
    """
    Ceci est la dernière version qui finalise notre avancée du projet HEX pour le cours INF8175 A25: c'est la version 6 (V6) décrite dans le rapport.

    Pour les prochains concepts qui seront utilisés, on considère que le lecteur a pris connaissance des explications et des choix d'implémentation
    déjà abordés et expliqués dans le rapport. 
    
    Caractéristiques de cette dernière version par rapport à la précédente :
    - heuristique de two-distance (considère les ponts comme connectés)
    - table de transposition pour le caching des états
    - move ordering dynamique basé sur l'historique et la centralité
    - iterative deepening pour la gestion du temps
    - meilleur cost scaling (tuné au fil des essais entre v5 et v6)
    - jout bfs strict
    - tactique de défense des ponts

    Tout au long du code nous avons ajouter des parties de sauvegarde reliées à un fichier json qui nous ont permis d'exploiter efficacement les statistiques
    et les performances liées à notre agent. C'est grâce à ces sauvegardes, qui s'effectuent à chaque tour, que nous avons pu trouver les facteurs de branchement 
    à chaque tour, le temps de jeu par tour, le nombre total de noeuds explorés etc. Elles n'apportent rien d'un point de vue stratégique pour l'agent .
    =>>> elles seront reconnaissables grace à la mention # --- sauvegarde -----

    De plus, pour simplifier les notations, nous avons retrouvé dans plusieurs programmes classiques de jeu sur grille (donc comme notre cas) les conventions de notations c et r :
    - r pour row (coordonnée verticale du plteau)
    - c pour column (coordonnée horizontale du plteau)

    ################# NOTRE PHILOSOPHIE ###############  on vise une architecture hybride combinant :
    
    A. heuristique de connectivité (Dijkstra modifié) :
       au lieu de compter simplement les cases, on introduit une notion de coûts différents...
       - connexion solide (pion posé) = coût 0
       - connexion virtuelle (pont)   = coût 10 (faible mais non nul)
       - terrain Vide                = coût 1000
       => BUT : inciter l'agent à créer des réseaux de ponts rapides puis à les consolider si nécessaire tout en distinguant une vraie victoire d'une victoire virtuelle
         
    B. architecture en couches :
       Le processus de décision suit une hiérarchie stricte :
       1. Victoire immédiate  -> 2. bloquage forcé -> 3.reflexe de pont -> 4. recherche profonde
    
    C. des optimisations de recherche :
       utilisation d'Alpha-beta avec iddfs, table de transposition (TT) + Killer Moves pour explorer efficacement l'arbre de jeu

    """

 ##### ------ initialisations -----------------------------------------------------------------------
    
    def __init__(self, piece_type: str, name: str = "DeepHexMaster", *args) -> None:
        super().__init__(piece_type, name, *args)
        self.opponent_type = "B" if piece_type == "R" else "R"
        
        # définition de la structure des données pour optimiser
        self._tt= {} 
        self._killer_moves= []
        self._dims= None
        self._neighbors_cache= {} 
        self._bridges_cache = {}   
        self._center_weights = {}
        
        # on configure les paramètres généraux qui nous sont utiles pour la partie, contrainte de temps etc
        self.INF= 999999
        self.GLOBAL_TIME_LIMIT= 15 *60  
        self.time_spent = 0
        
        # --- sauvegarde des stats-----
        self.history= []
        self.node_count= 0
        self.total_branches = 0
        self.search_calls= 0
 



 #############################################  optimisation géométrique ##############################################
    def precompute_geometry(self, dim):
        """ optimisation  : graphe statique
        Le plateau de Hex ne change jamais de forme et recalculer les voisins ou les ponts à chaque nœud de l'arbre c'est lourd 
        ici, on pré-calcule le graphe de connectivité et les vecteurs de ponts au début de la partie directement (O(1) pendant la recherche)"""
        
        self._dims = dim
        self._killer_moves = [[None] * 2 for _ in range(100)]
        
        # définition géométrique des voisins pour Hex (ce sont donc des coordonnées axiales qui sont en décalé)
        # les voisins directs sont :
        directions= [(-1, 0) , (-1, 1) , (0, -1) , (0, 1) , (1, -1) , (1, 0)]

        # ici, nous définissons concrètement les PONTS pour notre plateau
        # explication du format =>>> (dy , dx) du saut et liste des [(dy, dx), (dy, dx)] des deux cases communes
        # donc un pont relie (r, c) à (r+dy, c+dx) si les cases qui sont communes sont vides
        bridge_offsets= [
            ((-1, 2), [(-1, 1), (0, 1)]), 
            ((1, -2), [(1, -1), (0, -1)]), 
            ((-2, 1), [(-1, 0), (-1, 1)]), 
            ((2, -1), [(1, 0), (1, -1)]), 
            ((-1, -1), [(-1, 0), (0, -1)]) , 
            ((1, 1), [(1, 0) , (0, 1)])]

        center= (dim - 1) /2
        for r in range(dim) :
            for c in range(dim):
                pos = (r , c)
                
                # voisins directs
                voisins= []
                for dr , dc in directions:
                    nr , nc = r +dr, c +dc
                    if 0 <= nr < dim and 0 <= nc < dim : 
                        voisins.append((nr, nc))
                self._neighbors_cache[pos] = voisins
                
                # ponts valides:
                ponts= []
                for (dr, dc) , inters in bridge_offsets:
                    nr, nc = r +dr , c +dc

                    if 0 <= nr < dim and 0 <= nc< dim :
                        i1 = (r + inters[0][0] , c + inters[0][1])
                        i2 = (r + inters[1][0] , c + inters[1][1])

                        # sécurité : on vérifie que les intermédiaires sont dans bien le plateau
                        if (0 <= i1[0] < dim and 0 <= i1[1] < dim) and (0 <= i2[0] <dim and 0 <= i2[1] < dim):
                            ponts.append(((nr, nc), i1, i2))
                self._bridges_cache[pos] = ponts
                
                ##on met en place un gros bonus au centre puis décroissance rapide vers les bords
                self._center_weights[pos]= 20 - math.sqrt((r -center)**2 + (c-center)**2)
  ###################################################################################################################################
    


 ######################################## coeur de notre processus de décision ################################""####################
  
    def compute_action(self, current_state: GameState, **kwargs) -> Action:
        ''' Le processus de décision suit une hiérarchie stricte :
            1. victoire immédiate  -> 2. bloquage forcé -> 3.reflexe de pont à sauver -> 4. recherche profonde (alpha beta)
        '''
        turn_start_time = time.time()
        
        # --- pour la sauvegarde : reset des compteurs pour les satst---
        self.node_count = 0
        self.total_branches = 0
        self.search_calls = 0
        
        dim = current_state.rep.dimensions[0]
        if self._dims is None: self.precompute_geometry(dim)

        # on a adopté une gestion du temps dynamique
        remaining_global_time = self.GLOBAL_TIME_LIMIT - self.time_spent
        step = current_state.get_step()

        # NOTE : après de tres nombreux essais, nous nous sommes rendus compte que le jeu en milieu de partie était le plus complexe
        # et le plus redoutable, donc nous avons décider d'allouer plus de temps à l'agent au milieu de partie
        moves_left_est = max(10, (dim*dim)/3 - step/2)
        time_limit = max(2.0, min(25.0, remaining_global_time / (moves_left_est *0.6)))

        # 1. IMMEDIATE EST LA VICTOIRE 
        # on utilise ici le BFS strict qui ne voit que les connexions réelles, dans les versions précédentes qui n'en disposait pas,
        # nos agents étaient capable de rater un seul coup qui aurait mené à une victoire directe
        # le BFS est devenu notre filet de sécurité pour éviter ces étourderies liées notamment à l'effet horizon

        win_move = self.solve_immediate_win(current_state.rep.env)
        if win_move:
            self.finalize_turn(turn_start_time, step)
            self.record_stats(step, turn_start_time)
            return LightAction({"piece": self.piece_type, "position": win_move})

        # 2. IMMEDIAT EST LE BLOQUAGE
        # si l'adversaire gagne au prochain tour, on bloque direct
        block_move = self.solve_immediate_loss(current_state.rep.env)
        if block_move:
            self.finalize_turn(turn_start_time, step)
            self.record_stats(step, turn_start_time)
            return LightAction({"piece": self.piece_type, "position": block_move})

        # 3. à l'OUVERTURE : si c'est le premier coup, on joue au centre 
        # (on a fait le choix de mettre en place ce mouvement hardcodé, qu'on a cosnidéré comme le mieux adapté au reste de notre stratégie)
        if step == 0:  #si on est en P1
            self.finalize_turn(turn_start_time, step)
            self.record_stats(step, turn_start_time)
            return LightAction({"piece": self.piece_type, "position": (dim // 2, dim // 2)})
        
        center = (dim // 2, dim // 2)
        
        if step == 1 and center in current_state.rep.env: #si on est en P2
            #on vérifie que la pièce au centre est bien celle de l'adversaire
            if current_state.rep.env[center].piece_type == self.opponent_type:
                
                # ici il s'agit de choisir une case adjacente au centre (r, c). nous avons pris par exemple (r, c+1)
                center_r, center_c = center
                adjacent_move = (center_r, center_c + 1)
                
                #on vérifie que la case adjacente est dans le plateau et vide
                if (0 <= adjacent_move[0] < dim and 
                    0 <= adjacent_move[1] < dim and
                    adjacent_move not in current_state.rep.env):

                    self.finalize_turn(turn_start_time, step)
                    self.record_stats(step, turn_start_time)
                    return LightAction({"piece": self.piece_type, "position": adjacent_move})

        # 4. SAUVÉS SONT LES PONTS
        # si un pont est attaqué, on le ferme immédiatement en jouant dans l'autre case qui permet de le sauver 
        bridge_save = self.check_bridge_threats(current_state.rep.env)
        if bridge_save:
            self.finalize_turn(turn_start_time, step)
            self.record_stats(step, turn_start_time)
            return LightAction({"piece": self.piece_type, "position": bridge_save})

        # 5. dernier cas : la RECHERCHE ALPHA BETA (la réflexion plus longue si aucun des cas précédents n'est détecté)
        candidates = self.get_candidates(current_state.rep.env)
        if not candidates: candidates= list(current_state.rep.get_empty())
        

        # --- sauvegarde pour les stats branchement racine --
        self.total_branches += len(candidates)
        self.search_calls += 1
        #-------------------------------------------------------

        # partie pour l'apporofondissement itératif : boucle 
        best_move = candidates[0]
        current_depth = 1
        max_depth = 100  # c'est notre limite théorique qu'on pose (bien lointaine....)
        
        #on va à chaque fois à une profondeur en plus dans le temps imparti qu'on a réservé :
        try:
            while current_depth <= max_depth:
                # NOTE : on check le temps: si on a utilisé + de 60% du temps on n'entame pas une nouvelle profondeur par sécurité
                if time.time() - turn_start_time > time_limit * 0.6: 
                    break 
                
                score, move = self.alpha_beta_root(current_state, current_depth, turn_start_time, time_limit)
                
                if move:
                    best_move =move
                    # fictoire forcée detectée dans l'arbre
                    if score > 40000 : break
                
                current_depth +=1
        except TimeoutError:
            pass # on retourne le résultat de la dernière profondeur complétée  (c'est sécuritaire, on a toujours quelquechose sous le coude à jouer au cas où)

        self.finalize_turn(turn_start_time, step)
        self.record_stats(step, turn_start_time)
        return LightAction({"piece": self.piece_type, "position": best_move})
    

    def finalize_turn(self, start_time, step):
        elapsed = time.time() - start_time
        self.time_spent += elapsed


    # --- fonction utile seulement à la sauvegarde, désactivée ici --------------------------------
    def record_stats(self, step, start_time):
        """sert à enregistrer les statistiques du tour dans un fichier JSON"""
        elapsed_time = time.time() - start_time
        avg_branching = (self.total_branches / self.search_calls) if self.search_calls >0 else 0
        
        self.history.append({
            "tour": step,
            "temps": elapsed_time,
            "noeuds": self.node_count,
            "branchement": avg_branching})

        #try:
            #with open(f"stats_{self.get_name()}.json", 'w') as f:
                #json.dump(self.history, f, indent=4)

        #except Exception:
            #pass
    # -----------------------------------------------------------------------------
 #################################################################################################################################




 ################################## l'heuristique ##############################################################################
    def dijkstra(self, env, p_type):
        """
        on utilise dijkstra avec une pondération pour différencier les ponts vs les connexions solides
        rappel des couts :
        - Solide (notre chemin deja fait) : 0
        - Pont (juste en virtuel) : 10 
        - vide : 1000
        - ennemi : infini car on peut pas le traverser ni s'y placer

        explication de pourquoi 0/10/1000 : 
        apres des test avec cout_pont = 1, 5, 10, 100  => le meilleur était 10 car le cout reste faible mais assez différenciable de 0
        Si on avit mis 1, l'agent aurait considéré un pont comme quasi équivalent à une connexion solide, ce qui était dangereux
        
        1000 pour les cases vides force le chemin le plus court à consolider les ponts
        """

        dim= self._dims
        q= []
        visited ={}
        target_idx = dim -1
        
        #initialisation des bords
        if p_type == 'R': # on joue haut <---> bas
            for c in range(dim):
                pos = (0, c)
                piece = env.get(pos)
                if piece and piece.piece_type == 'B': continue #bloqué
                
                cost = 0 if (piece and piece.piece_type == 'R') else 1000 # si j'ai la pièce c'est 0 sinon c'est le cout d'une case vide (1000)
                heapq.heappush(q, (cost, pos))
                visited[pos] = cost

        else: # on joue du bord gauche <-----> droit
            for r in range(dim):
                pos = (r, 0)
                piece = env.get(pos)

                if piece and piece.piece_type == 'R': continue
                cost = 0 if (piece and piece.piece_type == 'B') else 1000 #same

                heapq.heappush(q, (cost, pos))
                visited[pos] = cost
        
        while q:
            cost, (r, c) = heapq.heappop(q)
            
            if cost > visited.get((r,c), self.INF): continue
            
            # verif arrivée
            curr_coord = r if p_type == 'R' else c
            if curr_coord == target_idx:
                return cost
            
            # 1/ voisins directs (donc la connection solide est possible )
            if (r,c) in self._neighbors_cache:

                for nr, nc in self._neighbors_cache[(r,c)]:
                    piece = env.get((nr, nc))
                    
                    added_cost = 1000 #par défaut on dit que c'est une case vide
                    if piece:
                        if piece.piece_type == p_type: added_cost = 0 #connexion solide =gratuit
                        else: continue # Ennemi = mur
                    
                    new_cost = cost + added_cost
                    if new_cost < visited.get((nr, nc), self.INF):
                        visited[(nr, nc)] = new_cost
                        heapq.heappush(q, (new_cost, (nr, nc)))

            #2. les ponts
            # la logique c'est qu'un pont n'est traversable que si la source est à moi (ou vide/ payée) et les intermédiaires sont vides

            if (r,c) in self._bridges_cache:
                for target, i1, i2 in self._bridges_cache[(r,c)]:
                    p1 = env.get(i1)
                    p2 = env.get(i2)
                    
                    # si intermédiaires pris par ennemi = pont coupé
                    if (p1 and p1.piece_type != p_type) or (p2 and p2.piece_type != p_type):
                        continue
                    
                    target_piece = env.get(target)
                    bridge_cost = 1000 # cost de la case cible si vide
                    
                    if target_piece:
                        if target_piece.piece_type == p_type: bridge_cost = 0
                        else: continue #cible ennemie
                    
                    # point clé :
                    # traverser le pont nous coute 10 points de pénalité d'instabilité 
                    # total = cost (chemin actuel)  + 10 (traversée pont) +bridge_cost*(prix case arrivée)
                    new_cost = cost + 10 + bridge_cost
                    
                    if new_cost < visited.get(target, self.INF):
                        visited[target] = new_cost
                        heapq.heappush(q, (new_cost, target))

        return self.INF

    def evaluate_node(self, state, player_type):
        """ c'est la fonction d'évaluation utilisant les nouveaux coûts
        la fonction calcule : score= (distance de l ennemi *2) - (ma dist*2.5)
        """
        opp_type = "B" if player_type == "R" else "R"
        
        my_dist = self.dijkstra(state.rep.env, player_type)
        opp_dist = self.dijkstra(state.rep.env, opp_type)

        # win/loose (seuil >1000)
        #vraie victoire solide c'est 0
        #une victoire virtuelle (que des ponts) serait par ex 50 ou 60 environ
        
        #si distance très petite = c'est presque gagné/perdu
        if my_dist <1000: return 50000 - my_dist #on privilégie 0 (solide) à 10 (pont)
        if opp_dist <1000: return -50000 + opp_dist

        #sinon, on maximise la différence :on veut minimiser my_dist et maximiser opp_dist
        return (opp_dist * 2) - (my_dist * 2.5)
    # choix des poids : Jon a constaté que pénaliser plus fortement notre propre distance (le *2.5) que de récompenser 
    #la distance de l'adversaire (le *2) permet une approche plus proactive car l'agent se concentre davantage sur la construction de son propre chemin 
    #que sur le blocage seul
    
 #####################################################################################################################






 #################################### logique de jeu + search ##########################################################

    def solve_immediate_win(self, env):
        """cherche un coup qui connecte physiquement les bords (BFS)"""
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
        """cherche si l'adversaire peut gagner tout de suite et le bloque"""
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
        """variante BFS binaire : vrai si chemin solide / faux sinon  + ignore les ponts"""
        dim = self._dims
        queue = deque()
        visited = set()
        
        target_line = dim - 1
        
        if p_type == 'R': #row 0 ---> Row max
            for c in range(dim):
                pos = (0, c)
                if pos in env and env[pos].piece_type == 'R':
                    queue.append(pos)
                    visited.add(pos)
        else:                    #col 0 --> col max
            for r in range(dim):
                pos = (r, 0)
                if pos in env and env[pos].piece_type == 'B':
                    queue.append(pos)
                    visited.add(pos)
        
        while queue:
            curr = queue.popleft()
            r, c = curr
            
            #on vérifie la condition de victoire
            check_coord = r if p_type == 'R' else c
            if check_coord ==target_line :
                return True
                
            for n in self._neighbors_cache[curr] :
                if n not in visited and n in env and env[n].piece_type == p_type :
                    visited.add(n)

                    queue.append(n)

        return False
    

    def check_bridge_threats(self, env):
        """vérification si un pont est menacé : si l'adversaire joue dans un pont, on prend l'autre case"""

        mes_pieces = [position for position , piece_info in env.items() if piece_info.piece_type == self.piece_type]

        for position_actuelle in mes_pieces:

            if position_actuelle not in self._bridges_cache : continue  #si la piece est pas dans le cache des ponts on passe

            for case_cible , inter1 , inter2 in self._bridges_cache[position_actuelle]:
                piece_cible = env.get(case_cible)

                # est ce que la case cible a aussi une de MES pions ?
                if piece_cible and piece_cible.piece_type == self.piece_type:

                    #on regarde les 2 cases intermediaires du pont
                    p_inter1= env.get(inter1)
                    p_inter2= env.get(inter2)
                    
                    #cas 1 : adversaore sur la 1er case (inter1) et la 2e (inter2) est libre 
                    if p_inter1 and p_inter1.piece_type== self.opponent_type and  p_inter2 is None: return inter2
                    #cas 2: adversaire sur la 2e et 1ere libre
                    if p_inter2 and p_inter2.piece_type== self.opponent_type and p_inter1 is None: return inter1
        
        #si on a rien trouvé
        return None

 ######################################################################################################################




 ########################################### notre moteur de recherche, alpha beta, negamax ###########################################

    def alpha_beta_root(self, state, profondeur_max, debut_chrono, limite_temps_max):
        """
        =>>> gère l'appel initial à Negamax et le processus de pruning à la racine
        """

        #on trouve toutes les cases où on PEUT jouer
        liste_de_coups = self.get_candidates(state.rep.env) 
        liste_de_coups.sort(key=lambda m: self._center_weights.get(m, 0), reverse=True) #on trie les coups pour traiter en premier ceux du centre
    
        meilleure_valeur = -self.INF #pire valeur possible au debut
        best_move_choisi = liste_de_coups[0] if liste_de_coups else None  #on a choisi de ded un coup de base, juste au cas où...
        
        #initialisation du alpha beta
        alpha_actuel, beta_actuel = -self.INF, self.INF

        for un_coup in liste_de_coups:
            if time.time() - debut_chrono > limite_temps_max:  #temps imparti
                raise TimeoutError() 
            
            nouvel_etat = state.apply_action(LightAction({"piece": self.piece_type, "position": un_coup})) #simule le nouveau plateau après avoir joué ce coup
            
            #bornes inversées ( -beta , -alpha)
            valeur_du_coup = -self.negamax(nouvel_etat, profondeur_max - 1, -beta_actuel, -alpha_actuel, self.opponent_type, debut_chrono, limite_temps_max)
            
            if valeur_du_coup > meilleure_valeur: #si le coup trouvé est meilleur que celui qu'on a 
                meilleure_valeur = valeur_du_coup
                best_move_choisi = un_coup
                
            alpha_actuel = max(alpha_actuel, valeur_du_coup) #pruning racine
            
            #explication supplémentaire si besoin: on a pas besoin de vérifier alpha >= beta ici car dans negamax on est à la racine
        
        return meilleure_valeur, best_move_choisi
    
    

    def negamax(self, state, depth, alpha, beta, current_player_type, start_time, time_limit):
        """ 
        implémentation algo variante du minamx pour coder qu'un seul bloc, on utilise l'élagage alpha beta et d'autres optimisations
        - table de transpo (TT)
        - tri des coups : pour max la probabilité de coupure alpha beta
        - killer moves : on mémorise les coups qui ont donné une coupure beta à une certaine profondeur pour qu'on les priorise pour d'autres noeuds

        =>> résultat : valeur de l'état (score de la position du PDV du joueur qui est entrain de jouer)
        """

        self.node_count += 1
        
        #on regarde la TT
        board_hash = self.get_hash(state.rep.env, current_player_type)
        if board_hash in self._tt:
            t_depth, t_val, t_flag, t_move = self._tt[board_hash]
            if t_depth >= depth:
                if t_flag == 'EXACT': return t_val
                if t_flag == 'LOWER': alpha = max(alpha, t_val)
                elif t_flag == 'UPPER': beta = min(beta, t_val)
                if alpha >= beta: return t_val

        if time.time() -start_time > time_limit : raise TimeoutError()
        if state.is_done(): return 50000 + depth 
        if depth == 0: return self.evaluate_node(state, current_player_type)

        candidates= self.get_candidates(state.rep.env)

        self.total_branches += len(candidates)  #pour la sauvegarde
        self.search_calls +=1  #pour la sauvegarde
        
        # mise en place du tri des coups dans cet ordre : TT > killer > centralité
        killers= self._killer_moves[depth] if depth < len(self._killer_moves) else []
        tt_move= self._tt[board_hash][3] if board_hash in self._tt else None
        
        def sort_key(m) : #petite fonction de tri intermédiaire 
            if m ==tt_move : return 10000  #valeur plus grande pour tt, dans la meme logique qu'on a def en haut
            if m in killers: return 1000
            return self._center_weights.get(m , 0)
        candidates.sort(key=sort_key , reverse=True)

        best_val = -self.INF
        best_move = None
        next_player = "B" if current_player_type == "R" else "R"

        for move in candidates:
            new_state = state.apply_action(LightAction({"piece": current_player_type, "position": move}))
            val = -self.negamax(new_state, depth - 1, -beta, -alpha, next_player, start_time, time_limit)
            
            if val > best_val :
                best_val= val
                best_move= move
            alpha = max(alpha , val)
            if alpha >= beta :
                
                if depth <len(self._killer_moves) :
                    if self._killer_moves[depth][0] !=  move :
                        self._killer_moves[depth][1] = self._killer_moves[depth][0]
                        self._killer_moves[depth][0] =move
                break 

        flag = 'EXACT'
        if best_val <= alpha: flag = 'UPPER'
        elif best_val >= beta: flag = 'LOWER'

        self._tt[board_hash] = (depth, best_val, flag, best_move)
        
        return best_val
    


    def get_candidates(self, env):
        """ On réduit grace a cette fonction l'espace de recherche car on ne considère que les cases intéressantes:
        -les voisins ou des extremités des ponts potentiels qu'on a
        ça nous permet notamment de réduire le facteur de branchement (par rapport à si on comparait toutes les cases vides)
        """
        occupeee = env.keys()
        if not occupeee: return [(self._dims //2 , self._dims//2) ]
        candidates = set()

        for position in occupeee:
            # les voisins
            if position in self._neighbors_cache:
                for n in self._neighbors_cache[position]:
                    if n not in env: candidates.add(n)

            # et puis les ponts
            if position in self._bridges_cache:
                for bridge_end, _, _ in self._bridges_cache[position]:
                    if bridge_end not in env: candidates.add(bridge_end)

        return list(candidates)
    
    

    def get_hash(self, env, position_de_jeu):
        """
        => cette fonction nous génère une clé de hachage unique pour l etat actuel du plateau
        c'est cette clée qui est utilisée par la table de transpo du negamax avec alpha-beta

        arguments : env (dico pour l'environnement du plateau) et position_de_jeu pour le type de de pièce B ou R
        """

        r_pos= tuple(sorted([k for k,v in env.items()   if v.piece_type =='R']) )
        b_pos = tuple(sorted([k for k,v in env.items()   if v.piece_type =='B']) )
        
        return (r_pos, b_pos, position_de_jeu)
    
 ###################################################################################################################################""