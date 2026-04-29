from environment import TerrainType, AntPerception
from ant import AntAction, AntStrategy
from common import Direction

import random
from collections import deque


class SmartStrategy(AntStrategy):

    BFS_MAX_DEPTH = 2000        # large pour les grands environnements (150x150)
    DEPOSIT_INTERVAL = 5        # 1 dépôt tous les 5 steps (~20 % d'actions)
    RANDOM_TURN_PROB = 0.06     # exploration moins erratique grâce à la mémoire
    PHEROMONE_THRESHOLD = 0.5
    UTURN_PENALTY = 0.05

    def __init__(self):
        self.mem = {}

    def get_name(self) -> str:
        return "Smart"

    def _M(self, ant_id):
        m = self.mem.get(ant_id)
        if m is None:
            # Direction préférée pour la sortie initiale, basée sur l'id :
            # les 8 fourmis successives prennent les 8 directions cardinales.
            bias_dir = list(Direction)[ant_id % 8]
            m = {
                "pos": (0, 0),
                "visited": {(0, 0)},
                "walls": set(),
                "food": set(),
                "colony": {(0, 0)},
                "path": [],
                "goal": None,
                "goal_kind": None,
                "since_deposit": random.randint(0, self.DEPOSIT_INTERVAL - 1),
                "explore_bias": bias_dir,
                "init_orient_done": False,
            }
            self.mem[ant_id] = m
        return m

    def _scan(self, p: AntPerception, m):
        """Mise à jour de la mémoire avec la perception courante."""
        ax, ay = m["pos"]
        m["visited"].add((ax, ay))

        cur = p.visible_cells.get((0, 0))
        if cur == TerrainType.COLONY:
            m["colony"].add((ax, ay))
        elif cur == TerrainType.FOOD:
            m["food"].add((ax, ay))

        for (dx, dy), terrain in p.visible_cells.items():
            if dx == 0 and dy == 0:
                continue
            wx, wy = ax + dx, ay + dy
            if terrain == TerrainType.WALL:
                m["walls"].add((wx, wy))
                m["food"].discard((wx, wy))
            elif terrain == TerrainType.FOOD:
                m["food"].add((wx, wy))
            elif terrain == TerrainType.COLONY:
                m["colony"].add((wx, wy))
            elif terrain == TerrainType.EMPTY:
                # Une food connue qui s'est avérée vide a été retirée
                if (wx, wy) in m["food"]:
                    m["food"].discard((wx, wy))

    @staticmethod
    def _front_delta(direction):
        return Direction.get_delta(direction)

    def _can_move_forward(self, p: AntPerception) -> bool:
        ddx, ddy = self._front_delta(p.direction)
        cell = p.visible_cells.get((ddx, ddy))
        return cell is not None and cell != TerrainType.WALL

    @staticmethod
    def _delta_to_direction(dx, dy):
        sx = 0 if dx == 0 else (1 if dx > 0 else -1)
        sy = 0 if dy == 0 else (1 if dy > 0 else -1)
        for d in Direction:
            if Direction.get_delta(d) == (sx, sy):
                return d
        return None

    @staticmethod
    def _turn_action(current, target):
        diff = (target.value - current.value) % 8
        if diff == 0:
            return None
        return AntAction.TURN_RIGHT if diff <= 4 else AntAction.TURN_LEFT

    def _bfs(self, start, goals, walls, max_depth=None):
        """Plus court chemin de `start` vers la cellule la plus proche
        de `goals`. Cellules `walls` infranchissables ; cellules inconnues
        considérées libres (optimiste, comme un planificateur D* simplifié)."""
        if not goals:
            return None
        if start in goals:
            return []
        if max_depth is None:
            max_depth = self.BFS_MAX_DEPTH

        parent = {start: None}
        depth = {start: 0}
        q = deque([start])
        deltas = [Direction.get_delta(d) for d in Direction]

        while q:
            cur = q.popleft()
            if depth[cur] >= max_depth:
                continue
            cx, cy = cur
            for dx, dy in deltas:
                nb = (cx + dx, cy + dy)
                if nb in parent or nb in walls:
                    continue
                parent[nb] = cur
                depth[nb] = depth[cur] + 1
                if nb in goals:
                    path = []
                    node = nb
                    while parent[node] is not None:
                        path.append(node)
                        node = parent[node]
                    path.reverse()
                    return path
                q.append(nb)
        return None

    def _follow_path(self, p: AntPerception, m):
        path = m["path"]
        if not path:
            return None

        ax, ay = m["pos"]
        nxt = path[0]
        dx, dy = nxt[0] - ax, nxt[1] - ay
        if abs(dx) > 1 or abs(dy) > 1 or (dx == 0 and dy == 0):
            m["path"] = []
            m["goal"] = None
            return None

        target_dir = self._delta_to_direction(dx, dy)
        if target_dir is None:
            m["path"] = []
            return None

        if p.direction == target_dir:
            if self._can_move_forward(p):
                m["path"].pop(0)
                m["pos"] = nxt
                return AntAction.MOVE_FORWARD
            # Mur découvert : oublier le chemin et retenter via BFS au prochain step
            ddx, ddy = self._front_delta(p.direction)
            m["walls"].add((ax + ddx, ay + ddy))
            m["path"] = []
            m["goal"] = None
            return AntAction.TURN_RIGHT

        return self._turn_action(p.direction, target_dir)

    def _follow_pheromone(self, p: AntPerception):
        """Direction maximisant le score phéromone, utile quand la mémoire
        n'a pas encore d'objectif connu."""
        field = p.home_pheromone if p.has_food else p.food_pheromone
        if not field:
            return None

        cur_dx, cur_dy = self._front_delta(p.direction)
        scores = {d: 0.0 for d in Direction}

        for (dx, dy), value in field.items():
            if value <= 0 or (dx == 0 and dy == 0):
                continue
            dist = max(abs(dx), abs(dy))
            sx = 0 if dx == 0 else (1 if dx > 0 else -1)
            sy = 0 if dy == 0 else (1 if dy > 0 else -1)
            for d in Direction:
                ddx, ddy = Direction.get_delta(d)
                if (ddx, ddy) == (sx, sy):
                    scores[d] += value / dist
                    break

        for d in Direction:
            ddx, ddy = Direction.get_delta(d)
            cos = ddx * cur_dx + ddy * cur_dy
            if cos < -0.5:
                scores[d] *= self.UTURN_PENALTY
            cell = p.visible_cells.get((ddx, ddy))
            if cell == TerrainType.WALL:
                scores[d] = -1.0

        best_dir = max(scores, key=scores.get)
        if scores[best_dir] < self.PHEROMONE_THRESHOLD:
            return None
        return best_dir

    def _execute_dir(self, p: AntPerception, m, target_dir):
        """Aller dans target_dir : tourner si besoin, sinon avancer."""
        if p.direction == target_dir:
            if self._can_move_forward(p):
                ax, ay = m["pos"]
                ddx, ddy = self._front_delta(p.direction)
                m["pos"] = (ax + ddx, ay + ddy)
                return AntAction.MOVE_FORWARD
            ax, ay = m["pos"]
            ddx, ddy = self._front_delta(p.direction)
            m["walls"].add((ax + ddx, ay + ddy))
            return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])
        return self._turn_action(p.direction, target_dir)

    def _explore(self, p: AntPerception, m):
        """Marche aléatoire avec inertie ; au début, on s'oriente vers
        sa direction de biais pour disperser les fourmis."""
        ax, ay = m["pos"]

        # Phase d'orientation initiale
        if not m["init_orient_done"]:
            if p.direction != m["explore_bias"]:
                return self._turn_action(p.direction, m["explore_bias"])
            m["init_orient_done"] = True

        # Tournant aléatoire occasionnel
        if random.random() < self.RANDOM_TURN_PROB:
            return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])

        if self._can_move_forward(p):
            ddx, ddy = self._front_delta(p.direction)
            m["pos"] = (ax + ddx, ay + ddy)
            return AntAction.MOVE_FORWARD

        # Bloqué : marquer le mur et tourner
        ddx, ddy = self._front_delta(p.direction)
        m["walls"].add((ax + ddx, ay + ddy))
        return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])

    def decide_action(self, p: AntPerception) -> AntAction:
        m = self._M(p.ant_id)
        self._scan(p, m)

        cur = p.visible_cells.get((0, 0))

        # 1. PICK_UP / DROP — priorité absolue
        if not p.has_food and cur == TerrainType.FOOD:
            m["path"] = []
            m["goal"] = None
            m["since_deposit"] = 0
            return AntAction.PICK_UP_FOOD
        if p.has_food and cur == TerrainType.COLONY:
            m["path"] = []
            m["goal"] = None
            m["since_deposit"] = 0
            return AntAction.DROP_FOOD

        # 2. Dépôt phéromone périodique (aide les autres fourmis)
        m["since_deposit"] += 1
        if m["since_deposit"] >= self.DEPOSIT_INTERVAL:
            m["since_deposit"] = 0
            return (
                AntAction.DEPOSIT_FOOD_PHEROMONE
                if p.has_food
                else AntAction.DEPOSIT_HOME_PHEROMONE
            )

        # 3. Plan BFS sur la mémoire
        target_set = m["colony"] if p.has_food else m["food"]
        kind = "home" if p.has_food else "food"

        need_replan = (
            (not m["path"] or m["goal_kind"] != kind) and bool(target_set)
        ) or (
            m["goal"] is not None and m["goal"] not in target_set and bool(target_set)
        )

        if need_replan:
            path = self._bfs(m["pos"], target_set, m["walls"])
            if path:
                m["path"] = path
                m["goal"] = path[-1]
                m["goal_kind"] = kind
            else:
                m["path"] = []
                m["goal"] = None
                m["goal_kind"] = None

        if m["path"] and m["goal_kind"] == kind:
            action = self._follow_path(p, m)
            if action is not None:
                return action

        # 4. Suivre le gradient phéromonal (cible non encore mémorisée)
        gdir = self._follow_pheromone(p)
        if gdir is not None:
            return self._execute_dir(p, m, gdir)

        # 5. Exploration biaisée
        m["path"] = []
        m["goal"] = None
        m["goal_kind"] = None
        return self._explore(p, m)