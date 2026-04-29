from environment import TerrainType, AntPerception
from ant import AntAction, AntStrategy
from common import Direction

import random
from heapq import heappush, heappop


# Constantes module-level
_DIRECTIONS = list(Direction)
_DIRECTION_DELTAS = [Direction.get_delta(d) for d in _DIRECTIONS]
_DELTA_TO_DIR = {Direction.get_delta(d): d for d in _DIRECTIONS}

_T_EMPTY = TerrainType.EMPTY
_T_WALL = TerrainType.WALL
_T_COLONY = TerrainType.COLONY
_T_FOOD = TerrainType.FOOD

_A_MOVE = AntAction.MOVE_FORWARD
_A_LEFT = AntAction.TURN_LEFT
_A_RIGHT = AntAction.TURN_RIGHT
_A_PICK = AntAction.PICK_UP_FOOD
_A_DROP = AntAction.DROP_FOOD
_A_DEP_HOME = AntAction.DEPOSIT_HOME_PHEROMONE
_A_DEP_FOOD = AntAction.DEPOSIT_FOOD_PHEROMONE


class SmartStrategy(AntStrategy):

    ASTAR_MAX_NODES = 8000      # cap dur sur A* (filet de sécurité mémoire)
    DEPOSIT_INTERVAL = 20       # rare avec mémoire partagée
    RANDOM_TURN_PROB = 0.06
    PHEROMONE_THRESHOLD = 0.5
    UTURN_PENALTY = 0.05

    def __init__(self):
        # Carte partagée (toutes les fourmis ont le même repère origin=spawn)
        self.walls = set()
        self.food = set()
        self.colony = {(0, 0)}
        # État individuel minimal
        self.ant_state = {}

    def get_name(self) -> str:
        return "Smart"

    def _ant(self, ant_id):
        s = self.ant_state.get(ant_id)
        if s is None:
            bias = _DIRECTIONS[ant_id % 8]
            s = {
                "pos": (0, 0),
                "path": [],
                "goal": None,
                "goal_kind": None,
                "since_deposit": random.randint(0, self.DEPOSIT_INTERVAL - 1),
                "explore_bias": bias,
                "init_orient_done": False,
            }
            self.ant_state[ant_id] = s
        return s

    def _scan(self, p: AntPerception, pos):
        """Met à jour la carte partagée à partir de la perception."""
        ax, ay = pos
        cells = p.visible_cells
        cur = cells.get((0, 0))
        if cur is _T_COLONY:
            self.colony.add(pos)
        elif cur is _T_FOOD:
            self.food.add(pos)

        walls = self.walls
        food = self.food
        colony = self.colony

        for (dx, dy), terrain in cells.items():
            if dx == 0 and dy == 0:
                continue
            cell = (ax + dx, ay + dy)
            if terrain is _T_WALL:
                walls.add(cell)
                food.discard(cell)
            elif terrain is _T_FOOD:
                food.add(cell)
            elif terrain is _T_COLONY:
                colony.add(cell)
            elif terrain is _T_EMPTY:
                food.discard(cell)

    @staticmethod
    def _can_move_forward(p: AntPerception) -> bool:
        ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
        cell = p.visible_cells.get((ddx, ddy))
        return cell is not None and cell is not _T_WALL

    @staticmethod
    def _turn_action(current, target):
        diff = (target.value - current.value) % 8
        if diff == 0:
            return None
        return _A_RIGHT if diff <= 4 else _A_LEFT

    def _astar(self, start, goals, walls):
        """A* sur grille 8-connectée à coût uniforme, heuristique Chebyshev
        (= distance exacte sans obstacles → admissible et tight). Cap dur
        sur le nombre de nœuds pour éviter toute explosion mémoire."""
        if not goals:
            return None
        if start in goals:
            return []

        # Pré-calcul des goals pour l'heuristique
        goal_list = list(goals)

        def h(px, py):
            best = 1 << 30
            for gx, gy in goal_list:
                ax = px - gx
                if ax < 0:
                    ax = -ax
                ay = py - gy
                if ay < 0:
                    ay = -ay
                d = ax if ax > ay else ay
                if d < best:
                    best = d
            return best

        sx, sy = start
        open_heap = [(h(sx, sy), 0, start)]
        came_from = {start: None}
        g_score = {start: 0}
        deltas = _DIRECTION_DELTAS
        max_nodes = self.ASTAR_MAX_NODES
        nodes = 0

        while open_heap:
            _, g, cur = heappop(open_heap)
            if cur in goals:
                path = []
                node = cur
                while came_from[node] is not None:
                    path.append(node)
                    node = came_from[node]
                path.reverse()
                return path

            if g > g_score[cur]:
                continue  # entrée obsolète du heap

            nodes += 1
            if nodes > max_nodes:
                return None

            cx, cy = cur
            new_g = g + 1
            for dx, dy in deltas:
                nb = (cx + dx, cy + dy)
                if nb in walls:
                    continue
                old_g = g_score.get(nb)
                if old_g is None or new_g < old_g:
                    g_score[nb] = new_g
                    came_from[nb] = cur
                    heappush(open_heap, (new_g + h(nb[0], nb[1]), new_g, nb))
        return None

    def _follow_path(self, p: AntPerception, s):
        path = s["path"]
        if not path:
            return None

        ax, ay = s["pos"]
        nxt = path[0]
        dx, dy = nxt[0] - ax, nxt[1] - ay
        if dx > 1 or dx < -1 or dy > 1 or dy < -1 or (dx == 0 and dy == 0):
            s["path"] = []
            s["goal"] = None
            return None

        target_dir = _DELTA_TO_DIR.get((dx, dy))
        if target_dir is None:
            s["path"] = []
            return None

        if p.direction is target_dir:
            if self._can_move_forward(p):
                path.pop(0)
                s["pos"] = nxt
                return _A_MOVE
            ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
            self.walls.add((ax + ddx, ay + ddy))
            s["path"] = []
            s["goal"] = None
            return _A_RIGHT

        return self._turn_action(p.direction, target_dir)

    def _follow_pheromone(self, p: AntPerception):
        field = p.home_pheromone if p.has_food else p.food_pheromone
        if not field:
            return None

        cur_dx, cur_dy = _DIRECTION_DELTAS[p.direction.value]
        scores = [0.0] * 8
        delta_to_dir = _DELTA_TO_DIR

        for (dx, dy), value in field.items():
            if value <= 0 or (dx == 0 and dy == 0):
                continue
            adx = -dx if dx < 0 else dx
            ady = -dy if dy < 0 else dy
            dist = adx if adx > ady else ady
            sx = 0 if dx == 0 else (1 if dx > 0 else -1)
            sy = 0 if dy == 0 else (1 if dy > 0 else -1)
            d = delta_to_dir.get((sx, sy))
            if d is not None:
                scores[d.value] += value / dist

        # Pénalité demi-tour + filtre murs adjacents
        cells = p.visible_cells
        for d in _DIRECTIONS:
            ddx, ddy = _DIRECTION_DELTAS[d.value]
            cos = ddx * cur_dx + ddy * cur_dy
            if cos < -0.5:
                scores[d.value] *= self.UTURN_PENALTY
            cell = cells.get((ddx, ddy))
            if cell is _T_WALL:
                scores[d.value] = -1.0

        best_idx = 0
        best_score = scores[0]
        for i in range(1, 8):
            if scores[i] > best_score:
                best_score = scores[i]
                best_idx = i
        if best_score < self.PHEROMONE_THRESHOLD:
            return None
        return _DIRECTIONS[best_idx]

    def _execute_dir(self, p: AntPerception, s, target_dir):
        if p.direction is target_dir:
            if self._can_move_forward(p):
                ax, ay = s["pos"]
                ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
                s["pos"] = (ax + ddx, ay + ddy)
                return _A_MOVE
            ax, ay = s["pos"]
            ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
            self.walls.add((ax + ddx, ay + ddy))
            return _A_RIGHT if random.random() < 0.5 else _A_LEFT
        return self._turn_action(p.direction, target_dir)

    def _explore(self, p: AntPerception, s):
        ax, ay = s["pos"]
        if not s["init_orient_done"]:
            if p.direction is not s["explore_bias"]:
                return self._turn_action(p.direction, s["explore_bias"])
            s["init_orient_done"] = True

        if random.random() < self.RANDOM_TURN_PROB:
            return _A_RIGHT if random.random() < 0.5 else _A_LEFT

        if self._can_move_forward(p):
            ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
            s["pos"] = (ax + ddx, ay + ddy)
            return _A_MOVE

        ddx, ddy = _DIRECTION_DELTAS[p.direction.value]
        self.walls.add((ax + ddx, ay + ddy))
        return _A_RIGHT if random.random() < 0.5 else _A_LEFT

    def decide_action(self, p: AntPerception) -> AntAction:
        s = self._ant(p.ant_id)
        self._scan(p, s["pos"])

        cur_terrain = p.visible_cells.get((0, 0))

        # 1. PICK_UP / DROP — priorité absolue
        if cur_terrain is _T_FOOD and not p.has_food:
            s["path"] = []
            s["goal"] = None
            s["since_deposit"] = 0
            return _A_PICK
        if cur_terrain is _T_COLONY and p.has_food:
            s["path"] = []
            s["goal"] = None
            s["since_deposit"] = 0
            return _A_DROP

        # 2. Dépôt phéromone périodique (rare)
        s["since_deposit"] += 1
        if s["since_deposit"] >= self.DEPOSIT_INTERVAL:
            s["since_deposit"] = 0
            return _A_DEP_FOOD if p.has_food else _A_DEP_HOME

        # 3. A* sur la mémoire partagée
        target_set = self.colony if p.has_food else self.food
        kind = "home" if p.has_food else "food"

        path = s["path"]
        goal = s["goal"]
        need_replan = False
        if target_set:
            if not path or s["goal_kind"] != kind:
                need_replan = True
            elif goal is not None and goal not in target_set:
                need_replan = True

        if need_replan:
            new_path = self._astar(s["pos"], target_set, self.walls)
            if new_path:
                s["path"] = new_path
                s["goal"] = new_path[-1]
                s["goal_kind"] = kind
            else:
                s["path"] = []
                s["goal"] = None
                s["goal_kind"] = None

        if s["path"] and s["goal_kind"] == kind:
            action = self._follow_path(p, s)
            if action is not None:
                return action

        # 4. Fallback : gradient phéromonal
        gdir = self._follow_pheromone(p)
        if gdir is not None:
            return self._execute_dir(p, s, gdir)

        # 5. Dernier recours : exploration biaisée
        s["path"] = []
        s["goal"] = None
        s["goal_kind"] = None
        return self._explore(p, s)