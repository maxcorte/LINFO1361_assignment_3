from environment import TerrainType, AntPerception
from ant import AntAction, AntStrategy
from common import Direction

import random
from collections import deque


class NonCooperativeStrategy(AntStrategy):

    BFS_MAX_DEPTH = 800
    # Probabilité de tourner spontanément en exploration (cassage des
    # rectilignes pour ratisser un peu)
    RANDOM_TURN_PROB = 0.10

    def __init__(self):
        self.mem = {}

    def get_name(self) -> str:
        return "NonCooperative"

    def _M(self, ant_id):
        m = self.mem.get(ant_id)
        if m is None:
            m = {
                "pos": (0, 0),
                "visited": {(0, 0)},
                "walls": set(),
                "food": set(),
                "colony": {(0, 0)},
                "path": [],
                "goal": None,
                "goal_kind": None,
            }
            self.mem[ant_id] = m
        return m

    # ------------------------------------------------------------------
    def _scan(self, p: AntPerception, m):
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
                if (wx, wy) in m["food"]:
                    m["food"].discard((wx, wy))

    @staticmethod
    def _front_delta(direction):
        return Direction.get_delta(direction)

    def _can_move_forward(self, p: AntPerception) -> bool:
        ddx, ddy = self._front_delta(p.direction)
        cell = p.visible_cells.get((ddx, ddy))
        if cell is None:
            return False
        return cell != TerrainType.WALL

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

    # ------------------------------------------------------------------
    def _bfs(self, start, goals, walls, max_depth=None):
        """Plus court chemin de `start` (exclu) vers la cellule la plus
        proche dans `goals`. Cellules `walls` infranchissables ; cellules
        inconnues considérées libres."""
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
            ddx, ddy = self._front_delta(p.direction)
            m["walls"].add((ax + ddx, ay + ddy))
            m["path"] = []
            m["goal"] = None
            return AntAction.TURN_RIGHT

        return self._turn_action(p.direction, target_dir)

    def _explore(self, p: AntPerception, m):
        """Marche aléatoire avec inertie : avancer tant que possible,
        tourner sinon ; tourner spontanément avec une faible probabilité."""
        ax, ay = m["pos"]

        # Petite chance de tourner spontanément pour explorer latéralement
        if random.random() < self.RANDOM_TURN_PROB:
            return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])

        if self._can_move_forward(p):
            ddx, ddy = self._front_delta(p.direction)
            m["pos"] = (ax + ddx, ay + ddy)
            return AntAction.MOVE_FORWARD

        # Bloqué : enregistrer la case devant comme infranchissable et tourner
        ddx, ddy = self._front_delta(p.direction)
        m["walls"].add((ax + ddx, ay + ddy))
        return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])

    def decide_action(self, perception: AntPerception) -> AntAction:
        m = self._M(perception.ant_id)
        self._scan(perception, m)

        cur_terrain = perception.visible_cells.get((0, 0))

        # 1. PICK_UP
        if not perception.has_food and cur_terrain == TerrainType.FOOD:
            m["path"] = []
            m["goal"] = None
            return AntAction.PICK_UP_FOOD

        # 2. DROP
        if perception.has_food and cur_terrain == TerrainType.COLONY:
            m["path"] = []
            m["goal"] = None
            return AntAction.DROP_FOOD

        # 3. Cible connue ?
        if perception.has_food:
            target_set = m["colony"]
            kind = "home"
        else:
            target_set = m["food"]
            kind = "food"

        need_replan = (
            (not m["path"] or m["goal_kind"] != kind)
            and bool(target_set)
        ) or (
            m["goal"] is not None and m["goal"] not in target_set and target_set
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
            action = self._follow_path(perception, m)
            if action is not None:
                return action

        # 4. Pas de cible connue : marche aléatoire avec inertie
        m["path"] = []
        m["goal"] = None
        m["goal_kind"] = None
        return self._explore(perception, m)