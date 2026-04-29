from environment import TerrainType, AntPerception
from ant import AntAction, AntStrategy
from common import Direction

import random


class CooperativeStrategy(AntStrategy):

    DEPOSIT_INTERVAL = 3        # 1 dépôt tous les 3 steps (~33 % d'actions)
    RANDOM_TURN_PROB = 0.10     # tournants spontanés en exploration
    PHEROMONE_THRESHOLD = 0.3   # niveau minimal pour considérer un gradient
    UTURN_PENALTY = 0.05        # facteur multiplicatif si direction == arrière

    def __init__(self):
        self.state = {}

    def get_name(self) -> str:
        return "Cooperative"

    def _S(self, ant_id):
        s = self.state.get(ant_id)
        if s is None:
            # Décalage initial réparti pour ne pas synchroniser tous les dépôts
            s = {"since_deposit": random.randint(0, self.DEPOSIT_INTERVAL - 1)}
            self.state[ant_id] = s
        return s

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

    def _closest_visible(self, p: AntPerception, terrain_type):
        """(dx, dy) de la cellule du type donné la plus proche, ou None."""
        best = None
        best_dist = float("inf")
        for (dx, dy), terrain in p.visible_cells.items():
            if terrain != terrain_type:
                continue
            d = max(abs(dx), abs(dy))
            if 0 < d < best_dist:
                best_dist = d
                best = (dx, dy)
        return best

    def _step_toward_cell(self, p: AntPerception, target_dx, target_dy):
        """Direction unitaire à prendre pour avancer vers la cellule cible.
        Évite les murs adjacents si possible."""
        sx = 0 if target_dx == 0 else (1 if target_dx > 0 else -1)
        sy = 0 if target_dy == 0 else (1 if target_dy > 0 else -1)
        ideal = (sx, sy)

        # 1) tenter d'abord la diagonale parfaite
        ideal_dir = self._delta_to_direction(*ideal)
        if ideal_dir is not None:
            cell = p.visible_cells.get(ideal)
            if cell is None or cell != TerrainType.WALL:
                return ideal_dir

        # 2) sinon, chercher une direction allant globalement vers la cible
        candidates = []
        for d in Direction:
            ddx, ddy = Direction.get_delta(d)
            if (sx != 0 and ddx == sx) or (sy != 0 and ddy == sy):
                cell = p.visible_cells.get((ddx, ddy))
                if cell is not None and cell == TerrainType.WALL:
                    continue
                align = ddx * sx + ddy * sy
                candidates.append((align, d))
        if candidates:
            candidates.sort(key=lambda x: -x[0])
            return candidates[0][1]
        return None

    def _follow_pheromone(self, p: AntPerception):
        """Direction maximisant le score phéromone (somme pondérée par
        1/distance), avec pénalité demi-tour. Retourne None si aucun
        signal exploitable."""
        field = p.home_pheromone if p.has_food else p.food_pheromone
        if not field:
            return None

        cur_dx, cur_dy = self._front_delta(p.direction)
        scores = {d: 0.0 for d in Direction}

        # Accumuler les phéromones par direction quantisée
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

        # Pénalité : direction faisant demi-tour (cosine < -0.5)
        for d in Direction:
            ddx, ddy = Direction.get_delta(d)
            cos = ddx * cur_dx + ddy * cur_dy
            if cos < -0.5:  # > 135° d'écart
                scores[d] *= self.UTURN_PENALTY

        # Filtre : on ne va pas vers un mur connu
        for d in Direction:
            ddx, ddy = Direction.get_delta(d)
            cell = p.visible_cells.get((ddx, ddy))
            if cell == TerrainType.WALL:
                scores[d] = -1.0

        best_dir = max(scores, key=scores.get)
        if scores[best_dir] < self.PHEROMONE_THRESHOLD:
            return None
        return best_dir

    def _execute_move(self, p: AntPerception, target_dir):
        """Tourne ou avance pour atteindre `target_dir`."""
        if p.direction == target_dir:
            if self._can_move_forward(p):
                return AntAction.MOVE_FORWARD
            return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])
        return self._turn_action(p.direction, target_dir)

    def decide_action(self, p: AntPerception) -> AntAction:
        s = self._S(p.ant_id)
        cur = p.visible_cells.get((0, 0))

        # 1. PICK_UP / DROP — priorité absolue
        if not p.has_food and cur == TerrainType.FOOD:
            s["since_deposit"] = 0
            return AntAction.PICK_UP_FOOD
        if p.has_food and cur == TerrainType.COLONY:
            s["since_deposit"] = 0
            return AntAction.DROP_FOOD

        # 2. Dépôt phéromone périodique
        s["since_deposit"] += 1
        if s["since_deposit"] >= self.DEPOSIT_INTERVAL:
            s["since_deposit"] = 0
            return (
                AntAction.DEPOSIT_FOOD_PHEROMONE
                if p.has_food
                else AntAction.DEPOSIT_HOME_PHEROMONE
            )

        # 3. Cible visible directement ?
        target_terrain = TerrainType.COLONY if p.has_food else TerrainType.FOOD
        cell = self._closest_visible(p, target_terrain)
        if cell is not None:
            d = self._step_toward_cell(p, *cell)
            if d is not None:
                return self._execute_move(p, d)

        # 4. Suivre le gradient phéromonal
        gdir = self._follow_pheromone(p)
        if gdir is not None:
            return self._execute_move(p, gdir)

        # 5. Marche aléatoire avec inertie (pas de signal exploitable)
        if random.random() < self.RANDOM_TURN_PROB:
            return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])
        if self._can_move_forward(p):
            return AntAction.MOVE_FORWARD
        return random.choice([AntAction.TURN_LEFT, AntAction.TURN_RIGHT])