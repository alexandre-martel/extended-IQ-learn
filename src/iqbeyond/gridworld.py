import numpy as np
from dataclasses import dataclass, field



ACTIONS = {
    0: (-1, 0),   # up
    1: (1, 0),    # down
    2: (0, -1),   # left
    3: (0, 1),    # right
    4: (0, 0),    # stay
}
ACTION_NAMES = ["up", "down", "left", "right", "stay"]


@dataclass
class GrimWorld:
    size:5
    start: tuple = (4, 0)
    goal: tuple = (0, 4)
    holes: tuple = ((2,2), (1,3))
    slip: float = 0.0
    step_reward: float = -1.0
    goal_reward: float = 10.0
    hole_reward: float = -10.0

    P: np.ndarray = field(init=False)
    R: np.ndarray = field(init=False)
    p0: np.ndarray = field(init=False)

    def idx(self, row, col):          
        return row * 5 + col
    def coords(self, s):
        return divmod(s,5)