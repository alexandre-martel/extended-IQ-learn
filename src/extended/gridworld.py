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
class GridWorld:
    size: int = 5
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

    def __post_init__(self):
        self.A = len(ACTIONS)
        self.S = (self.size)**2
        
        self.P = self.build_P()
        self.R = self.build_R()
        self.p0 = self.build_p0()
        


    def idx(self, row, col):          
        return row * self.size + col
    
    def coords(self, s):
        return divmod(s,self.size)

    # Intermediate func to build P
    def next_state(self, s, a):
        if s == self.idx(self.goal[0], self.goal[1]):
            return s
        r, c = self.coords(s)
        dr, dc = ACTIONS[a]
        return self.idx(np.clip(r + dr, 0, self.size-1), np.clip(c + dc, 0, self.size-1))

    def build_P(self):
        P = np.zeros((self.S, self.A, self.S))
        for s in range(self.S):
            for a in range(self.A):
                P[s, a, self.next_state(s,a)] += 1 - self.slip
                for a2 in range(self.A):
                    P[s, a, self.next_state(s,a2)] += self.slip/self.A
        return P

    def state_reward(self):
        state_r = np.full(self.S, self.step_reward)
        state_r[self.idx(*self.goal)] = self.goal_reward
        for hole in self.holes:
            state_r[self.idx(*hole)] = self.hole_reward
        return state_r


    def build_R(self):
        R = np.repeat(self.state_reward()[:, None], self.A, axis=1)
        return R

    def build_p0(self):
        p0 = np.zeros(self.S)
        p0[self.idx(*self.start)] = 1
        return p0

    
