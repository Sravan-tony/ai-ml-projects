"""python snake.py manual | bfs | qlearn [episodes]"""
import random
import sys
from collections import deque

import numpy as np
import pygame

W, H, CELL = 20, 20, 24
DIRS = [(1, 0), (0, 1), (-1, 0), (0, -1)]      # right, down, left, up (clockwise)


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.snake = deque([(W // 2, H // 2), (W // 2 - 1, H // 2), (W // 2 - 2, H // 2)])
        self.dir = 0
        self.score, self.steps = 0, 0
        self.place_food()

    def place_food(self):
        free = [(x, y) for x in range(W) for y in range(H) if (x, y) not in self.snake]
        self.food = random.choice(free) if free else None

    def collides(self, p):
        return not (0 <= p[0] < W and 0 <= p[1] < H) or p in list(self.snake)[:-1]

    def step(self, d):
        if (d + 2) % 4 != self.dir:
            self.dir = d
        hx, hy = self.snake[0]
        new = (hx + DIRS[self.dir][0], hy + DIRS[self.dir][1])
        self.steps += 1
        if self.collides(new) or self.steps > 100 * len(self.snake):
            return -10, True
        self.snake.appendleft(new)
        if new == self.food:
            self.score += 1
            self.steps = 0
            self.place_food()
            return 10, self.food is None
        self.snake.pop()
        return 0, False

    # ---- features for Q-learning ----
    def state(self):
        hx, hy = self.snake[0]
        danger = [self.collides((hx + DIRS[(self.dir + t) % 4][0], hy + DIRS[(self.dir + t) % 4][1]))
                  for t in (0, 1, 3)]                         # straight, right, left
        dirs = [self.dir == i for i in range(4)]
        fx, fy = self.food
        food = [fx < hx, fx > hx, fy < hy, fy > hy]
        return tuple(int(v) for v in danger + dirs + food)


def bfs(game, start, goal, body):
    q, prev = deque([start]), {start: None}
    while q:
        cur = q.popleft()
        if cur == goal:
            path = []
            while prev[cur] is not None:
                path.append(cur)
                cur = prev[cur]
            return path[::-1]
        for dx, dy in DIRS:
            n = (cur[0] + dx, cur[1] + dy)
            if n not in prev and 0 <= n[0] < W and 0 <= n[1] < H and n not in body:
                prev[n] = cur
                q.append(n)
    return None


def bfs_move(game):
    head, body = game.snake[0], set(list(game.snake)[:-1])
    path = bfs(game, head, game.food, body)
    if path:
        # safety: after eating, can the head still reach the tail?
        sim = deque(path[::-1][:len(game.snake)] + list(game.snake))
        sim = deque(list(sim)[:len(game.snake) + 1])
        if bfs(game, sim[0], sim[-1], set(list(sim)[1:-1])) is not None or len(path) == 1:
            nxt = path[0]
            return DIRS.index((nxt[0] - head[0], nxt[1] - head[1]))
    tail_path = bfs(game, head, game.snake[-1], body)          # otherwise chase the tail
    if tail_path:
        nxt = tail_path[0]
        return DIRS.index((nxt[0] - head[0], nxt[1] - head[1]))
    for d in range(4):                                          # any safe move
        n = (head[0] + DIRS[d][0], head[1] + DIRS[d][1])
        if not game.collides(n) and (d + 2) % 4 != game.dir:
            return d
    return game.dir


def train_q(episodes):
    q = np.zeros((2 ** 11, 3))
    idx = lambda s: int("".join(map(str, s)), 2)
    g, eps, best = Game(), 1.0, 0
    for ep in range(episodes):
        g.reset()
        s, done = g.state(), False
        while not done:
            a = random.randrange(3) if random.random() < eps else int(q[idx(s)].argmax())
            turn = (0, 1, 3)[a]
            r, done = g.step((g.dir + turn) % 4)
            s2 = g.state() if not done else s
            q[idx(s), a] += 0.1 * (r + 0.9 * q[idx(s2)].max() * (not done) - q[idx(s), a])
            s = s2
        eps = max(0.01, eps * 0.995)
        best = max(best, g.score)
        if ep % 100 == 0:
            print(f"episode {ep} score {g.score} best {best} eps {eps:.2f}")
    np.save("qtable.npy", q)
    return q


def play(mode, q=None):
    pygame.init()
    screen = pygame.display.set_mode((W * CELL, H * CELL))
    font, clock, g = pygame.font.SysFont(None, 28), pygame.time.Clock(), Game()
    keys = {pygame.K_RIGHT: 0, pygame.K_DOWN: 1, pygame.K_LEFT: 2, pygame.K_UP: 3}
    move = g.dir
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                return
            if e.type == pygame.KEYDOWN and e.key in keys:
                move = keys[e.key]
        if mode == "bfs":
            move = bfs_move(g)
        elif mode == "qlearn":
            s = g.state()
            move = (g.dir + (0, 1, 3)[int(q[int("".join(map(str, s)), 2)].argmax())]) % 4
        _, done = g.step(move)
        if done:
            print("score:", g.score)
            g.reset()
            move = g.dir
        screen.fill((20, 20, 20))
        for i, (x, y) in enumerate(g.snake):
            pygame.draw.rect(screen, (0, 200 if i else 255, 80), (x * CELL, y * CELL, CELL - 1, CELL - 1))
        if g.food:
            pygame.draw.rect(screen, (220, 40, 40), (g.food[0] * CELL, g.food[1] * CELL, CELL - 1, CELL - 1))
        screen.blit(font.render(f"{mode}  score {g.score}", True, (255, 255, 255)), (8, 6))
        pygame.display.flip()
        clock.tick(10 if mode == "manual" else 30)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "manual"
    if mode == "qlearn":
        play(mode, train_q(int(sys.argv[2]) if len(sys.argv) > 2 else 2000))
    else:
        play(mode)
