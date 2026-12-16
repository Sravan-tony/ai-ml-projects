# AI Snake Game (Manual, Path Solver & Q-Learning)

**Level:** Intermediate

Pygame snake with three modes: play yourself, a BFS path solver that also checks it can still reach its tail, and a tabular Q-learning agent that learns from scratch (11-feature state).

## Setup
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Files
- `snake.py`

## Run
```bash
python snake.py manual
python snake.py bfs
python snake.py qlearn 2000
```
