# LunarLander-v3 — Double DQN Agent

> A **Double DQN** agent trained on OpenAI Gymnasium's `LunarLander-v3` environment, consistently achieving **250+ average reward** (solved threshold) over 800 episodes.

---

## Results

| Metric | Value |
|---|---|
| Training Episodes | 800 |
| Best 100-Ep Average | 250+ |
| Environment | `LunarLander-v3` (Gymnasium) |
| Algorithm | Double Deep Q-Network (DDQN) |

> Result chart: `results/training_results.png`

---

## Project Structure

```
lunar_lander/
│
├── train.py          — Train the DDQN agent from scratch
├── evaluation.py     — Load checkpoint and watch the agent fly
│
├── agent.py          — Double DQN agent (policy net, target net, replay)
├── model.py          — Neural network: Linear(8→128→256→128→4)
├── replay_buffer.py  — Experience replay memory
│
├── checkpoints/      — Saved model checkpoints
│   ├── latest.pth            # Used by evaluation.py
│   └── checkpoint_ep*.pth    # Periodic snapshots every 50 episodes
│
└── results/
    └── training_results.png  # Reward curve with 100-ep moving average
```

---

## Setup

```bash
pip install gymnasium[box2d] torch matplotlib
```

---

## How to Run

```bash
# Train from scratch (800 episodes, GPU auto-detected)
python3 train.py

# Watch the trained agent land (opens a live window)
python3 evaluation.py
```

---

## How it Works

### State (What the agent sees) — 8 values
`[x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]`

### Actions — 4 discrete
`0=Do nothing  1=Fire left engine  2=Fire main engine  3=Fire right engine`

### Neural Network
```
State (8,)
    ↓
Linear(8→128) + ReLU
    ↓
Linear(128→256) + ReLU
    ↓
Linear(256→128) + ReLU
    ↓
Linear(128→4)  →  [Q(noop), Q(left), Q(main), Q(right)]
                        ↓
                    argmax → Action
```

### Double DQN
Uses two networks to prevent Q-value overestimation:
- **Policy Net** → picks the best action
- **Target Net** → evaluates how good that action actually is

Synced every 5 episodes via hard copy.
