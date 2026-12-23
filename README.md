# Closed-Loop Motion Planner with a Safety Shield

An imitation-learned driving policy can look good open loop yet drift off its training
distribution once it controls the car. This project pairs a small behavior-cloning policy with
a hard safety shield and evaluates the combination in closed loop on real Argoverse 2 logs.

The policy (110,972 parameters, NumPy inference) predicts 3 s of ego waypoints. At each 10 Hz
tick the shield rolls the proposal through the bicycle model and checks kinematic limits,
collisions with constant-velocity traffic predictions, and drivable-area clearance. A safe
proposal passes unchanged; otherwise the shield picks a verified-safe candidate from a Frenet
lattice of braking and lateral-offset maneuvers, or falls back to a minimum-risk brake (MRM).

The simulator uses a bicycle-model ego and 6 s rollouts, with traffic replayed from the log
or braking reactively behind the ego. The benchmark uses 2,000 held-out test scenarios.

## Results

With log-replay traffic, the shield cuts the pure learned policy's collision rate from 23.75%
to 4.40% (81.5% relative) and its off-road rate from 13.05% to 0.15%, while progress rises
from 0.922 to 0.950. It also beats the rule-based IDM baseline.

![Side-by-side BEV rollouts](docs/figures/bev_side_by_side.png)

| Planner | Collision | At-fault | Off-road | Progress | Reactive collision | Reactive off-road | CPU p95 |
|---|---|---|---|---|---|---|---|
| Constant Velocity | 19.00% | 10.80% | 6.85% | 0.890 | 12.80% | 6.85% | 0.02 ms |
| Rule-Based | 13.80% | 3.75% | 0.70% | 0.801 | 6.05% | 0.70% | 1.26 ms |
| Pure Learned | 23.75% | 14.20% | 13.05% | 0.922 | 16.25% | 13.00% | 1.95 ms |
| Learned + Safety Shield | 4.40% | 1.15% | 0.15% | 0.950 | 2.55% | 0.20% | 8.02 ms |
| Logged Human AV | 1.40% | 0.40% | 0.25% | 1.007 | 1.35% | 0.25% | n/a |

The first four metric columns use log-replay traffic. Progress is the mean clipped route
progress over moving-reference scenarios.

```mermaid
flowchart LR
    A[AV2 log and map] --> B[Ego-centric features]
    B --> C[Learned policy]
    A --> D[Route centerline]
    D --> E[Rule-based IDM]
    C --> F{Safety shield checks}
    F -- safe --> G[Execute proposal]
    F -- unsafe --> H[Frenet lattice fallback]
    H -- no safe candidate --> I[MRM brake]
    G --> J[Bicycle ego in closed-loop sim]
    H --> J
    I --> J
    E --> J
    J -- next tick --> B
```

## Replay viewer

```bash
python3 -m http.server -d viewer 8000
```

Open `http://127.0.0.1:8000/` to replay eight curated test scenarios side by side, including
one shield failure case.

## Setup and tests

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e ".[dev]"
python scripts/download_av2_splits.py --out data/av2 --splits train dev test --threads 32
.venv/bin/python scripts/generate_figures.py
.venv/bin/ruff check .
.venv/bin/pytest
```

## Limitations

- Comfort is the clear trade-off: the comfort violation rate rises to 74.25%, from 21.45% for
  the pure learned policy, which fails the comfort part of gate G6. It stays below the logged
  human AV at 82.15%.
- The simulator is 2D and kinematic, with fixed box sizes and no perception noise.
- The shield's constant-velocity traffic predictions cannot anticipate turns or braking.
- At-fault collisions remain in 1.15% of test scenarios. In scenario 08 the shield keeps the
  ego on the road but slower, and the ego is hit from behind.
- Collisions remain above the logged human AV (1.40%).

Details: [technical report](docs/report.md) and [evaluation protocol](docs/protocol.md).

## License

Code license to be decided. Argoverse 2 data is released under CC BY-NC-SA 4.0 and is not
redistributed here.
