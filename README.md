# Closed-Loop Motion Planner with a Safety Shield

An imitation-learned driving policy can look good open loop yet drift off its training
distribution once it controls the car. This project pairs a small behavior-cloning policy with
a hard safety shield and evaluates the combination in closed loop on real Argoverse 2 logs.

![Scenario 01: Pure Learned hits the lead vehicle at 5.6 s, while Learned + Safety Shield brakes and stops behind it](docs/figures/readme_hero.gif)

**Watch the 5-minute explainer.** Captions (.srt) are included in the release.

[![Shield-av explainer video: AI alone hits the car ahead, while AI with the safety shield stops](docs/figures/explainer_thumbnail.jpg)](https://github.com/rao305/shield-av/releases/download/explainer-video/shield-av-explainer.mp4)

The policy (110,972 parameters, NumPy inference) predicts 3 s of ego waypoints. At each 10 Hz
tick the shield rolls the proposal through the bicycle model and checks kinematic limits,
collisions with constant-velocity traffic predictions, and drivable-area clearance. A safe
proposal passes unchanged; otherwise the shield picks a verified-safe candidate from a Frenet
lattice of braking and lateral-offset maneuvers, or falls back to a minimum-risk brake (MRM).

The simulator uses a bicycle-model ego and 6 s rollouts, with traffic replayed from the log
or braking reactively behind the ego. The benchmark uses 2,000 held-out test scenarios.

## Closed-Loop Demos

Side-by-side replays of held-out Argoverse 2 test scenarios (log-replay traffic): Pure Learned
on the left, Learned + Safety Shield on the right. The dotted line ahead of the ego is its
executed path over the next 1.5 s, and amber path segments mark shield interventions.

![Scenario 04: Pure Learned leaves the drivable area at 3.1 s, while Learned + Safety Shield stays in the lane](docs/figures/replay_offroad_prevented.gif)

*Scenario 04 (Washington, DC): Pure Learned drifts off the drivable area at 3.1 s; the shield (amber) keeps the ego inside the lane.*

## Leaderboard

### Open-Loop Evaluation Leaderboard

Argoverse 2 `dev` split, N = 1,000 scenarios. The policy predicts 3.0 s; its 3.0 to 6.0 s
positions are extrapolated at the velocity of its last two waypoints.

| Planner | ADE @ 3.0 s (m) | FDE @ 3.0 s (m) | ADE @ 6.0 s (m) | FDE @ 6.0 s (m) |
|---|---|---|---|---|
| Constant Velocity | 0.884 | 2.406 | 3.093 | 8.413 |
| Learned Policy | **0.302** | **0.929** | **1.492** | **4.750** |

### Closed-Loop Evaluation Leaderboard

Argoverse 2 `test` split, N = 2,000 held-out scenarios. Progress is the mean clipped route
progress over moving-reference scenarios. CPU p95 is single-process planner latency per tick
over all 2,000 test scenarios.

| Traffic | Planner | Collision | At-fault | Off-road | Progress | CPU p95 |
|---|---|---|---|---|---|---|
| Log-replay | Constant Velocity | 19.00% | 10.80% | 6.85% | 89.03% | 0.02 ms |
| Log-replay | Rule-Based (IDM/Frenet) | 13.80% | 3.75% | 0.70% | 80.14% | 1.28 ms |
| Log-replay | Pure Learned | 23.75% | 14.20% | 13.05% | 92.23% | 1.98 ms |
| Log-replay | **Learned + Safety Shield** | **4.40%** | **1.15%** | **0.15%** | **95.00%** | 8.22 ms |
| Log-replay | Logged Human AV (reference) | 1.40% | 0.40% | 0.25% | 100.69% | n/a |
| Reactive IDM | Constant Velocity | 12.80% | 10.80% | 6.85% | 89.03% | 0.02 ms |
| Reactive IDM | Rule-Based (IDM/Frenet) | 6.05% | 3.95% | 0.70% | 80.29% | 1.28 ms |
| Reactive IDM | Pure Learned | 16.25% | 14.30% | 13.00% | 92.22% | 1.99 ms |
| Reactive IDM | **Learned + Safety Shield** | **2.55%** | **1.15%** | **0.20%** | **91.71%** | 8.15 ms |
| Reactive IDM | Logged Human AV (reference) | 1.35% | 0.40% | 0.25% | 100.69% | n/a |

With log-replay traffic, the shield cuts the pure learned policy's collision rate from 23.75%
to 4.40% (81.5% relative) and its off-road rate from 13.05% to 0.15%, while progress rises
from 92.23% to 95.00%. It also beats the rule-based IDM baseline. Shielded latency stays well
under the 20 ms per tick budget.

![Side-by-side BEV rollouts at the critical moment](docs/figures/bev_side_by_side.png)

## How it works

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
.venv/bin/python scripts/make_gifs.py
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
