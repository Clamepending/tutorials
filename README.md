# Isaac Lab Quick Start Tutorials

A 7-part tutorial series (00–06) to go from zero to training robot arm policies.

## Setup

```bash
cd ~/robotics/tutorials

# First time only: install deps
uv sync
uv pip install --preview-features extra-build-dependencies \
    -e ~/IsaacLab/source/isaaclab \
    -e ~/IsaacLab/source/isaaclab_assets \
    -e ~/IsaacLab/source/isaaclab_tasks \
    -e ~/IsaacLab/source/isaaclab_rl
```

## The Tutorials

Run everything from `~/robotics/tutorials`:

### 00 - Explore the UI
Launch a persistent scene and connect from your laptop to explore the Isaac Sim viewport.
```bash
uv run 00_explore_ui.py --livestream 2
```
Then on your laptop, SSH tunnel port 8011 and open it in your browser:
```bash
ssh -L 8011:localhost:8011 cthulhu1
# Open http://localhost:8011
```

### 01 - Hello Sim
Drop two cubes onto a ground plane. Learn the basic sim structure.
```bash
uv run 01_hello_sim.py --headless
```
streamed UI over ssh:
```bash
uv run 01_hello_sim.py --livestream 2
```

### 02 - Spawn a Franka Robot
Load a Franka Panda arm on a table and wiggle its joints.
```bash
uv run 02_spawn_franka.py --headless
```

### 03 - Franka Reach as a Gym Env
Use the pre-built reach task as a Gymnasium environment.
Run with random actions to see the obs/action/reward interface.
```bash
uv run 03_franka_reach_env.py --headless --num_envs 16
```

### 04 - Train a Reach Policy
Train a neural network (PPO) to make the Franka reach target positions.
```bash
uv run 04_train_franka_reach.py --headless --num_envs 256
```

### 05 - Play Back the Trained Policy
Load the trained checkpoint and watch the robot work.
```bash
uv run 05_play_policy.py --headless --enable_cameras --video
```

### 06 - SO-ARM101 Reach (Custom Robot)
Load a low-cost SO-ARM101 arm, wiggle it, then train it to reach a target.
```bash
# Demo: wiggle the arm
uv run 06_so_arm101_reach.py --headless --mode demo --enable_cameras --video

# Train a reach policy
uv run 06_so_arm101_reach.py --headless --mode train --num_envs 256

# Play back the trained policy
uv run 06_so_arm101_reach.py --headless --mode play
```

## Recording Video (Headless)

Add `--enable_cameras --video` to record mp4 files:
```bash
uv run 02_spawn_franka.py --headless --enable_cameras --video --video_length 300
```

Videos save to `videos/`. Pull to your laptop:
```bash
scp cthulhu1:~/robotics/tutorials/videos/*.mp4 .
```

## Monitoring Training

```bash
uv run tensorboard --logdir logs --bind_all --port 6006
```

## Key Concepts

- **AppLauncher**: Must boot BEFORE importing sim modules. Starts Omniverse.
- **SimulationContext**: Controls physics stepping (dt, gravity, GPU).
- **Articulation**: A robot with joints (Franka, UR10, etc.).
- **Gymnasium env**: Standard RL interface (obs, action, reward, done).
- **rsl_rl / PPO**: RL algorithm that learns from parallel environments.

## Available Robot Arm Tasks

```
Isaac-Reach-Franka-v0          - reach a target pose
Isaac-Lift-Cube-Franka-v0      - pick up a cube
Isaac-Open-Drawer-Franka-v0    - open a cabinet drawer
Isaac-Stack-Cube-Franka-v0     - stack 3 cubes
Isaac-Reach-UR10-v0            - UR10 reach
```

## File Layout

```
~/robotics/tutorials/           <- this git repo
  00_explore_ui.py              - explore the UI via livestream
  01_hello_sim.py               - basic scene
  02_spawn_franka.py            - robot spawning + control
  03_franka_reach_env.py        - gym environment
  04_train_franka_reach.py      - PPO training
  05_play_policy.py             - play trained policy
  06_so_arm101_reach.py         - custom robot (SO-ARM101) reach task
  pyproject.toml                - dependencies (managed by uv)
  logs/                         - training checkpoints (gitignored)
  videos/                       - recorded videos (gitignored)

~/IsaacLab/                     - Isaac Lab v2.3.2 source (external dep)
```
