"""
Tutorial 03: Franka Reach as a Gym Environment
================================================
Use Isaac Lab's pre-built Franka reach task as a standard Gymnasium env.
This is how RL algorithms interact with the sim -- through obs/action/reward.

We'll run the env with random actions so you can see how it works,
and optionally record a video.

Usage:
    conda activate isaaclab
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/tutorials/03_franka_reach_env.py --headless

    # Record video:
    ./isaaclab.sh -p ~/tutorials/03_franka_reach_env.py --headless --enable_cameras --video
"""

# ---- Step 1: Boot ----
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 03 - Franka reach as Gym env")
parser.add_argument("--num_envs", type=int, default=16, help="Number of parallel envs.")
parser.add_argument("--video", action="store_true", help="Record a video.")
parser.add_argument("--video_length", type=int, default=300, help="Video length in steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Imports ----
import os
import torch
import gymnasium as gym

# This import registers all Isaac Lab tasks with gymnasium
import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg


def main():
    # ---- Create the environment ----
    # parse_env_cfg loads the default config for this task
    env_cfg = parse_env_cfg("Isaac-Reach-Franka-v0")
    env_cfg.scene.num_envs = args_cli.num_envs

    # Create a Gym environment
    # render_mode="rgb_array" is needed for video recording
    env = gym.make("Isaac-Reach-Franka-v0", cfg=env_cfg, render_mode="rgb_array")

    # Optionally wrap with video recorder
    if args_cli.video:
        video_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos")
        os.makedirs(video_dir, exist_ok=True)
        env = gym.wrappers.RecordVideo(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=args_cli.video_length,
            disable_logger=True,
        )
        print(f"[Tutorial 03] Videos will be saved to: {video_dir}")

    # ---- Explore the environment ----
    print(f"\n{'='*60}")
    print(f"FRANKA REACH ENVIRONMENT")
    print(f"{'='*60}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space:      {env.action_space}")
    print(f"Num environments:  {args_cli.num_envs}")
    print(f"{'='*60}\n")

    # ---- Run with random actions ----
    obs, info = env.reset()
    print(f"Observation shape: {obs['policy'].shape}")
    print(f"  This contains: joint positions, joint velocities, and target pose\n")

    total_reward = torch.zeros(args_cli.num_envs)
    num_steps = 500

    print(f"[Tutorial 03] Running {num_steps} steps with RANDOM actions...")
    print(f"  (The robot will flail around -- that's expected with random actions!)\n")

    for step in range(num_steps):
        # Sample random actions (joint position offsets)
        action = torch.randn(args_cli.num_envs, env.action_space.shape[-1]) * 0.1

        # Step the environment
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        # Print progress
        if step % 100 == 0:
            print(f"  Step {step:4d} | "
                  f"Mean reward: {reward.mean():.4f} | "
                  f"Mean cumulative: {total_reward.mean():.4f}")

    print(f"\n[Tutorial 03] Final mean cumulative reward: {total_reward.mean():.4f}")
    print(f"[Tutorial 03] (This is bad because we used random actions!)")
    print(f"[Tutorial 03] Next tutorial: train a real policy to maximize this reward.\n")

    env.close()


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
