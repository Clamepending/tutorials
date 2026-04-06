"""
Tutorial 05: Play Back a Trained Policy
=========================================
Load a trained checkpoint and watch the Franka reach targets.
Records a video so you can see the results on your local machine.

Usage:
    conda activate isaaclab
    cd ~/IsaacLab

    # Play the latest checkpoint (auto-finds it):
    ./isaaclab.sh -p ~/tutorials/05_play_policy.py --headless --enable_cameras

    # Play a specific checkpoint:
    ./isaaclab.sh -p ~/tutorials/05_play_policy.py --headless --enable_cameras \
        --checkpoint ~/tutorials/logs/franka_reach/model_300.pt

    # Record video:
    ./isaaclab.sh -p ~/tutorials/05_play_policy.py --headless --enable_cameras --video
"""

# ---- Step 1: Boot ----
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 05 - Play trained Franka policy")
parser.add_argument("--num_envs", type=int, default=32, help="Number of envs to visualize.")
parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint.")
parser.add_argument("--video", action="store_true", help="Record a video.")
parser.add_argument("--video_length", type=int, default=500, help="Video length in steps.")
parser.add_argument("--num_steps", type=int, default=1000, help="Steps to run.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Imports ----
import glob
import os
import torch
import gymnasium as gym

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def find_latest_checkpoint(log_dir):
    """Find the most recent model checkpoint."""
    pattern = os.path.join(log_dir, "model_*.pt")
    checkpoints = glob.glob(pattern)
    if not checkpoints:
        return None
    # Sort by iteration number
    checkpoints.sort(key=lambda x: int(x.split("model_")[1].split(".pt")[0]))
    return checkpoints[-1]


def main():
    # ---- Find checkpoint ----
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "franka_reach")

    if args_cli.checkpoint:
        checkpoint_path = args_cli.checkpoint
    else:
        checkpoint_path = find_latest_checkpoint(log_dir)

    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        print(f"\n[ERROR] No checkpoint found!")
        print(f"  Looked in: {log_dir}")
        print(f"  Run tutorial 04 first to train a policy.")
        return

    print(f"\n[Tutorial 05] Loading checkpoint: {checkpoint_path}")

    # ---- Create environment ----
    env_cfg = parse_env_cfg("Isaac-Reach-Franka-v0")
    env_cfg.scene.num_envs = args_cli.num_envs
    # Disable observation noise for cleaner playback
    env_cfg.observations.policy.enable_corruption = False

    env = gym.make("Isaac-Reach-Franka-v0", cfg=env_cfg, render_mode="rgb_array")

    # Optionally record video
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
        print(f"[Tutorial 05] Video will be saved to: {video_dir}")

    # ---- Load the trained policy ----
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    env_wrapped = RslRlVecEnvWrapper(env)

    # Recreate the same agent config used during training
    agent_cfg = RslRlOnPolicyRunnerCfg(
        seed=42,
        device="cuda:0",
        num_steps_per_env=24,
        max_iterations=1,
        policy=RslRlPpoActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=[256, 128, 64],
            critic_hidden_dims=[256, 128, 64],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(),
    )

    runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")
    runner.load(checkpoint_path)
    policy = runner.get_inference_policy(device="cuda:0")

    # ---- Run the trained policy ----
    print(f"\n{'='*60}")
    print(f"PLAYING TRAINED POLICY")
    print(f"{'='*60}")
    print(f"  Environments: {args_cli.num_envs}")
    print(f"  Steps:        {args_cli.num_steps}")
    print(f"{'='*60}\n")

    obs, info = env.reset()
    total_reward = torch.zeros(args_cli.num_envs)

    for step in range(args_cli.num_steps):
        # Get action from trained policy (no noise during inference)
        with torch.no_grad():
            action = policy(obs["policy"])

        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if step % 100 == 0:
            print(f"  Step {step:4d} | Mean reward: {reward.mean():.4f} | "
                  f"Cumulative: {total_reward.mean():.4f}")

    print(f"\n[Tutorial 05] Mean total reward: {total_reward.mean():.4f}")
    print(f"  (Compare this with the random policy from tutorial 03!)")

    env.close()


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
