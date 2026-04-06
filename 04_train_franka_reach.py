"""
Tutorial 04: Train a Franka Reach Policy
==========================================
Train a neural network policy to make the Franka robot reach target positions.
Uses PPO (Proximal Policy Optimization) via the rsl_rl library.

This is the real deal -- after training, the robot will smoothly move its
end-effector to randomly spawned target positions.

Usage:
    conda activate isaaclab
    cd ~/IsaacLab

    # Train (takes ~5-10 min for decent results):
    ./isaaclab.sh -p ~/tutorials/04_train_franka_reach.py --headless --num_envs 256

    # Train with more envs for faster learning (uses more GPU memory):
    ./isaaclab.sh -p ~/tutorials/04_train_franka_reach.py --headless --num_envs 1024

    # After training, play back the policy (see 05_play_policy.py)
"""

# ---- Step 1: Boot ----
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 04 - Train Franka reach policy")
parser.add_argument("--num_envs", type=int, default=256, help="Number of parallel envs.")
parser.add_argument("--max_iterations", type=int, default=300, help="Training iterations.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Imports ----
import os
import torch
import gymnasium as gym

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg

# RSL-RL: a lightweight PPO implementation designed for robotics
from rsl_rl.runners import OnPolicyRunner
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


def main():
    # ---- Configure the environment ----
    env_cfg = parse_env_cfg("Isaac-Reach-Franka-v0")
    env_cfg.scene.num_envs = args_cli.num_envs

    # Wrap as rsl_rl-compatible vectorized env
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    env = gym.make("Isaac-Reach-Franka-v0", cfg=env_cfg)
    env = RslRlVecEnvWrapper(env)

    # ---- Configure the RL algorithm ----
    # This is PPO with reasonable defaults for manipulation tasks
    agent_cfg = RslRlOnPolicyRunnerCfg(
        seed=42,
        device="cuda:0",
        num_steps_per_env=24,        # steps per env per update
        max_iterations=args_cli.max_iterations,
        save_interval=50,            # save checkpoint every 50 iterations
        empirical_normalization=False,
        policy=RslRlPpoActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=[256, 128, 64],   # policy network
            critic_hidden_dims=[256, 128, 64],   # value network
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=3e-4,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )

    # ---- Set up logging ----
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "franka_reach")
    os.makedirs(log_dir, exist_ok=True)

    # ---- Create the PPO trainer ----
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")

    # ---- Train! ----
    print(f"\n{'='*60}")
    print(f"TRAINING FRANKA REACH POLICY")
    print(f"{'='*60}")
    print(f"  Environments:    {args_cli.num_envs}")
    print(f"  Max iterations:  {args_cli.max_iterations}")
    print(f"  Steps per env:   {agent_cfg.num_steps_per_env}")
    print(f"  Batch size:      {args_cli.num_envs * agent_cfg.num_steps_per_env}")
    print(f"  Log directory:   {log_dir}")
    print(f"{'='*60}\n")
    print(f"  Tip: Monitor training with TensorBoard:")
    print(f"    tensorboard --logdir {log_dir}")
    print(f"\n  Training will take ~5-10 minutes for {args_cli.max_iterations} iterations...\n")

    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    print(f"\n{'='*60}")
    print(f"TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"  Checkpoints saved to: {log_dir}")
    print(f"  Play back with: ./isaaclab.sh -p ~/tutorials/05_play_policy.py --checkpoint {log_dir}/model_*.pt")
    print(f"{'='*60}\n")

    env.close()


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
