"""
Tutorial 06: SO-ARM101 Reach Task
===================================
Load a SO-ARM101 (LeRobot / TheRobotStudio) 6-DOF arm and train it
to reach a target position. This shows how to bring a custom robot
into Isaac Lab and define a simple RL task from scratch.

The SO-ARM101 is a low-cost 3D-printed robot arm with 5 arm joints
+ 1 gripper joint, driven by STS3215 servos.

Joints: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper

Usage:
    cd ~/robotics/tutorials

    # Just spawn the arm and wiggle it (no training):
    uv run 06_so_arm101_reach.py --headless --mode demo

    # Train a reach policy (~5 min):
    uv run 06_so_arm101_reach.py --headless --mode train --num_envs 256

    # Play back trained policy:
    uv run 06_so_arm101_reach.py --headless --mode play

    # Record video:
    uv run 06_so_arm101_reach.py --headless --mode demo --enable_cameras --video
"""

# ---- Step 1: Boot ----
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 06 - SO-ARM101 reach task")
parser.add_argument("--mode", choices=["demo", "train", "play"], default="demo",
                    help="demo: wiggle joints, train: RL training, play: run trained policy")
parser.add_argument("--num_envs", type=int, default=64, help="Number of parallel envs (train/play).")
parser.add_argument("--max_iterations", type=int, default=300, help="Training iterations.")
parser.add_argument("--video", action="store_true", help="Record a video.")
parser.add_argument("--video_length", type=int, default=300, help="Video length in steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Imports ----
import glob
import math
import os
import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.sim import SimulationCfg, SimulationContext

# Path to the converted USD (relative to this script)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SO_ARM101_USD = os.path.join(SCRIPT_DIR, "assets", "so_arm101", "so101.usd")

# ---- SO-ARM101 Robot Configuration ----
# This is like a "driver" for the robot -- it tells Isaac Lab how to
# load the USD, what the initial pose should be, and how the joints
# are controlled.

SO_ARM101_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=SO_ARM101_USD,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=0,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        # Nice "home" position with arm slightly bent
        joint_pos={
            "shoulder_pan": 0.0,
            "shoulder_lift": -0.5,
            "elbow_flex": 0.8,
            "wrist_flex": -0.3,
            "wrist_roll": 0.0,
            "gripper": 0.0,
        },
        pos=(0.0, 0.0, 0.0),  # base position in world
    ),
    actuators={
        # Arm joints (5 DOF) - moderate stiffness for a small servo arm
        "arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            effort_limit_sim=10.0,
            velocity_limit_sim=10.0,
            stiffness=40.0,
            damping=4.0,
        ),
        # Gripper - separate actuator group
        "gripper": ImplicitActuatorCfg(
            joint_names_expr=["gripper"],
            effort_limit_sim=10.0,
            velocity_limit_sim=10.0,
            stiffness=40.0,
            damping=4.0,
        ),
    },
)


# =============================================================================
# MODE 1: DEMO - Spawn the arm and wiggle it
# =============================================================================

def run_demo():
    """Spawn SO-ARM101, print its structure, and wiggle the joints."""

    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[0.4, 0.4, 0.3], target=[0.0, 0.0, 0.1])

    # Ground + light
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    # Target sphere (green dot to reach for)
    sim_utils.SphereCfg(
        radius=0.015,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    ).func("/World/Target", sim_utils.SphereCfg(
        radius=0.015,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    ), translation=(0.15, 0.0, 0.15))

    # Spawn the robot
    robot_cfg = SO_ARM101_CFG.replace(prim_path="/World/SO_ARM101")
    robot = Articulation(cfg=robot_cfg)

    sim.reset()

    # Print robot info
    print(f"\n{'='*60}")
    print(f"SO-ARM101 ROBOT INFO")
    print(f"{'='*60}")
    print(f"  Joints ({robot.num_joints}): {robot.joint_names}")
    print(f"  Bodies ({robot.num_bodies}): {robot.body_names}")
    print(f"  Default joint pos: {robot.data.default_joint_pos}")
    print(f"{'='*60}\n")

    # Wiggle the arm
    sim_dt = sim.get_physics_dt()
    print("[Tutorial 06] Wiggling SO-ARM101 joints for 1000 steps...")

    for step in range(1000):
        t = step * sim_dt
        targets = robot.data.default_joint_pos.clone()

        # Oscillate each arm joint at different speeds
        targets[0, 0] += 0.5 * math.sin(t * 2.0)   # shoulder_pan
        targets[0, 1] += 0.3 * math.sin(t * 1.5)   # shoulder_lift
        targets[0, 2] += 0.4 * math.sin(t * 1.8)   # elbow_flex
        targets[0, 3] += 0.3 * math.sin(t * 2.2)   # wrist_flex
        targets[0, 4] += 0.5 * math.sin(t * 1.2)   # wrist_roll

        robot.set_joint_position_target(targets)
        robot.write_data_to_sim()
        sim.step()
        robot.update(sim_dt)

        if step % 200 == 0:
            # Find the gripper tip body (last meaningful link)
            tip_idx = robot.body_names.index("gripper_link") if "gripper_link" in robot.body_names else -1
            tip_pos = robot.data.body_pos_w[0, tip_idx]
            print(f"  Step {step:4d} | Gripper tip: "
                  f"x={tip_pos[0]:.3f}, y={tip_pos[1]:.3f}, z={tip_pos[2]:.3f}")

    print("[Tutorial 06] Demo done!")


# =============================================================================
# MODE 2: TRAIN - PPO reach policy
# =============================================================================

def run_train():
    """Train a PPO policy to reach a target position."""
    import gymnasium as gym
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedEnvCfg, ManagerBasedRLEnv, ManagerBasedRLEnvCfg
    from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp

    # -- Scene: robot + target marker --
    @configclass
    class SOArmSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
        robot: ArticulationCfg = SO_ARM101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # -- Actions: joint position targets for the 5 arm joints --
    @configclass
    class ActionsCfg:
        arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            scale=0.5,
            use_default_offset=True,
        )

    # -- Observations: joint state + target --
    @configclass
    class ObsCfg:
        @configclass
        class PolicyCfg(ObservationGroupCfg):
            joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
            joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)
            # We'll add the target position as a simple command

        policy: PolicyCfg = PolicyCfg()

    # -- Rewards --
    def _tip_position_error(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        """Negative distance from gripper tip to a fixed target."""
        robot = env.scene[asset_cfg.name]
        # Use the gripper_link body
        body_names = robot.body_names
        tip_idx = body_names.index("gripper_link") if "gripper_link" in body_names else -1
        tip_pos = robot.data.body_pos_w[:, tip_idx, :]  # (num_envs, 3)
        # Target: fixed position above the robot base
        target = torch.tensor([[0.15, 0.0, 0.15]], device=tip_pos.device).expand_as(tip_pos)
        distance = torch.norm(tip_pos - target, dim=-1)
        return -distance

    def _action_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        """Small penalty on joint velocities to encourage smooth motion."""
        robot = env.scene[asset_cfg.name]
        return -0.01 * torch.sum(robot.data.joint_vel[:, :5] ** 2, dim=-1)

    @configclass
    class RewardsCfg:
        reach = RewardTermCfg(func=_tip_position_error, weight=1.0)
        smooth = RewardTermCfg(func=_action_penalty, weight=0.1)

    # -- Events: randomize on reset --
    @configclass
    class EventsCfg:
        reset_robot = EventTermCfg(
            func=mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.2, 0.2),
                "velocity_range": (-0.1, 0.1),
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )

    # -- Terminations --
    @configclass
    class TerminationsCfg:
        time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)

    # -- Full env config --
    @configclass
    class SOArmReachEnvCfg(ManagerBasedRLEnvCfg):
        scene: SOArmSceneCfg = SOArmSceneCfg(num_envs=args_cli.num_envs, env_spacing=0.5)
        actions: ActionsCfg = ActionsCfg()
        observations: ObsCfg = ObsCfg()
        rewards: RewardsCfg = RewardsCfg()
        events: EventsCfg = EventsCfg()
        terminations: TerminationsCfg = TerminationsCfg()

        def __post_init__(self):
            self.decimation = 2
            self.episode_length_s = 4.0
            self.sim.dt = 0.01
            self.sim.render_interval = self.decimation

    # -- Create env and train --
    env = ManagerBasedRLEnv(cfg=SOArmReachEnvCfg())

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

    env_wrapped = RslRlVecEnvWrapper(env)

    agent_cfg = RslRlOnPolicyRunnerCfg(
        seed=42,
        device="cuda:0",
        num_steps_per_env=24,
        max_iterations=args_cli.max_iterations,
        save_interval=50,
        empirical_normalization=False,
        policy=RslRlPpoActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=[128, 64, 32],
            critic_hidden_dims=[128, 64, 32],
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

    log_dir = os.path.join(SCRIPT_DIR, "logs", "so_arm101_reach")
    os.makedirs(log_dir, exist_ok=True)

    runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")

    print(f"\n{'='*60}")
    print(f"TRAINING SO-ARM101 REACH POLICY")
    print(f"{'='*60}")
    print(f"  Envs: {args_cli.num_envs} | Iterations: {args_cli.max_iterations}")
    print(f"  Log dir: {log_dir}")
    print(f"  Monitor: tensorboard --logdir {log_dir}")
    print(f"{'='*60}\n")

    runner.learn(num_learning_iterations=args_cli.max_iterations, init_at_random_ep_len=True)

    print(f"\n[Tutorial 06] Training done! Checkpoints in {log_dir}")
    env.close()


# =============================================================================
# MODE 3: PLAY - Load trained policy
# =============================================================================

def run_play():
    """Load a trained checkpoint and run the policy."""
    import gymnasium as gym

    log_dir = os.path.join(SCRIPT_DIR, "logs", "so_arm101_reach")
    checkpoints = glob.glob(os.path.join(log_dir, "model_*.pt"))
    if not checkpoints:
        print(f"[ERROR] No checkpoints in {log_dir}. Run with --mode train first.")
        return

    checkpoints.sort(key=lambda x: int(x.split("model_")[1].split(".pt")[0]))
    ckpt = checkpoints[-1]
    print(f"[Tutorial 06] Loading checkpoint: {ckpt}")

    # Reuse the train env setup but fewer envs
    from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
    from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg
    from isaaclab.managers import RewardTermCfg, SceneEntityCfg, TerminationTermCfg
    from isaaclab.scene import InteractiveSceneCfg
    from isaaclab.assets import AssetBaseCfg
    from isaaclab.utils import configclass
    import isaaclab.envs.mdp as mdp

    @configclass
    class SOArmSceneCfg(InteractiveSceneCfg):
        ground = AssetBaseCfg(prim_path="/World/GroundPlane", spawn=sim_utils.GroundPlaneCfg())
        light = AssetBaseCfg(prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))
        robot: ArticulationCfg = SO_ARM101_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    @configclass
    class ActionsCfg:
        arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"],
            scale=0.5,
            use_default_offset=True,
        )

    @configclass
    class ObsCfg:
        @configclass
        class PolicyCfg(ObservationGroupCfg):
            joint_pos = ObservationTermCfg(func=mdp.joint_pos_rel)
            joint_vel = ObservationTermCfg(func=mdp.joint_vel_rel)
        policy: PolicyCfg = PolicyCfg()

    def _tip_position_error(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        robot = env.scene[asset_cfg.name]
        body_names = robot.body_names
        tip_idx = body_names.index("gripper_link") if "gripper_link" in body_names else -1
        tip_pos = robot.data.body_pos_w[:, tip_idx, :]
        target = torch.tensor([[0.15, 0.0, 0.15]], device=tip_pos.device).expand_as(tip_pos)
        return -torch.norm(tip_pos - target, dim=-1)

    def _action_penalty(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
        robot = env.scene[asset_cfg.name]
        return -0.01 * torch.sum(robot.data.joint_vel[:, :5] ** 2, dim=-1)

    @configclass
    class RewardsCfg:
        reach = RewardTermCfg(func=_tip_position_error, weight=1.0)
        smooth = RewardTermCfg(func=_action_penalty, weight=0.1)

    @configclass
    class EventsCfg:
        reset_robot = EventTermCfg(
            func=mdp.reset_joints_by_offset, mode="reset",
            params={"position_range": (-0.2, 0.2), "velocity_range": (-0.1, 0.1),
                    "asset_cfg": SceneEntityCfg("robot")},
        )

    @configclass
    class TerminationsCfg:
        time_out = TerminationTermCfg(func=mdp.time_out, time_out=True)

    @configclass
    class SOArmReachEnvCfg(ManagerBasedRLEnvCfg):
        scene: SOArmSceneCfg = SOArmSceneCfg(num_envs=32, env_spacing=0.5)
        actions: ActionsCfg = ActionsCfg()
        observations: ObsCfg = ObsCfg()
        rewards: RewardsCfg = RewardsCfg()
        events: EventsCfg = EventsCfg()
        terminations: TerminationsCfg = TerminationsCfg()

        def __post_init__(self):
            self.decimation = 2
            self.episode_length_s = 4.0
            self.sim.dt = 0.01
            self.sim.render_interval = self.decimation

    env = ManagerBasedRLEnv(cfg=SOArmReachEnvCfg())

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

    env_wrapped = RslRlVecEnvWrapper(env)

    agent_cfg = RslRlOnPolicyRunnerCfg(
        seed=42, device="cuda:0", num_steps_per_env=24, max_iterations=1,
        policy=RslRlPpoActorCriticCfg(
            class_name="ActorCritic", init_noise_std=1.0,
            actor_hidden_dims=[128, 64, 32], critic_hidden_dims=[128, 64, 32], activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(),
    )

    runner = OnPolicyRunner(env_wrapped, agent_cfg.to_dict(), log_dir=log_dir, device="cuda:0")
    runner.load(ckpt)
    policy = runner.get_inference_policy(device="cuda:0")

    print(f"\n[Tutorial 06] Playing trained SO-ARM101 policy...")
    obs, _ = env.reset()
    total_reward = torch.zeros(32)

    for step in range(500):
        with torch.no_grad():
            action = policy(obs["policy"])
        obs, reward, _, _, _ = env.step(action)
        total_reward += reward
        if step % 100 == 0:
            print(f"  Step {step:4d} | Mean reward: {reward.mean():.4f} | "
                  f"Cumulative: {total_reward.mean():.4f}")

    print(f"\n[Tutorial 06] Mean total reward: {total_reward.mean():.4f}")
    env.close()


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    if args_cli.mode == "demo":
        run_demo()
    elif args_cli.mode == "train":
        run_train()
    elif args_cli.mode == "play":
        run_play()

    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    import os
    os._exit(0)
