"""
Tutorial 02: Spawn a Franka Robot Arm
======================================
Spawn a Franka Panda robot on a table, then wiggle its joints.
This shows how to load a robot, read its state, and send commands.

Usage:
    conda activate isaaclab
    cd ~/IsaacLab
    ./isaaclab.sh -p ~/tutorials/02_spawn_franka.py --headless

    # Record video:
    ./isaaclab.sh -p ~/tutorials/02_spawn_franka.py --headless --enable_cameras --video --video_length 300
"""

# ---- Step 1: Boot the simulator ----
import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 02 - Spawn a Franka robot arm")
parser.add_argument("--video", action="store_true", help="Record a video.")
parser.add_argument("--video_length", type=int, default=300, help="Length of video in steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Imports (after simulator is running) ----
import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext
from isaaclab.assets import Articulation
from isaaclab_assets import FRANKA_PANDA_CFG


def design_scene():
    """Create a scene with a Franka robot on a table."""

    # Ground
    sim_utils.GroundPlaneCfg().func("/World/GroundPlane", sim_utils.GroundPlaneCfg())

    # Light
    sim_utils.DomeLightCfg(intensity=2000.0).func("/World/Light", sim_utils.DomeLightCfg(intensity=2000.0))

    # Table (a flat box)
    table_cfg = sim_utils.CuboidCfg(
        size=(0.8, 0.8, 0.4),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.6, 0.4, 0.2)),
    )
    table_cfg.func("/World/Table", table_cfg, translation=(0.0, 0.0, 0.2))

    # Franka Panda robot arm
    # .replace() gives us a copy with a new prim_path
    franka_cfg = FRANKA_PANDA_CFG.replace(prim_path="/World/Franka")
    # Place it on top of the table
    franka_cfg.init_state.pos = (0.0, 0.0, 0.4)
    franka = Articulation(cfg=franka_cfg)

    # A small cube to reach for (visual only, no physics)
    target_cfg = sim_utils.SphereCfg(
        radius=0.03,
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.0, 1.0, 0.0)),
    )
    target_cfg.func("/World/Target", target_cfg, translation=(0.4, 0.0, 0.8))

    return franka


def main():
    sim_cfg = SimulationCfg(dt=0.01)
    sim = SimulationContext(sim_cfg)
    sim.set_camera_view(eye=[1.5, 1.5, 1.2], target=[0.0, 0.0, 0.6])

    # Design the scene and get our robot handle
    franka = design_scene()

    # Reset physics
    sim.reset()

    # ---- Explore the robot's structure ----
    print(f"\n{'='*60}")
    print(f"FRANKA PANDA ROBOT INFO")
    print(f"{'='*60}")
    print(f"Number of joints:  {franka.num_joints}")
    print(f"Number of bodies:  {franka.num_bodies}")
    print(f"Joint names:       {franka.joint_names}")
    print(f"Body names:        {franka.body_names}")
    print(f"{'='*60}\n")

    # ---- Read the initial joint positions ----
    # Shape: (num_envs, num_joints) - we have 1 environment
    joint_pos = franka.data.joint_pos
    print(f"Initial joint positions: {joint_pos}")

    # ---- Move the robot! ----
    # We'll cycle through some target poses
    sim_dt = sim.get_physics_dt()
    phase = 0.0

    print("\n[Tutorial 02] Wiggling the Franka robot arm...")
    print("[Tutorial 02] Running 1000 steps (10 seconds of sim time)")

    for step in range(1000):
        # Create a sinusoidal target for each joint
        phase += sim_dt
        targets = franka.data.default_joint_pos.clone()

        # Wiggle joints 0-6 (the arm, not the gripper)
        # Each joint oscillates at a slightly different frequency
        for j in range(7):
            targets[0, j] += 0.3 * torch.sin(torch.tensor(phase * (1.0 + j * 0.3)))

        # Send position targets to the robot
        franka.set_joint_position_target(targets)

        # Write commands to simulator, step physics, read new state
        franka.write_data_to_sim()
        sim.step()
        franka.update(sim_dt)

        # Print state every 200 steps
        if step % 200 == 0:
            ee_pos = franka.data.body_pos_w[0, -3]  # panda_hand position (world frame)
            print(f"  Step {step:4d} | End-effector position: "
                  f"x={ee_pos[0]:.3f}, y={ee_pos[1]:.3f}, z={ee_pos[2]:.3f}")

    print("\n[Tutorial 02] Done! The Franka wiggled its joints.")


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
