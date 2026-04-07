"""
Tutorial 02: Spawn a Franka Robot Arm
======================================
Spawn a Franka Panda robot on a table, then wiggle its joints.
This shows how to load a robot, read its state, and send commands.

Usage:
    cd ~/robotics/tutorials
    uv run 02_spawn_franka.py --headless

    # Record video:
    uv run 02_spawn_franka.py --headless --enable_cameras --video --video_length 300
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


def record_video(sim, name, num_frames, step_fn):
    """Record frames using omni.replicator and write an mp4."""
    import os
    import numpy as np
    import omni.replicator.core as rep

    os.makedirs("videos", exist_ok=True)
    rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
    rp = rep.create.render_product("/OmniverseKit_Persp", (1280, 720))
    rgb_ann.attach([rp])

    for _ in range(10):
        sim.step()

    frames = []
    print(f"[Tutorial 02] Recording {num_frames} frames...")
    for i in range(num_frames):
        step_fn(i)
        data = rgb_ann.get_data()
        if data is not None and len(data) > 0:
            frames.append(data[:, :, :3])

    if frames:
        try:
            import imageio
            path = f"videos/{name}.mp4"
            writer = imageio.get_writer(path, fps=30)
            for f in frames:
                writer.append_data(np.asarray(f))
            writer.close()
            print(f"[Tutorial 02] Video saved to {path} ({len(frames)} frames)")
        except ImportError:
            path = f"videos/{name}_frames.npz"
            np.savez_compressed(path, frames=np.stack(frames))
            print(f"[Tutorial 02] Frames saved to {path} (install imageio for mp4)")
    else:
        print("[Tutorial 02] No frames captured!")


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

    joint_pos = franka.data.joint_pos
    print(f"Initial joint positions: {joint_pos}")

    # ---- Move the robot! ----
    sim_dt = sim.get_physics_dt()
    phase = 0.0

    def wiggle_step(step):
        nonlocal phase
        phase += sim_dt
        targets = franka.data.default_joint_pos.clone()
        for j in range(7):
            targets[0, j] += 0.3 * torch.sin(torch.tensor(phase * (1.0 + j * 0.3)))
        franka.set_joint_position_target(targets)
        franka.write_data_to_sim()
        sim.step()
        franka.update(sim_dt)
        if step % 200 == 0:
            ee_pos = franka.data.body_pos_w[0, -3]
            print(f"  Step {step:4d} | End-effector position: "
                  f"x={ee_pos[0]:.3f}, y={ee_pos[1]:.3f}, z={ee_pos[2]:.3f}")

    if args_cli.video:
        record_video(sim, "02_spawn_franka", args_cli.video_length, wiggle_step)
    else:
        print("\n[Tutorial 02] Wiggling the Franka robot arm...")
        print("[Tutorial 02] Running 1000 steps (10 seconds of sim time)")
        for step in range(1000):
            wiggle_step(step)

    print("\n[Tutorial 02] Done!")


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
