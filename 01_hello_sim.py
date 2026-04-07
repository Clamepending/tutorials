"""
Tutorial 01: Hello Isaac Sim
=============================
Launch a basic scene with a ground plane, a light, and a falling cube.
This is the absolute minimum to get something running.

Usage:
    cd ~/robotics/tutorials
    uv run 01_hello_sim.py --headless

    # To record a video (so you can see what happened):
    uv run 01_hello_sim.py --headless --enable_cameras --video --video_length 200
"""

# ---- Step 1: Launch the simulator ----
# IMPORTANT: This must happen BEFORE importing anything from isaaclab.sim.
# Isaac Sim needs to boot up its Omniverse runtime first.

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 01 - Hello Isaac Sim")
parser.add_argument("--video", action="store_true", help="Record a video.")
parser.add_argument("--video_length", type=int, default=200, help="Length of video in steps.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

if args_cli.video:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ---- Step 2: Now we can import simulation modules ----
import torch
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext


def design_scene():
    """Build the scene: ground, light, and a cube."""

    # Ground plane - every scene needs one (otherwise things fall forever)
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/GroundPlane", ground_cfg)

    # Dome light - so we can actually see things
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.8, 0.8, 0.8))
    light_cfg.func("/World/Light", light_cfg)

    # A red cube that will fall under gravity
    # RigidObjectCfg would give us physics - but for the simplest demo,
    # let's use a visual cuboid first, then add physics
    cube_cfg = sim_utils.CuboidCfg(
        size=(0.2, 0.2, 0.2),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),          # makes it a physics object
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),        # 1 kg
        collision_props=sim_utils.CollisionPropertiesCfg(),       # can collide
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.8, 0.1, 0.1),  # red
        ),
    )
    cube_cfg.func("/World/Cube", cube_cfg, translation=(0.0, 0.0, 2.0))

    # A blue cube too, offset to the side
    cube2_cfg = sim_utils.CuboidCfg(
        size=(0.15, 0.15, 0.15),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.1, 0.1, 0.8),  # blue
        ),
    )
    cube2_cfg.func("/World/Cube2", cube2_cfg, translation=(0.3, 0.0, 3.0))


def main():
    # Create the simulation context (physics engine config)
    sim_cfg = SimulationCfg(dt=0.01)  # 100 Hz physics
    sim = SimulationContext(sim_cfg)

    # Set where the camera looks (for video recording)
    sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.5])

    # Build our scene
    design_scene()

    # Reset = initialize physics, compile everything
    sim.reset()
    print("[Tutorial 01] Scene is ready! Two cubes will fall under gravity.")

    if args_cli.video:
        import os
        import omni.replicator.core as rep

        os.makedirs("videos", exist_ok=True)
        rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        render_product = rep.create.render_product("/OmniverseKit_Persp", (1280, 720))
        rgb_annotator.attach([render_product])

        # Let the renderer warm up
        for _ in range(10):
            sim.step()

        frames = []
        num_frames = args_cli.video_length
        print(f"[Tutorial 01] Recording {num_frames} frames...")
        for _ in range(num_frames):
            sim.step()
            data = rgb_annotator.get_data()
            if data is not None and len(data) > 0:
                frames.append(data[:, :, :3])

        import numpy as np

        if frames:
            try:
                import imageio
                video_path = "videos/01_hello_sim.mp4"
                writer = imageio.get_writer(video_path, fps=30)
                for f in frames:
                    writer.append_data(np.asarray(f))
                writer.close()
                print(f"[Tutorial 01] Video saved to {video_path} ({len(frames)} frames)")
            except ImportError:
                video_path = "videos/01_hello_sim_frames.npz"
                np.savez_compressed(video_path, frames=np.stack(frames))
                print(f"[Tutorial 01] Frames saved to {video_path} (install imageio for mp4)")
        else:
            print("[Tutorial 01] No frames captured!")
    else:
        print("[Tutorial 01] Running 500 physics steps...")
        for step in range(500):
            sim.step()

    print("[Tutorial 01] Done!")


if __name__ == "__main__":
    main()
    # simulation_app.close() can hang on multi-GPU systems, so we force exit
    import os
    os._exit(0)
