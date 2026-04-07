"""
Tutorial 00: Explore the Isaac Sim UI
=======================================
Launch a minimal scene with colored objects falling under gravity.

Usage (record a video):
    cd ~/robotics/tutorials
    uv run 00_explore_ui.py --headless --enable_cameras --video --video_length 300

Usage (livestream via Omniverse Streaming Client / Kit Remote):
    uv run 00_explore_ui.py --livestream 2
    # Then connect with Kit Remote to <server-ip>:49100

Press Ctrl+C to stop.
"""

import argparse
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Tutorial 00 - Explore the UI")
parser.add_argument("--video", action="store_true", help="Record a video")
parser.add_argument("--video_length", type=int, default=300, help="Number of frames to record")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import os
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext


def main():
    sim = SimulationContext(SimulationCfg(dt=0.01))
    sim.set_camera_view(eye=[3.0, 3.0, 2.0], target=[0.0, 0.0, 0.0])

    # Ground
    ground_cfg = sim_utils.GroundPlaneCfg()
    ground_cfg.func("/World/GroundPlane", ground_cfg)

    # Dome light
    light_cfg = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.9, 0.9, 1.0))
    light_cfg.func("/World/Light", light_cfg)

    # A few colored objects to look at
    red_cube = sim_utils.CuboidCfg(
        size=(0.3, 0.3, 0.3),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.1, 0.1)),
    )
    red_cube.func("/World/RedCube", red_cube, translation=(0.0, 0.0, 2.0))

    blue_sphere = sim_utils.SphereCfg(
        radius=0.2,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.5),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.1, 0.9)),
    )
    blue_sphere.func("/World/BlueSphere", blue_sphere, translation=(0.5, 0.0, 3.0))

    green_cone = sim_utils.ConeCfg(
        radius=0.15,
        height=0.4,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.3),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.8, 0.1)),
    )
    green_cone.func("/World/GreenCone", green_cone, translation=(-0.3, 0.3, 4.0))

    sim.reset()

    # Video recording
    if args_cli.video:
        import omni.replicator.core as rep

        os.makedirs("videos", exist_ok=True)
        rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        render_product = rep.create.render_product("/OmniverseKit_Persp", (1280, 720))
        rgb_annotator.attach([render_product])

        # Let renderer warm up
        for _ in range(10):
            sim.step()

        frames = []
        print(f"\nRecording {args_cli.video_length} frames...", flush=True)
        for i in range(args_cli.video_length):
            sim.step()
            data = rgb_annotator.get_data()
            if data is not None and len(data) > 0:
                frames.append(data[:, :, :3])  # drop alpha

        # Write video
        import numpy as np

        if frames:
            try:
                import imageio
                video_path = "videos/00_explore_ui.mp4"
                writer = imageio.get_writer(video_path, fps=30)
                for f in frames:
                    writer.append_data(np.asarray(f))
                writer.close()
                print(f"Video saved to {video_path} ({len(frames)} frames)", flush=True)
            except ImportError:
                # Fallback: save as raw frames
                video_path = "videos/00_explore_ui_frames.npz"
                np.savez_compressed(video_path, frames=np.stack(frames))
                print(f"Frames saved to {video_path} (install imageio for mp4)", flush=True)
        else:
            print("No frames captured!", flush=True)
    else:
        print("\n" + "=" * 60, flush=True)
        print("ISAAC SIM IS RUNNING", flush=True)
        print("=" * 60, flush=True)
        print("  Objects will fall under gravity and bounce.", flush=True)
        print("  Press Ctrl+C to stop.", flush=True)
        print("=" * 60, flush=True)

        while simulation_app.is_running():
            sim.step()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[Tutorial 00] Stopped.", flush=True)
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
