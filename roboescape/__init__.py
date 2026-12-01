"""RoboEscape: physically interactive escape-room episodes."""

from pathlib import Path

# Franka Panda arm USD from Isaac Sim 5.1 (scripts/fetch_assets.py)
FRANKA = Path(__file__).resolve().parents[1] / "assets/nvidia/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
