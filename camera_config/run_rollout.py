"""Start the stock rollout with the configured camera profiles."""
from camera_config import install_lerobot_camera_defaults
from lerobot.scripts.lerobot_rollout import main

if __name__ == "__main__":
    install_lerobot_camera_defaults()
    main()
