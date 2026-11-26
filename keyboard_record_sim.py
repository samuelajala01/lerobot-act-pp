
import time
import queue
from pathlib import Path

import numpy as np
from pynput import keyboard

import draccus
from lerobot.robots.sim_robot.config_sim_robot import SimRobotConfig
from lerobot.robots.sim_robot.sim_robot import SimRobot
from lerobot.datasets.lerobot_dataset import LeRobotDataset


FPS = 30
TASK = "Put all four cubes in the green box"

REPO_ID = "local/so101-four-cubes"
ROOT = "./datasets/so101-four-cubes"


# Keys: positive / negative movement for each joint
# Speeds are degrees per second, except the gripper (0-100)


MOVES = {
    "a": (0, -35), "d": (0, 35),   # base
    "w": (1, 25),  "s": (1, -25),  # shoulder
    "e": (2, 25),  "c": (2, -25),  # elbow
    "r": (3, 30),  "f": (3, -30),  # wrist pitch
    "t": (4, 40),  "g": (4, -40),  # wrist rotation
    "y": (5, 60),  "h": (5, -60),  # gripper
}

LIMITS = [
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-100, 100),
    (-180, 180),
    (0, 100),
]

events = queue.Queue()
pressed = set()


def on_press(key):
    events.put(("press", key))


def on_release(key):
    events.put(("release", key))


def make_features(state_names, action_names, front, wrist):
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_names),),
            "names": state_names,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_names),),
            "names": action_names,
        },
        "observation.images.front": {
            "dtype": "video",
            "shape": front.shape,
            "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video",
            "shape": wrist.shape,
            "names": ["height", "width", "channels"],
        },
    }


def open_dataset(features, robot_type):
    """
    Resume an existing dataset, or create it if it doesn't exist yet.
    Never overwrite an existing dataset.
    """
    root = Path(ROOT)
    metadata_file = root / "meta" / "info.json"

    if metadata_file.is_file():
        print(f"\nExisting dataset found: {root}")
        print("Resuming dataset and appending new episodes...")

        dataset = LeRobotDataset.resume(
            repo_id=REPO_ID,
            root=root,
        )

        print(f"Existing episodes: {dataset.meta.total_episodes}")
        return dataset

    if root.exists() and any(root.iterdir()):
        raise FileExistsError(
            f"\nDataset directory exists but has no valid LeRobot metadata: {root}\n"
            "I won't overwrite or delete its contents. Inspect the directory first."
        )

    print("\nNo existing dataset found. Creating a new dataset...")

    return LeRobotDataset.create(
        repo_id=REPO_ID,
        root=root,
        fps=FPS,
        robot_type=robot_type,
        features=features,
        use_videos=True,
    )


def main():
    config = draccus.parse(
        SimRobotConfig,
        args=[
            "--env.type=envhub",
            "--env.hub_path=./so101-tabletop-mujoco",
            "--env.task=so101_tabletop",
            "--env.server.endpoint=tcp/127.0.0.1:7448",
        ],
    )

    robot = SimRobot(config)
    dataset = None
    listener = None

    try:
        robot.connect()
        obs = robot.get_observation()

        state_names = list(robot._state_feature.names)
        action_names = list(robot.descriptor.action_feature.names)

        if len(action_names) != 6:
            raise RuntimeError(
                f"Expected six joint actions, got {action_names}"
            )

        target = np.array(
            [obs[name] for name in action_names],
            dtype=np.float32,
        )

        features = make_features(
            state_names,
            action_names,
            obs["front"],
            obs["wrist"],
        )

        # Create a dataset once; resume it on subsequent runs.
        dataset = open_dataset(features, robot.robot_type)

        listener = keyboard.Listener(
            on_press=on_press,
            on_release=on_release,
        )
        listener.start()

        print("\nKEYBOARD CONTROL")
        print("a/d : base")
        print("w/s : shoulder")
        print("e/c : elbow")
        print("r/f : wrist pitch")
        print("t/g : wrist rotation")
        print("y/h : gripper")
        print("RIGHT ARROW or n : save episode and reset")
        print("LEFT ARROW or x  : discard episode and reset")
        print("ESC or q          : finish and exit")
        print("\nKeep the terminal focused while controlling the robot.")
        print("Move the arm slowly. Only save successful demonstrations.\n")

        frame_count = 0
        last_time = time.perf_counter()
        running = True

        while running:
            loop_start = time.perf_counter()
            dt = min(loop_start - last_time, 0.1)
            last_time = loop_start

            while not events.empty():
                event, key = events.get_nowait()

                if event == "press":
                    if (
                        key == keyboard.Key.esc
                        or key == keyboard.KeyCode.from_char("q")
                    ):
                        running = False

                    elif (
                        key == keyboard.Key.right
                        or key == keyboard.KeyCode.from_char("n")
                    ):
                        if frame_count:
                            dataset.save_episode()
                            print(
                                f"Saved episode ({frame_count} frames)"
                            )

                        frame_count = 0
                        pressed.clear()
                        robot.start_episode()

                        target = np.array(
                            [
                                robot.get_observation()[name]
                                for name in action_names
                            ],
                            dtype=np.float32,
                        )

                    elif (
                        key == keyboard.Key.left
                        or key == keyboard.KeyCode.from_char("x")
                    ):
                        if frame_count:
                            dataset.clear_episode_buffer()
                            print("Discarded current episode")

                        frame_count = 0
                        pressed.clear()
                        robot.start_episode()

                        target = np.array(
                            [
                                robot.get_observation()[name]
                                for name in action_names
                            ],
                            dtype=np.float32,
                        )

                    elif hasattr(key, "char") and key.char:
                        pressed.add(key.char.lower())

                elif event == "release":
                    if hasattr(key, "char") and key.char:
                        pressed.discard(key.char.lower())

            if not running:
                break

            # Update absolute joint targets from held keys.
            for key in pressed:
                if key in MOVES:
                    joint, speed = MOVES[key]
                    target[joint] += speed * dt

            # Enforce joint limits.
            for i, (low, high) in enumerate(LIMITS):
                target[i] = np.clip(target[i], low, high)

            obs = robot.get_observation()

            state = np.array(
                [obs[name] for name in state_names],
                dtype=np.float32,
            )

            action = target.copy()

            dataset.add_frame({
                "observation.state": state,
                "action": action,
                "observation.images.front": obs["front"],
                "observation.images.wrist": obs["wrist"],
                "task": TASK,
            })

            robot.send_action({
                name: float(value)
                for name, value in zip(action_names, action)
            })

            frame_count += 1

            if robot.episode_ended:
                dataset.save_episode()
                print(
                    f"Task ended; saved episode ({frame_count} frames)"
                )

                frame_count = 0
                pressed.clear()
                robot.start_episode()

                target = np.array(
                    [
                        robot.get_observation()[name]
                        for name in action_names
                    ],
                    dtype=np.float32,
                )

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0, 1 / FPS - elapsed))

        # Save any remaining frames before exiting.
        if frame_count:
            dataset.save_episode()
            print(f"Saved final episode ({frame_count} frames)")

    finally:
        if listener is not None:
            listener.stop()

        try:
            if dataset is not None:
                dataset.finalize()
                print(f"\nDataset finalized at: {ROOT}")
        finally:
            robot.disconnect()


if __name__ == "__main__":
    main()
