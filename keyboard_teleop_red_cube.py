import time
import queue
from pathlib import Path

import cv2
import numpy as np
from pynput import keyboard

import draccus
from lerobot.robots.sim_robot.config_sim_robot import SimRobotConfig
from lerobot.robots.sim_robot.sim_robot import SimRobot
from lerobot.datasets.lerobot_dataset import LeRobotDataset


FPS = 30
# ALWAYS pick the red cube. ACT is not language-conditioned: it learns whichever
# cube your demos consistently pick. Mixed choices -> hesitant/averaged behaviour.


TASK = "Put the red cube in the green box"

REPO_ID = "local/so101-one-red-cube"
ROOT = "./datasets/so101-one-red-cube"

MIN_EPISODE_FRAMES = 30     # refuse to save tiny episodes
MAX_IDLE_FRAMES = 5         # stop recording after this many consecutive still frames
TRIM_IDLE = True
AUTO_SAVE_ON_END = False    # False: when the env ends an episode, wait for you (n = save, x = discard)

WINDOW = "SO101 teleop (front | wrist)"
DISPLAY_SCALE = 1.5         # bump up/down to resize the viewer window


# Keys: positive / negative movement for each joint
# Max speeds are degrees per second, except the gripper (0-100)
MOVES = {
    "a": (0, -30), "d": (0, 30),   # base
    "w": (1, 20),  "s": (1, -20),  # shoulder
    "e": (2, 20),  "c": (2, -20),  # elbow
    "r": (3, 25),  "f": (3, -25),  # wrist pitch
    "t": (4, 35),  "g": (4, -35),  # wrist rotation
    "y": (5, 50),  "h": (5, -50),  # gripper
}

# Velocity ramp: how fast joint velocity can change (units/s^2). Smooths key taps.
ACCEL = np.array([120, 100, 100, 120, 150, 250], dtype=np.float32)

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


def _to_bgr_uint8(img):
    img = np.asarray(img)
    if img.dtype != np.uint8:
        img = (np.clip(img, 0, 1) * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))  # CHW -> HWC
    return cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_RGB2BGR)


def show_frame(obs, status):
    # Recreate the window if it was closed (e.g. user hit the X)
    try:
        if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    except cv2.error:
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)

    front = _to_bgr_uint8(obs["front"])
    wrist = _to_bgr_uint8(obs["wrist"])

    # match heights so we can stack side by side
    h = front.shape[0]
    if wrist.shape[0] != h:
        w = int(wrist.shape[1] * h / wrist.shape[0])
        wrist = cv2.resize(wrist, (w, h))

    cv2.putText(front, "FRONT", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(wrist, "WRIST", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    canvas = np.hstack([front, wrist])
    cv2.putText(canvas, status, (8, canvas.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    if DISPLAY_SCALE != 1.0:
        canvas = cv2.resize(canvas, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE)

    cv2.imshow(WINDOW, canvas)
    cv2.waitKey(1)  # required to pump GUI events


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
    """Resume an existing dataset, or create it. Never overwrite."""
    root = Path(ROOT)
    metadata_file = root / "meta" / "info.json"

    if metadata_file.is_file():
        print(f"\nExisting dataset found: {root}")
        print("Resuming dataset and appending new episodes...")
        dataset = LeRobotDataset.resume(repo_id=REPO_ID, root=root)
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


def read_target(robot, action_names):
    obs = robot.get_observation()
    return np.array([obs[n] for n in action_names], dtype=np.float32)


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
        last_obs = obs

        state_names = list(robot._state_feature.names)
        action_names = list(robot.descriptor.action_feature.names)

        if len(action_names) != 6:
            raise RuntimeError(f"Expected six joint actions, got {action_names}")

        target = read_target(robot, action_names)
        vel = np.zeros(6, dtype=np.float32)

        features = make_features(state_names, action_names, obs["front"], obs["wrist"])
        dataset = open_dataset(features, robot.robot_type)

        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        show_frame(obs, "starting...")

        listener = keyboard.Listener(on_press=on_press, on_release=on_release)
        listener.start()

        print("\nKEYBOARD CONTROL")
        print("a/d : base")
        print("w/s : shoulder")
        print("e/c : elbow")
        print("r/f : wrist pitch")
        print("t/g : wrist rotation")
        print("y/h : gripper")
        print("SPACE            : pause / resume (nothing recorded while paused)")
        print("RIGHT ARROW or n : save episode and reset")
        print("LEFT ARROW or x  : discard episode and reset")
        print("ESC or q          : finish and exit")
        print("\nTask: pick the RED cube every time, put it in the green box.")
        print("Move slowly and smoothly. Save only clean demos.\n")

        frame_count = 0
        idle_count = 0
        paused = False
        ended = False
        last_time = time.perf_counter()
        running = True

        def busy(msg):
            show_frame(last_obs, msg)

        def new_episode():
            nonlocal frame_count, idle_count, target, vel, paused, ended
            busy("RESETTING...")
            frame_count = 0
            idle_count = 0
            paused = False
            ended = False
            pressed.clear()
            vel[:] = 0.0
            robot.start_episode()
            target = read_target(robot, action_names)
            show_frame(robot.get_observation(), "NEW EPISODE")

        def save_current():
            if frame_count >= MIN_EPISODE_FRAMES:
                busy(f"SAVING {frame_count} frames (encoding video, may freeze)...")
                dataset.save_episode()
                print(f"Saved episode ({frame_count} frames)")
            else:
                dataset.clear_episode_buffer()
                print(f"Too short ({frame_count} frames), discarded")

        while running:
            loop_start = time.perf_counter()
            dt = min(loop_start - last_time, 0.1)
            last_time = loop_start

            while not events.empty():
                event, key = events.get_nowait()

                if event == "press":
                    if key == keyboard.Key.esc or key == keyboard.KeyCode.from_char("q"):
                        running = False

                    elif key == keyboard.Key.space and not ended:
                        paused = not paused
                        pressed.clear()
                        vel[:] = 0.0
                        if paused:
                            print("PAUSED (not recording)")
                        else:
                            # re-sync so there is no jump on resume
                            target = read_target(robot, action_names)
                            print("RESUMED")

                    elif key == keyboard.Key.right or key == keyboard.KeyCode.from_char("n"):
                        if frame_count:
                            save_current()
                        new_episode()

                    elif key == keyboard.Key.left or key == keyboard.KeyCode.from_char("x"):
                        if frame_count:
                            dataset.clear_episode_buffer()
                            print("Discarded current episode")
                        new_episode()

                    elif hasattr(key, "char") and key.char:
                        if not paused and not ended:
                            pressed.add(key.char.lower())

                elif event == "release":
                    if hasattr(key, "char") and key.char:
                        pressed.discard(key.char.lower())

            if not running:
                break

            if ended:
                show_frame(last_obs, f"EPISODE ENDED | {frame_count} frames | n = save, x = discard")
                time.sleep(1 / FPS)
                continue

            if paused:
                obs = robot.get_observation()
                last_obs = obs
                show_frame(obs, f"PAUSED | frames: {frame_count}")
                time.sleep(1 / FPS)
                continue

            # Desired velocity from held keys (opposite keys cancel).
            desired = np.zeros(6, dtype=np.float32)
            for key in pressed:
                if key in MOVES:
                    joint, speed = MOVES[key]
                    desired[joint] += speed

            # Ramp velocity toward desired: smooth start/stop.
            vel += np.clip(desired - vel, -ACCEL * dt, ACCEL * dt)
            target += vel * dt

            for i, (low, high) in enumerate(LIMITS):
                if not (low < target[i] < high):
                    vel[i] = 0.0
                target[i] = np.clip(target[i], low, high)

            obs = robot.get_observation()
            last_obs = obs
            state = np.array([obs[name] for name in state_names], dtype=np.float32)
            action = target.copy()

            moving = bool(np.any(np.abs(vel) > 0.5) or pressed)
            idle_count = 0 if moving else idle_count + 1
            record_this = (not TRIM_IDLE) or idle_count <= MAX_IDLE_FRAMES

            if record_this:
                dataset.add_frame({
                    "observation.state": state,
                    "action": action,
                    "observation.images.front": obs["front"],
                    "observation.images.wrist": obs["wrist"],
                    "task": TASK,
                })
                frame_count += 1

            show_frame(obs, f"{'REC' if record_this else 'IDLE (not recording)'} | frames: {frame_count}")

            robot.send_action({name: float(v) for name, v in zip(action_names, action)})

            if robot.episode_ended:
                if AUTO_SAVE_ON_END:
                    save_current()
                    new_episode()
                else:
                    ended = True
                    pressed.clear()
                    vel[:] = 0.0
                    print(f"EPISODE ENDED by env ({frame_count} frames). n = save, x = discard")

            elapsed = time.perf_counter() - loop_start
            time.sleep(max(0, 1 / FPS - elapsed))

        if frame_count:
            save_current()

    finally:
        if listener is not None:
            listener.stop()

        cv2.destroyAllWindows()

        try:
            if dataset is not None:
                dataset.finalize()
                print(f"\nDataset finalized at: {ROOT}")
        finally:
            robot.disconnect()


if __name__ == "__main__":
    main()