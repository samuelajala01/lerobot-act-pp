#!/usr/bin/env python3
"""Scripted pick-and-place collector (v2) for the local so101-tabletop-mujoco env.

Changes vs v1: tilted approach (no forced top-down), straight-line EE motion at
constant speed, position-dominant IK, auto save/discard, N_CUBES switch.
"""

from __future__ import annotations

import os
import select
import sys
import termios
import tty
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ENV_PATH = Path("./so101-tabletop-mujoco").resolve()
REPO_ID = "your-username/so101-tabletop-scripted-50"  # change me
ROOT = Path("./data/so101_tabletop_scripted")
NUM_EPISODES = 50
FPS = 30

N_CUBES = 1             # start with 1 for ACT, then raise to 4
AUTO_SAVE = True        # save when all N_CUBES are in the box, else discard

HOME = np.array([0.0, -60.0, 60.0, 35.0, 0.0, 30.0], dtype=np.float32)
GRIPPER_OPEN = 90.0
GRIPPER_CLOSE = 8.0
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
CUBE_NAMES = ("red_cube", "green_cube", "blue_cube", "yellow_cube")
BOX_NAME = "box"
TASK = "Put all the cubes in the green box." if N_CUBES > 1 else "Put the cube in the green box."

TOOL_AXIS = 2           # column of site_xmat that points along the fingers. CHECK at HOME print.
PITCH_DEG = 50.0        # approach tilt below horizontal (90 = straight down)
ORI_W = 0.05            # orientation weight; keep small, SO-101 has 5 DOF
EE_SPEED = 0.004        # m per step (~12 cm/s at 30 fps)
MAX_STEP_DEG = 4.0      # per-step joint delta cap
POS_TOL = 0.008
GRASP_Z_OFFSET = 0.005
HOVER_H = 0.12
BOX_SLOTS = [(-0.03, -0.03), (0.03, -0.03), (-0.03, 0.03), (0.03, 0.03)]


class Restart(Exception):
    pass


class Keys:
    def __enter__(self):
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *args):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def _read(self):
        return os.read(self.fd, 1).decode(errors="ignore").lower()

    def poll(self):
        readable, _, _ = select.select([self.fd], [], [], 0)
        if not readable:
            return
        ch = self._read()
        if ch == "r":
            raise Restart()
        if ch == "q":
            raise KeyboardInterrupt()

    def wait_choice(self, prompt):
        print(prompt, flush=True)
        while True:
            select.select([self.fd], [], [], None)
            ch = self._read()
            if ch in ("y", "n", "r", "q"):
                return ch


class Ctx:
    def __init__(self, env, dataset, keys):
        self.env, self.dataset, self.keys = env, dataset, keys
        self.world = self.ee_site = self.obs = self.q_cmd = None
        self.base_xy = None

    def reset(self, seed):
        out = self.env.reset(seed=seed)
        self.obs = out[0] if isinstance(out, tuple) else out
        self.world = self.env._ensure_world()
        m = self.world.model
        self.ee_site = find_ee_site(m)
        self.q_cmd = self.world.joint_state().astype(np.float32).copy()
        jid = m.joint("shoulder_pan").id
        self.base_xy = self.world.data.xanchor[jid][:2].copy()

    def step(self, action):
        """Record (obs_t, action_t) then step, so pairs are aligned."""
        self.keys.poll()
        action = np.asarray(action, dtype=np.float32)
        record(self.dataset, self.obs, action)
        self.obs, _, terminated, truncated, _ = self.env.step(action)
        self.q_cmd = action.copy()
        self.world = self.env._ensure_world()
        return terminated or truncated

    def ee(self):
        return self.world.data.site_xpos[self.ee_site].copy()


def load_single_env():
    sys.path.insert(0, str(ENV_PATH))
    from env import SO101Env, DEFAULTS

    return SO101Env(**DEFAULTS)


def find_ee_site(model):
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
    if sid < 0:
        raise RuntimeError("site 'gripperframe' missing")
    return sid


def body_pos(world, name):
    bid = mujoco.mj_name2id(world.model, mujoco.mjtObj.mjOBJ_BODY, name)
    return world.data.xpos[bid].copy()


def arm_dofadr(model):
    return np.array([model.joint(n).dofadr[0] for n in JOINTS[:5]], dtype=int)


def check_units(ctx):
    w = ctx.world
    qadr = [w.model.joint(n).qposadr[0] for n in JOINTS[:5]]
    js = w.joint_state()[:5]
    qd = np.rad2deg(w.data.qpos[qadr])
    print("joint_state[:5] :", np.round(js, 2))
    print("qpos (deg)[:5]  :", np.round(qd, 2))
    if not np.allclose(js, qd, atol=2.0):
        print("WARNING: joint_state != qpos in degrees -> IK needs unit/offset/sign conversion!")
    xmat = w.data.site_xmat[ctx.ee_site].reshape(3, 3)
    for i in range(3):
        print(f"gripperframe axis {i}:", np.round(xmat[:, i], 2))
    print("ee pos:", np.round(ctx.ee(), 3), " base xy:", np.round(ctx.base_xy, 3))


def record(dataset, obs, action):
    dataset.add_frame({
        "observation.state": np.asarray(obs["agent_pos"], dtype=np.float32),
        "observation.images.front": obs["pixels"]["front"],
        "observation.images.wrist": obs["pixels"]["wrist"],
        "action": np.asarray(action, dtype=np.float32),
        "task": TASK,
    })


def approach_dir(ctx, xy):
    """Unit vector pointing outward from the base toward xy, tilted down by PITCH_DEG."""
    d = xy - ctx.base_xy
    n = np.linalg.norm(d)
    d = d / n if n > 1e-6 else np.array([1.0, 0.0])
    p = np.deg2rad(PITCH_DEG)
    return np.array([np.cos(p) * d[0], np.cos(p) * d[1], -np.sin(p)])


def ik_step(ctx, target_pos, approach):
    """One damped-least-squares step toward target_pos; gripper command unchanged."""
    model, data = ctx.world.model, ctx.world.data
    dadr = arm_dofadr(model)
    pos_err = target_pos - data.site_xpos[ctx.ee_site]
    axis = data.site_xmat[ctx.ee_site].reshape(3, 3)[:, TOOL_AXIS]
    rot_err = np.cross(axis, approach)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jacp, jacr, ctx.ee_site)
    J = np.vstack([jacp[:, dadr], ORI_W * jacr[:, dadr]])
    err = np.concatenate([pos_err, ORI_W * rot_err])
    dq = J.T @ np.linalg.solve(J @ J.T + 0.05 * np.eye(6), err)
    step = np.clip(np.rad2deg(dq) * 0.6, -MAX_STEP_DEG, MAX_STEP_DEG)
    q = ctx.q_cmd.astype(np.float64).copy()   # integrate from last command, not lagging state
    q[:5] = np.clip(q[:5] + step, -170.0, 170.0)
    return ctx.step(q.astype(np.float32))


def move_line(ctx, goal, approach, max_steps=200):
    """Straight-line EE motion to goal at constant speed."""
    for _ in range(max_steps):
        cur = ctx.ee()
        d = goal - cur
        dist = np.linalg.norm(d)
        if dist < POS_TOL:
            return True
        wp = cur + d / dist * min(EE_SPEED, dist)
        if ik_step(ctx, wp, approach):
            return False
    return False


def move_joints(ctx, target_q, steps):
    start = ctx.q_cmd.copy()
    for i in range(steps):
        a = (i + 1) / steps
        if ctx.step((1.0 - a) * start + a * target_q):
            break


def grip(ctx, g, steps):
    start = ctx.q_cmd.copy()
    for i in range(steps):
        a = start.copy()
        a[5] = start[5] + (g - start[5]) * (i + 1) / steps
        if ctx.step(a):
            break


def pick_and_place_one_cube(ctx, cube_name, slot):
    cube = body_pos(ctx.world, cube_name)
    box = body_pos(ctx.world, BOX_NAME)
    dx, dy = BOX_SLOTS[slot % len(BOX_SLOTS)]

    ap_cube = approach_dir(ctx, cube[:2])
    hover = cube.copy(); hover[2] += HOVER_H
    grasp = cube.copy(); grasp[2] += GRASP_Z_OFFSET

    box_xy = box[:2] + np.array([dx, dy])
    ap_box = approach_dir(ctx, box_xy)
    above = np.array([box_xy[0], box_xy[1], box[2] + HOVER_H + 0.03])
    place = np.array([box_xy[0], box_xy[1], box[2] + 0.06])

    grip(ctx, GRIPPER_OPEN, 10)
    move_line(ctx, hover, ap_cube)
    move_line(ctx, grasp, ap_cube)
    grip(ctx, GRIPPER_CLOSE, 20)
    move_line(ctx, hover, ap_cube)
    move_line(ctx, above, ap_box)
    move_line(ctx, place, ap_box)
    grip(ctx, GRIPPER_OPEN, 15)
    move_line(ctx, above, ap_box)


def open_dataset():
    names = [f"{n}.pos" for n in JOINTS]
    cam = {"dtype": "video", "shape": (480, 640, 3), "names": ["height", "width", "channels"]}
    features = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": names},
        "observation.images.front": dict(cam),
        "observation.images.wrist": dict(cam),
        "action": {"dtype": "float32", "shape": (6,), "names": names},
    }
    if (ROOT / "meta" / "info.json").is_file():
        print(f"Appending to {ROOT}")
        return LeRobotDataset.resume(repo_id=REPO_ID, root=ROOT)
    print(f"Creating {ROOT}")
    return LeRobotDataset.create(
        repo_id=REPO_ID, fps=FPS, root=ROOT,
        robot_type="so_follower", features=features, use_videos=True,
    )


def discard(dataset):
    if hasattr(dataset, "clear_episode_buffer"):
        dataset.clear_episode_buffer()
    else:
        dataset.episode_buffer = None


def main():
    env = load_single_env()
    dataset = open_dataset()
    saved = 0
    episode = 0
    print("Keys:  r restart episode    q quit" + ("" if AUTO_SAVE else "    (y/n at end)"))

    try:
        with Keys() as keys:
            ctx = Ctx(env, dataset, keys)
            while saved < NUM_EPISODES:
                print(f"\n=== Episode attempt {episode} (saved {saved}) ===", flush=True)
                ctx.reset(seed=episode)
                if episode == 0:
                    check_units(ctx)
                try:
                    move_joints(ctx, HOME, 30)
                    slot = 0
                    for name in CUBE_NAMES[:N_CUBES]:
                        for attempt in range(2):
                            before = ctx.world.cubes_in_box()
                            print(f"  picking {name} (try {attempt + 1})", flush=True)
                            pick_and_place_one_cube(ctx, name, slot)
                            if ctx.world.cubes_in_box() > before:
                                slot += 1
                                break
                    move_joints(ctx, HOME, 30)
                except Restart:
                    discard(dataset)
                    print("  restarted", flush=True)
                    episode += 1
                    continue

                n = ctx.world.cubes_in_box()
                if AUTO_SAVE:
                    ok = n >= N_CUBES
                else:
                    c = keys.wait_choice(f"  {n}/{N_CUBES} in box. y save / n discard / r restart / q quit")
                    if c == "q":
                        discard(dataset)
                        break
                    ok = c == "y"
                if ok:
                    dataset.save_episode()
                    saved += 1
                    print(f"  saved ({n}/{N_CUBES})", flush=True)
                else:
                    discard(dataset)
                    print(f"  discarded ({n}/{N_CUBES})", flush=True)
                episode += 1
    except KeyboardInterrupt:
        discard(dataset)
        print("\nquit", flush=True)
    finally:
        env.close()
        print(f"Saved {saved} episodes in {ROOT}")


if __name__ == "__main__":
    main()