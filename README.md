# LeRobot ACT PP Project

This project was created as my hello world project to explore robot learning. 

| Front camera | Wrist camera |
|:---:|:---:|
| <video src="./media/dataset_samples/episode_front.mp4" autoplay muted loop playsinline controls width="100%"></video> | <video src="./media/dataset_samples/episode_wrist.mp4" autoplay muted loop playsinline controls width="100%"></video> |

This repo allows for collection, reviewing, cleaning, and uploading SO-101 tabletop manipulation demonstrations using a MuJoCo simulation environment and LeRobot datasets.

The current project workflow is focused on a **single red-cube pick-and-place task**, with additional datasets and environment assets retained for experimentation.

## Project Goals

- Record synchronized robot demonstrations with front and wrist camera video.
- Review episodes individually and identify failed demonstrations.
- Remove failed episodes while preserving dataset data and video metadata.
- Upload curated datasets to Hugging Face for ACT/ACT++ policy training and evaluation.
- Evaluate and compare policy performance across various dataset and training setups

## Repository Structure

```text
lerobot-act-pp/
├── datasets/                         # Local LeRobot datasets
│   ├── so101-one-red-cube/           # Original red-cube dataset
│   └── so101-four-cubes/             # Multi-cube recording dataset
├── data/                             # Additional recorded or downloaded dataset assets
├── so101-tabletop-mujoco/            # MuJoCo environment and robot assets
│   ├── env.py
│   └── so101_tabletop.xml
├── scripts/
│   ├── clean_dataset.py              # Creates a curated copy without failed episodes
│   └── review_episodes.py            # Splits episodes into front/wrist review clips
├── outputs/episode_reviews/          # Generated episode clips and manifests
├── diffusion_pusht_migrated/         # Migrated policy/model files
├── download_env.py                   # Downloads or prepares the environment assets
├── keyboard_record_sim.py            # Records demonstrations in the simulation
├── keyboard_teleop_red_cube.py       # Red-cube keyboard teleoperation script
├── requirements.txt                  # Python environment export
├── media/                            # Sample media for demonstration
│   └── dataset_samples/               # Example front/wrist video pairs
│       ├── episode_front.mp4
│       └── episode_wrist.mp4
└── README.md
```

## Requirements

- Linux environment
- Conda or another Python environment manager
- LeRobot and its dataset tools
- MuJoCo simulation dependencies
- FFmpeg
- A Hugging Face account and access token, when uploading datasets

Install the project dependencies in an activated environment:

```bash
pip install -r requirements.txt
```

> The required packages are environment-specific. Use the LeRobot environment that provides `lerobot-edit-dataset` and `LeRobotDataset`.

## How to Run

### 1. Download the simulation environment

From the project root:

```bash
python download_env.py
```

### 2. Start the environment server

```bash
lerobot-env-server --envhub=./so101-tabletop-mujoco --docker=false
```

Keep this process running while recording demonstrations.

### 3. Record simulation demonstrations

In a second terminal, from the project root:

```bash
python keyboard_teleop_red_cube.py
```

The script can create a new LeRobot dataset or resume an existing one. It records synchronized front and wrist camera observations together with robot state and actions.

Use the terminal keyboard controls to move the robot. Keep the terminal focused during recording:

- `a` / `d`: base
- `w` / `s`: shoulder
- `e` / `c`: elbow
- `r` / `f`: wrist pitch
- `t` / `g`: wrist rotation
- `y` / `h`: gripper
- Right Arrow / `n`: save the current episode
- Left Arrow / `x`: discard the current episode
- Escape / `q`: finish recording

### 4. Review episodes

Generate synchronized front and wrist clips for every episode in the default dataset:

```bash
python scripts/review_episodes.py
```

Review a specific dataset:

```bash
python scripts/review_episodes.py datasets/so101-four-cubes
```

Set a custom review-folder name:

```bash
python scripts/review_episodes.py datasets/another-dataset --name another-dataset-v2
```

Generated files are written to:

```text
outputs/episode_reviews/<dataset-name>/
├── clips/
│   ├── episode_000_front.mp4
│   └── episode_000_wrist.mp4
└── manifest.json
```

The source dataset is not modified. Existing generated clips are replaced safely, and stale clips are removed after a successful run.

### 5. Identify failed episodes

Add failed, zero-based episode indices to a text file separated by spaces, commas, semicolons, or newlines. For example:

```text
2
5
8
13
```

You can also pass the episode indices directly to the cleanup script.

### 6. Clean the dataset

Preview the cleanup without changing files:

```bash
python scripts/clean_dataset.py \
  --dataset datasets/so101-one-red-cube \
  --failed 2 5 8 13 \
  --dry-run
```

Create a cleaned copy:

```bash
python scripts/clean_dataset.py \
  --dataset datasets/so101-one-red-cube \
  --failed 2 5 8 13
```

By default, the cleaned dataset is saved next to the source as:

```text
datasets/so101-one-red-cube-clean/
```

Alternatively, use an episode file or choose a custom output directory:

```bash
python scripts/clean_dataset.py \
  --dataset datasets/so101-one-red-cube \
  --failed-file episode_reviews/so101-one-red-cube/failed_episodes.txt

python scripts/clean_dataset.py \
  --dataset datasets/so101-one-red-cube \
  --failed 2 5 8 13 \
  --output datasets/so101-one-red-cube-curated
```

The original dataset is never modified. The cleanup rebuilds the data, episode metadata, and both camera video streams.

## Uploading a Dataset to Hugging Face

Add your Hugging Face configuration to `.env`:

```bash
export HF_USER="your-huggingface-username"
export DATASET_ID="$HF_USER/so101-red-cube-pick"
export DATASET_PATH="$PWD/datasets/so101-one-red-cube-clean"
```

Load the environment variables:

```bash
source .env
```

Then upload the cleaned dataset:

```bash
python - <<'PY'
import os
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = os.environ["DATASET_ID"]
root = os.environ["DATASET_PATH"]

dataset = LeRobotDataset(repo_id=repo_id, root=root)

print(f"Episodes: {dataset.meta.total_episodes}")
print(f"Frames:   {dataset.meta.total_frames}")
print(f"FPS:      {dataset.fps}")
print(f"Features: {list(dataset.features.keys())}")

# Verify the currently curated red-cube dataset before uploading.
assert dataset.meta.total_episodes == 27, "Unexpected episode count"
assert dataset.meta.total_frames == 4808, "Unexpected frame count"

dataset.push_to_hub(
    private=True,
    tags=["lerobot", "so101", "act", "imitation-learning"],
)

print("\nUpload complete!")
print(f"https://huggingface.co/datasets/{repo_id}")
PY
```

## Current Dataset and Project Status

- Red-cube simulation demonstrations are recorded and available locally.
- Episode review clips can be generated for manual success/failure assessment.
- Dataset cleanup removes selected episodes and preserves synchronized camera data.
- A curated red-cube dataset has an expected 27 episodes and 4,808 frames.

## Ongoing and Planned Work

- [ ] Finish episode-by-episode review and document failed demonstrations.
- [ ] Create the final cleaned red-cube dataset.
- [ ] Verify camera synchronization and final frame counts.
- [ ] Upload the curated dataset to Hugging Face.
- [ ] Train an ACT/ACT++ policy on the cleaned dataset.
- [ ] Evaluate the trained policy in the SO-101 tabletop environment.
- [ ] Collect additional demonstrations for recovery and edge cases.
- [ ] Extend review and cleanup workflows to the four-cube task.