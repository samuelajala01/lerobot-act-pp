```
lerobot-act-pp/
├── datasets/
│   ├── so101-one-red-cube/
│   └── another-dataset/
│
├── scripts/
│   └── episode.py 
│   └── so101-one-red-cube/
│
├── episode_reviews/
│   ├── so101-one-red-cube/
│   │   ├── clips/
│   │   └── manifest.json
│   └── another-dataset/
│       ├── clips/
│       └── manifest.json
│
└── 
```

Download the environment
```
python download_env.py
```

----------------------
to run the envhub server: 
```
lerobot-env-server --envhub=./so101-tabletop-mujoco --docker=false
```

for simulation task recording, while env server is running
```
python keyboard_record_sim.py
```

---------------------------
from the root:
```
python scripts/review_episodes.py
```

On adding another dataset, 
```
python scripts/review_episodes.py datasets/another-dataset
```
It automatically creates a separate review directory.

- 
If two datasets have the same folder name, give one a different output name:
```
python scripts/review_episodes.py datasets/another-dataset --name another-dataset-v2
```


## Uploading the Dataset
- put this in your .env
```
export HF_USER="your-huggingface-username"
export DATASET_ID="$HF_USER/so101-red-cube-pick"
export DATASET_PATH="$PWD/datasets/so101-one-red-cube-clean"
```
- Upload using LeRobot's dataset API
Run this directly in your terminal:
```
python - <<'PY'
import os
from lerobot.datasets.lerobot_dataset import LeRobotDataset

repo_id = os.environ["DATASET_ID"]
root = os.environ["DATASET_PATH"]

print("Loading cleaned dataset...")
dataset = LeRobotDataset(repo_id=repo_id, root=root)

print(f"Episodes: {dataset.meta.total_episodes}")
print(f"Frames:   {dataset.meta.total_frames}")
print(f"FPS:      {dataset.fps}")
print(f"Features: {list(dataset.features.keys())}")

assert dataset.meta.total_episodes == 27, "Unexpected episode count"
assert dataset.meta.total_frames == 4808, "Unexpected frame count"

print(f"\nUploading to {repo_id}...")
dataset.push_to_hub(
    private=True,
    tags=["lerobot", "so101", "act", "imitation-learning"],
)

print("\nUpload complete!")
print(f"https://huggingface.co/datasets/{repo_id}")
PY
```