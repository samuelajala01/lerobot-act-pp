from huggingface_hub import snapshot_download

repo_id = "lerobot/so101-tabletop-mujoco"

path = snapshot_download(
    repo_id=repo_id,
    repo_type="model"
)

print("Environment downloaded successfully!")
print("Location:", path)
