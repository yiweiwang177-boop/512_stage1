from pathlib import Path
import os

from huggingface_hub import snapshot_download


def _results_root() -> Path:
    return Path(os.environ.get("nnUNet_results", r"D:\nnUNet_data\nnUNet_results"))


snapshot_download(
    repo_id="Eyened/OCT-ONH",
    local_dir=str(_results_root()),
    allow_patterns="model/*",
)
