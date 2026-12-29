import os, sys
from huggingface_hub import hf_hub_download
repo = "Nanbeige/Nanbeige4.3-3B-GGUF"
rev = "fe50591c889c2beeb957f0bc39a9bec23783846f"
fname = "Nanbeige4.3-3B-Q4_K_M.gguf"
token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
path = hf_hub_download(repo_id=repo, filename=fname, revision=rev, token=token, resume_download=True)
print("DOWNLOADED:", path)
