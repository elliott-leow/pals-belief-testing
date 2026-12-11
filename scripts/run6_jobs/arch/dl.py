"""GPU run 6 on the ARCH cluster: download one model into $HF_HOME (weights as safetensors only; some repositories also
hold .bin or .onnx copies). Called by worker.sbatch before a task; the worker deletes the model after the task."""
import sys

from huggingface_hub import snapshot_download

PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.jinja", "tokenizer*"]
path = snapshot_download(sys.argv[1], allow_patterns=PATTERNS)
print("downloaded", sys.argv[1], "->", path, flush=True)
