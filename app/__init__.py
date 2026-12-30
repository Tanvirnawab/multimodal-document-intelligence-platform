import os
from pathlib import Path

# Must be set before any Hugging Face import; keeps multi-GB model files inside the project.
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / ".cache" / "huggingface"))
