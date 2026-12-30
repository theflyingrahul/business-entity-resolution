"""Prints what the cross-encoder run needs and what is missing. Installs nothing.

    python scripts/check_gpu_env.py
"""

import importlib
import shutil
import subprocess

NEEDED = ["numpy", "pandas", "pyarrow", "anyascii", "rapidfuzz", "lightgbm", "torch", "transformers",
          "sentencepiece", "google.protobuf", "tiktoken"]
PIP_NAME = {"google.protobuf": "protobuf"}

missing = []
for mod in NEEDED:
    try:
        m = importlib.import_module(mod)
        print(f"  ok       {mod} {getattr(m, '__version__', '')}")
    except ImportError:
        print(f"  MISSING  {mod}")
        missing.append(PIP_NAME.get(mod, mod))

try:
    import torch
    if torch.cuda.is_available():
        print(f"  GPU      {torch.cuda.get_device_name(0)}, bf16 {'yes' if torch.cuda.is_bf16_supported() else 'no'}")
    else:
        print("  GPU      torch sees no GPU")
except ImportError:
    pass
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())

print("\ninstall the missing ones with:  pip install " + " ".join(missing) if missing else "\nnothing missing")
