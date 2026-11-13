"""Server: print what the GPU stack looks like from inside the venv."""

import importlib.metadata as md

for pkg in ("torch", "transformers", "vllm", "duckdb"):
    try:
        print(f"{pkg}: {md.version(pkg)}")
    except md.PackageNotFoundError:
        print(f"{pkg}: not installed")
try:
    import torch
except ImportError:
    raise SystemExit("torch not importable")
print("torch.version.cuda:", torch.version.cuda, "| cuda available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("arch list:", torch.cuda.get_arch_list())
    for i in range(torch.cuda.device_count()):
        print(f"device {i}: {torch.cuda.get_device_name(i)} capability {torch.cuda.get_device_capability(i)}")
    x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
    print("fp16 matmul ok:", bool(torch.isfinite(x @ x).all()))
