"""Launch on C using the existing offline Python environment and local Qwen weights."""
import argparse
import os
from pathlib import Path
import subprocess
import sys


def local(path):
    path = Path(path).resolve()
    if path.drive.lower() != "c:":
        raise SystemExit("REFINER 的程序、依赖、缓存和数据必须位于 C 盘")
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "check", "train", "evaluate", "serve", "chat"))
    action = parser.parse_args().action
    root = local(__file__).parent
    local(sys.executable)
    local(sys.base_prefix)
    local(root / "delivery")
    stage = root.parent
    model = local(stage / "Qwen2.5-7B-Instruct")
    out = local(root / "repro/refiner")
    env = os.environ.copy()
    env["PATH"] = ";".join(p for p in env["PATH"].split(";")
                           if p.strip('"').lower().startswith("c:\\"))
    for name in ("PYTHONHOME", "PYTHONSTARTUP", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        env.pop(name, None)
    cache = local(root / "repro/cache")
    for key, sub in dict(HF_HOME="hf", TORCH_HOME="torch", TEMP="tmp", TMP="tmp",
                         CUDA_CACHE_PATH="cuda", TRITON_CACHE_DIR="triton",
                         TORCHINDUCTOR_CACHE_DIR="inductor", PIP_CACHE_DIR="pip",
                         HF_HUB_CACHE="hf/hub", XDG_CACHE_HOME="xdg").items():
        path = local(cache / sub)
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)
    packages = local(stage / "packages")
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONPATH=str(packages) if packages.is_dir() else "",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2")
    args = [sys.executable, "-B", "-X", "utf8", "-u", "-m"]
    if action == "chat":
        args += ["ts12.server", "--backend", "local", "--adapter", "round-2"]
    elif action == "serve":
        args += ["ts12.server", "--backend", "refiner", "--refiner-dir", str(out)]
    else:
        args += ["ts12.refiner_job", action, "--out", str(out)]
    args += ["--model-dir", str(model)]
    print("TS12", action, "\nBase:", model, "\nOutput:", out, flush=True)
    return subprocess.call(args, cwd=root, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
