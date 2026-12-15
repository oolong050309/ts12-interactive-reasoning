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


def experiment_dir(root, action):
    experiment = {"critic": "critic-v2", "serve-critic": "critic-v2", "evaluate-critic": "critic-v2",
                  "audit": "audit-v2"}.get(action, "refiner")
    out = root / "repro" / experiment
    # Never switch a partial or failed local run to another pair of weights.
    if action == "serve-critic" and not out.exists():
        return root / "baseline" / "critic-v2"
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run", "check", "audit", "critic", "serve-critic", "evaluate-critic",
                                           "train", "evaluate", "serve", "chat"))
    action = parser.parse_args().action
    root = local(__file__).parent
    local(sys.executable)
    local(sys.base_prefix)
    local(root / "data")
    local(root / "baseline/critic-v2")
    stage = root.parent
    model = local(stage / "Qwen2.5-7B-Instruct")
    out = local(experiment_dir(root, action))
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
    env.update(PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               PYTHONIOENCODING="utf-8", PYTHONPATH="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
               OMP_NUM_THREADS="2")
    args = [sys.executable, "-B", "-X", "utf8", "-u", "-m"]
    if action == "chat":
        args += ["ts12.server", "--backend", "local"]
    elif action in ("serve", "serve-critic"):
        args += ["ts12.server", "--backend", "refiner", "--refiner-dir", str(out)]
        if action == "serve-critic":
            args += ["--port", "8766"]
    else:
        command = "evaluate" if action == "evaluate-critic" else action
        args += ["ts12.refiner_job", command, "--out", str(out)]
        if action in ("audit", "critic", "evaluate-critic"):
            args += ["--baseline", str(local(root / "baseline/critic-v2"))]
    if action != "audit":
        args += ["--model-dir", str(model)]
    print("TS12", action, "\nBase:", model, "\nOutput:", out, flush=True)
    return subprocess.call(args, cwd=root, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
