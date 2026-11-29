"""Small shared helpers: paths, seeding, device/dtype, autocast, git provenance, dataset I/O."""

from __future__ import annotations

import contextlib
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "third_party" / "Looped-DiT"))  # `import looped_dit`

SEED = 42
NOISE_SCALE = 2.0  # both models: x_t = t*x1 + (1-t)*2*n
# On Modal everything persistent lives on the volume; locally under the repo.
DATA_DIR = Path(os.environ.get("LADV_DATA", ROOT / "data"))
RESULTS_DIR = Path(os.environ.get("LADV_RESULTS", ROOT / "results"))


def seed_all(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fixed_noise(sample_ids, shape, seed: int = SEED) -> torch.Tensor:
    """Per-sample Gaussian noise that depends only on (seed, sample_id), never on batching or run order."""
    out = []
    for sid in sample_ids:
        g = torch.Generator().manual_seed(seed * 1_000_003 + int(sid))
        out.append(torch.randn(shape, generator=g))
    return torch.stack(out)


def fixed_uniform(sample_ids, shape, salt: int = 0, seed: int = SEED) -> torch.Tensor:
    """Per-sample U[-1,1] (PGD random starts), keyed on (seed, salt, sample_id) only."""
    out = []
    for sid in sample_ids:
        g = torch.Generator().manual_seed(seed * 1_000_003 + int(sid) + 7_919 * (salt + 1))
        out.append(torch.rand(shape, generator=g) * 2 - 1)
    return torch.stack(out)


def config_salt(*parts) -> int:
    """Stable small int from config values (Python's hash() is salted per process)."""
    import zlib

    return zlib.crc32(repr(parts).encode()) % 100_000


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast(device: torch.device, enabled: bool = True):
    """bf16 autocast on CUDA (fp32 master weights); a no-op elsewhere so CPU tests run in exact fp32."""
    if enabled and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def peak_vram_gb(device: torch.device) -> float:
    return torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0


def gpu_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else device.type


def git_info() -> dict:
    """SHA/branch from env (Modal uploads have no .git), else from git."""
    if os.environ.get("LADV_GIT_SHA"):
        return {"git_sha": os.environ["LADV_GIT_SHA"], "git_branch": os.environ.get("LADV_GIT_BRANCH", "unknown"),
                "git_dirty": os.environ.get("LADV_GIT_DIRTY", "?")}  # fmt: skip

    def git(*a):
        r = subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)
        return r.stdout.strip() if r.returncode == 0 else ""

    return {"git_sha": git("rev-parse", "HEAD") or "unknown",
            "git_branch": git("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
            "git_dirty": str(bool(git("status", "--porcelain", "--untracked-files=no")))}  # fmt: skip


# ---------------------------------------------------------------------------
# Dataset (written by prepare_data.py)
# ---------------------------------------------------------------------------


def load_dataset(path: Path | str | None = None, limit: int | None = None) -> dict:
    """{ids [N], captions, images uint8 [N,3,H,W], embeds [N,256,1024], masks [N,256], qual_ids}."""
    d = torch.load(path or DATA_DIR / "coco200.pt", map_location="cpu", weights_only=False)
    if limit:
        d = {**d, "ids": d["ids"][:limit], "captions": d["captions"][:limit], "images": d["images"][:limit],
             "embeds": d["embeds"][:limit], "masks": d["masks"][:limit]}  # fmt: skip
        keep = set(d["ids"])
        d["qual_ids"] = [i for i in d["qual_ids"] if i in keep]  # else --limit 10 keeps 20 qual ids
    return d


def to_model_range(images_u8: torch.Tensor) -> torch.Tensor:
    """uint8 [0,255] -> float [-1,1]."""
    return images_u8.float() / 127.5 - 1.0


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """[-1,1] -> uint8, same rounding as the Looped-DiT/MiniT2I samplers."""
    return (x.float().clamp(-1, 1) * 127.5 + 128.0).clamp(0, 255).to(torch.uint8)


def fake_dataset(n: int = 4, image_size: int = 32, text_len: int = 8, text_dim: int = 16, n_qual: int = 2) -> dict:
    """Synthetic stand-in for coco200.pt, used by tests and `--tiny` smoke runs."""
    g = torch.Generator().manual_seed(SEED)
    masks = torch.zeros(n, text_len, dtype=torch.long)
    for i in range(n):
        masks[i, : 2 + i % (text_len - 2)] = 1
    ids = [1000 + 7 * i for i in range(n)]
    return {"ids": ids, "captions": [f"caption {i}" for i in ids],
            "images": torch.randint(0, 256, (n, 3, image_size, image_size), generator=g, dtype=torch.uint8),
            "embeds": torch.randn(n, text_len, text_dim, generator=g), "masks": masks, "qual_ids": ids[:n_qual]}  # fmt: skip


def batches(n: int, bs: int):
    for i in range(0, n, bs):
        yield list(range(i, min(i + bs, n)))


# ---------------------------------------------------------------------------
# Experiment-script plumbing shared by every branch
# ---------------------------------------------------------------------------

TINY_MODEL = {"b16": "tiny", "b32": "tiny", "minit2i-b16": "tiny-stacked", "tiny": "tiny", "tiny-stacked": "tiny-stacked"}


def add_common_args(ap) -> None:
    ap.add_argument("--limit", type=int, default=None, help="first N samples (smoke: 10)")
    ap.add_argument("--bs", type=int, default=4, help="images per batch")
    ap.add_argument("--data", default=None, help="dataset .pt (default: $LADV_DATA/coco200.pt)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tiny", action="store_true", help="random tiny models + synthetic data on CPU (tests)")
    ap.add_argument("--out", default=None, help="results root (default: $LADV_RESULTS)")


def get_data(args) -> dict:
    if args.tiny:
        return fake_dataset(args.limit or 4, image_size=32, text_len=8, text_dim=16, n_qual=2)
    return load_dataset(args.data, args.limit)


def model_name(name: str, tiny: bool) -> str:
    return TINY_MODEL[name] if tiny else name


def parse_list(s: str, typ=float) -> list:
    return [typ(v) for v in str(s).split(",") if v != ""]
