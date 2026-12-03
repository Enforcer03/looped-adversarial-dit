"""MS-COCO val2017 image-caption pairs at 512x512 + cached FLAN-T5-Large embeddings.

    python prepare_data.py                 # -> data/coco200.pt (idempotent; downloads are cached)
    python prepare_data.py --n 200,2000    # -> data/coco200.pt + coco2000.pt (its first 200 = coco200)
    python prepare_data.py --limit 10      # -> data/coco10.pt  (same first 10 ids; for debugging)

Selection: the first 200 are random.Random(42).sample(sorted val2017 image ids, 200), exactly the exp1-4
set; ids beyond 200 are the remaining images shuffled with random.Random(43), appended in that order, so
every N-image set is a prefix of every larger one. caption = the image's caption with the lowest
annotation id; qual_ids = the first 20 selected ids. Images: short side -> 512 (bicubic),
center crop, stored uint8 (model range [-1,1] via common.to_model_range). Text: the Looped-DiT
TextEncoder settings (max_length 256, padded, fp32 encoder), stored bf16 with the attention mask.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import common

ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "http://images.cocodataset.org/val2017/{:012d}.jpg"
N_TOTAL, N_QUAL, SIZE, T5, PROMPT_LEN = 200, 20, 512, "google/flan-t5-large", 256


def select_pairs(captions: dict, n: int = N_TOTAL, seed: int = common.SEED) -> list[dict]:
    """captions: the parsed captions_val2017.json. Deterministic given the file and seed; prefix-stable in n."""
    first = {}
    for a in sorted(captions["annotations"], key=lambda a: a["id"]):
        first.setdefault(a["image_id"], a["caption"].strip())
    ids = sorted(i["id"] for i in captions["images"] if i["id"] in first)
    chosen = random.Random(seed).sample(ids, N_TOTAL)  # the legacy 200, unchanged
    if n > N_TOTAL:
        taken = set(chosen)
        rest = [i for i in ids if i not in taken]
        random.Random(seed + 1).shuffle(rest)
        if n > N_TOTAL + len(rest):
            raise ValueError(f"only {N_TOTAL + len(rest)} captioned images, asked for {n}")
        chosen += rest[: n - N_TOTAL]
    return [{"id": i, "caption": first[i]} for i in chosen[:n]]


def preprocess(img: Image.Image, size: int = SIZE) -> torch.Tensor:
    """RGB, short side -> size, center crop -> uint8 [3,size,size]."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / min(w, h)
    img = img.resize((max(size, round(w * s)), max(size, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - size) // 2, (h - size) // 2
    img = img.crop((l, t, l + size, t + size))
    return torch.from_numpy(np.asarray(img).copy()).permute(2, 0, 1).contiguous()


def fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def load_captions(raw: Path) -> dict:
    js = raw / "captions_val2017.json"
    if not js.exists():
        z = fetch(ANN_URL, raw / "annotations_trainval2017.zip")
        with zipfile.ZipFile(z) as zf:
            js.write_bytes(zf.read("annotations/captions_val2017.json"))
    return json.loads(js.read_text())


@torch.no_grad()
def encode(captions: list[str], device: torch.device, bs: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    from looped_dit.pipeline import TextEncoder

    enc = TextEncoder(T5, PROMPT_LEN, device)
    embs, masks = [], []
    for i in range(0, len(captions), bs):
        ids, m = enc.tokenize(captions[i : i + bs])
        embs.append(enc.encode(ids, m).to(torch.bfloat16).cpu())
        masks.append(m.cpu())
    return torch.cat(embs), torch.cat(masks)


def subset(d: dict, n: int) -> dict:
    """The first n pairs of a prepared set (every smaller set is a prefix of a larger one)."""
    keep = set(d["ids"][:n])
    return {**d, "ids": d["ids"][:n], "captions": d["captions"][:n], "images": d["images"][:n].clone(),
            "embeds": d["embeds"][:n].clone(), "masks": d["masks"][:n].clone(),
            "qual_ids": [i for i in d["qual_ids"] if i in keep]}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", default=None, help="pairs per output file, e.g. 200,2000 (default 200)")
    ap.add_argument("--limit", type=int, default=None, help="older spelling of --n N")
    ap.add_argument("--workers", type=int, default=16, help="parallel image downloads")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    sizes = sorted(common.parse_list(a.n, int)) if a.n else [a.limit or N_TOTAL]
    outs = {k: common.DATA_DIR / f"coco{k}.pt" for k in sizes}
    if all(p.exists() for p in outs.values()):
        print(f"{', '.join(map(str, outs.values()))} exist; nothing to do")
        return
    n = max(sizes)
    raw = common.DATA_DIR / "raw"
    pairs = select_pairs(load_captions(raw), n)
    from concurrent.futures import ThreadPoolExecutor

    def load(p):
        f = fetch(IMG_URL.format(p["id"]), raw / "val2017" / f"{p['id']:012d}.jpg")
        return preprocess(Image.open(io.BytesIO(f.read_bytes())))

    with ThreadPoolExecutor(a.workers) as ex:  # order-preserving
        images = list(ex.map(load, pairs))
    print(f"fetched {len(images)} images", flush=True)
    captions = [p["caption"] for p in pairs]
    embeds, masks = encode(captions, common.get_device(a.device))
    d = {"ids": [p["id"] for p in pairs], "captions": captions, "images": torch.stack(images),
         "embeds": embeds, "masks": masks, "qual_ids": [p["id"] for p in pairs[:N_QUAL]],
         "meta": {"seed": common.SEED, "size": SIZE, "text_encoder": T5, "prompt_length": PROMPT_LEN}}  # fmt: skip
    del images
    for k, out in outs.items():
        if out.exists():
            continue
        dk = d if k == n else subset(d, k)
        torch.save(dk, out)
        print(f"wrote {out}: images {tuple(dk['images'].shape)}, embeds {tuple(dk['embeds'].shape)} "
              f"{dk['embeds'].dtype}, mean prompt tokens {dk['masks'].sum(1).float().mean():.1f}, "
              f"ids {dk['ids'][:3]}..., qual_ids {dk['qual_ids'][:5]}...", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
