import torch
from PIL import Image

import prepare_data


def _captions():
    imgs = [{"id": i} for i in range(1, 501)]
    anns = [{"id": 10 * i + k, "image_id": i, "caption": f"cap {i} {k} "} for i in range(1, 501) for k in (2, 1, 3)]
    return {"images": imgs, "annotations": anns}


def test_selection_is_deterministic_and_uses_first_caption():
    a = prepare_data.select_pairs(_captions(), 200)
    b = prepare_data.select_pairs(_captions(), 200)
    assert a == b and len({p["id"] for p in a}) == 200
    assert all(p["caption"] == f"cap {p['id']} 1" for p in a)  # lowest annotation id, stripped
    assert prepare_data.select_pairs(_captions(), 200)[:10] == a[:10]


def test_preprocess_center_crops_to_512():
    img = Image.new("RGB", (640, 427), (255, 0, 0))
    x = prepare_data.preprocess(img)
    assert x.shape == (3, 512, 512) and x.dtype == torch.uint8 and x[0].float().mean() > 250


def test_load_dataset_limit_trims_qual_ids(tmp_path):
    import common

    d = common.fake_dataset(8, n_qual=6)
    torch.save(d, tmp_path / "d.pt")
    lim = common.load_dataset(tmp_path / "d.pt", limit=3)
    assert len(lim["ids"]) == 3 and lim["qual_ids"] == d["ids"][:3]
    assert common.load_dataset(tmp_path / "d.pt")["qual_ids"] == d["qual_ids"]
