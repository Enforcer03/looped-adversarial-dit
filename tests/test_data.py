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


def test_larger_sets_keep_the_legacy_200_as_a_prefix():
    a = prepare_data.select_pairs(_captions(), 200)
    big = prepare_data.select_pairs(_captions(), 450)
    assert big[:200] == a and len({p["id"] for p in big}) == 450
    assert prepare_data.select_pairs(_captions(), 300) == big[:300]  # prefix-stable at every size
    assert prepare_data.select_pairs(_captions(), 50) == a[:50]


def test_load_dataset_ids_slices_and_records_path(tmp_path):
    import common

    d = common.fake_dataset(8, n_qual=6)
    torch.save(d, tmp_path / "d.pt")
    s = common.load_dataset(tmp_path / "d.pt", ids="2:5")
    assert s["ids"] == d["ids"][2:5] and torch.equal(s["images"], d["images"][2:5])
    assert s["qual_ids"] == d["ids"][2:5] and s["path"] == str(tmp_path / "d.pt")
    assert common.load_dataset(tmp_path / "d.pt", limit=3, ids="5:")["ids"] == d["ids"][5:]  # ids wins
    info = common.data_info(s)
    assert info["n_samples"] == 3 and len(info["dataset_sha256"]) == 64
    assert common.dataset_path("coco2000.pt") == common.DATA_DIR / "coco2000.pt"


def test_delta_store_round_trip(tmp_path):
    import common

    tag = common.delta_tag("b16", 4, 0.5, 4, "apgd100", step=100)
    assert tag == "b16_L4_t0.5_eps4_xt_vel_apgd100_s100"
    common.save_delta(tmp_path / "exp" / "run1", tag, 7, torch.full((3, 2, 2), 0.25))
    got = common.find_delta("exp", tag, 7, root=tmp_path)
    assert got.dtype == torch.float32 and torch.allclose(got, torch.full((3, 2, 2), 0.25))
    assert common.find_delta("exp", tag, 8, root=tmp_path) is None
