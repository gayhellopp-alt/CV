"""Dataset indexing and deterministic split utilities for NC4K and COD10K."""
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from PIL import Image


def find_nc4k_dirs(root: Path) -> Tuple[Path, Path, Optional[Path]]:
    """Locate Imgs, GT, and Instance folders under a given NC4K root directory."""
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir()]
    img_dir = gt_dir = inst_dir = None
    for d in candidates:
        name = d.name.lower()
        if name in ("imgs", "img", "image", "images") and img_dir is None:
            if any(d.glob("*.jpg")) or any(d.glob("*.png")):
                img_dir = d
        elif name in ("gt", "gts", "mask", "masks") and gt_dir is None:
            if any(d.glob("*.png")) or any(d.glob("*.jpg")):
                gt_dir = d
        elif name in ("instance", "instances", "inst") and inst_dir is None:
            if any(d.glob("*.png")) or any(d.glob("*.jpg")):
                inst_dir = d
    if img_dir is None or gt_dir is None:
        raise FileNotFoundError(f"Could not find Imgs/GT under {root}")
    return img_dir, gt_dir, inst_dir


def build_nc4k_index(root: Path) -> List[Dict[str, str]]:
    """Return sorted list of records {id, img, gt, inst} for NC4K."""
    img_dir, gt_dir, inst_dir = find_nc4k_dirs(root)
    imgs = sorted(
        [p for p in img_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    )
    gt_map = {p.stem: p for p in gt_dir.iterdir() if p.suffix.lower() in (".png", ".jpg")}
    inst_map = (
        {p.stem: p for p in inst_dir.iterdir() if p.suffix.lower() in (".png", ".jpg")}
        if inst_dir is not None
        else {}
    )

    records: List[Dict[str, str]] = []
    for p in imgs:
        stem = p.stem
        if stem not in gt_map:
            continue
        rec = {
            "id": stem,
            "img": str(p),
            "gt": str(gt_map[stem]),
            "inst": str(inst_map[stem]) if stem in inst_map else "",
        }
        records.append(rec)
    return records


def make_or_load_nc4k_splits(
    nc4k_root: Path,
    split_json_path: Path,
    n_dev: int = 600,
    n_test: int = 1021,
    seed: int = 20261203,
) -> Dict[str, List[Dict[str, str]]]:
    """Deterministically split NC4K (4,121 imgs) into meta_train / meta_dev / meta_test."""
    if split_json_path.exists():
        with open(split_json_path, "r", encoding="utf-8") as f:
            return json.load(f)

    records = build_nc4k_index(nc4k_root)
    rng = random.Random(seed)
    shuffled = list(records)
    rng.shuffle(shuffled)

    dev = sorted(shuffled[:n_dev], key=lambda r: r["id"])
    test = sorted(shuffled[n_dev : n_dev + n_test], key=lambda r: r["id"])
    train = sorted(shuffled[n_dev + n_test :], key=lambda r: r["id"])

    splits = {
        "meta_dev": dev,
        "meta_test": test,
        "meta_train": train,
    }
    split_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(split_json_path, "w", encoding="utf-8") as f:
        json.dump(splits, f, ensure_ascii=False, indent=2)
    return splits


def load_rgb_image(path: str) -> np.ndarray:
    """Load RGB uint8 image (H, W, 3) via PIL (avoids OpenCV libpng iCCP warnings)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def load_binary_gt(path: str) -> np.ndarray:
    """Load binary GT boolean array (H, W)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8) > 127


def load_instance_map(path: str) -> np.ndarray:
    """Load instance map as RGB uint8 (H, W, 3) preserving exact color IDs."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)
