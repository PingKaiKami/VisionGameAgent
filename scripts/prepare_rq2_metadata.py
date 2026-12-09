"""Build ShowUI grounding metadata for the paper-config RQ2 run (web + mobile + desktop).

AMEX: follows third_party/ShowUI/prepare/hf_amex.py (same element filters), but writes one file in which each
screenshot carries both its element-name instructions ("ele") and its functionality instructions ("func").
That matches the paper's AMEX row in Tab. 6 (1.06M elements = 885K element names + 178K functionalities);
the official script writes them to separate files. Reads element_anno.zip directly.

ShowUI-web: the released metadata stores absolute paths from the authors' cluster
("/blob/.../GUI_Exp_Web//images/<site>/<n>/screenshot-k.png"); they are rewritten relative to images/.
The original file is kept as hf_train_orig.json.

    python scripts/prepare_rq2_metadata.py amex
    python scripts/prepare_rq2_metadata.py web
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def is_english_simple(text: str) -> bool:
    try:
        text.encode("utf-8").decode("ascii")
    except UnicodeDecodeError:
        return False
    return True


def bbox_2_point(bbox):
    return [round((bbox[0] + bbox[2]) / 2, 4), round((bbox[1] + bbox[3]) / 2, 4)]


def amex() -> None:
    img_dir = DATA / "AMEX" / "images"
    out = DATA / "AMEX" / "metadata" / "hf_train.json"
    z = zipfile.ZipFile(DATA / "AMEX-raw" / "element_anno.zip")
    names = [n for n in z.namelist() if n.endswith(".json")]
    screens, n_ele, n_func, missing, dup_q = [], 0, 0, 0, 0
    for i, name in enumerate(names):
        anno = json.loads(z.read(name))
        img = anno["image_path"]
        path = img_dir / img
        if not path.exists():
            missing += 1
            continue
        with Image.open(path) as im:
            w, h = im.size
        elements = []
        for ele in anno["clickable_elements"]:
            q = set(ele["xml_desc"])
            if len(q) != 1:  # exclude_duplicate_question
                dup_q += 1
                continue
            ele_name = q.pop()
            box = ele["bbox"]
            if any(c < 0 for c in box) or len(ele_name) > 60 or not ele_name.strip() \
                    or "{" in ele_name or "}" in ele_name or not is_english_simple(ele_name):
                continue
            bbox = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
            elements.append({"instruction": ele_name, "bbox": bbox, "point": bbox_2_point(bbox), "data_type": "ele"})
            n_ele += 1
            func = ele.get("functionality")
            if func:
                elements.append({"instruction": func, "bbox": bbox, "point": bbox_2_point(bbox), "data_type": "func"})
                n_func += 1
        if elements:
            screens.append({"img_url": img, "img_size": [w, h], "element": elements, "element_size": len(elements)})
        if (i + 1) % 10000 == 0:
            print(f"{i + 1}/{len(names)}", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(screens), "utf-8")
    print(f"AMEX: {len(screens)} screenshots, {n_ele} element-name + {n_func} functionality instructions "
          f"({n_ele + n_func} total); {missing} annotations without an image; {dup_q} ambiguous xml_desc skipped")


def web() -> None:
    meta = DATA / "ShowUI-web" / "metadata"
    orig = meta / "hf_train_orig.json"
    if not orig.exists():
        (meta / "hf_train.json").rename(orig)
    data = json.loads(orig.read_text("utf-8"))
    kept, missing = [], 0
    for item in data:
        rel = item["img_url"].split("/images/", 1)[1].lstrip("/")
        if not (DATA / "ShowUI-web" / "images" / rel).exists():
            missing += 1
            continue
        kept.append({**item, "img_url": rel})
    (meta / "hf_train.json").write_text(json.dumps(kept), "utf-8")
    n = sum(len(x["element"]) for x in kept)
    print(f"web: {len(kept)} screenshots, {n} elements; {missing} images missing")


if __name__ == "__main__":
    {"amex": amex, "web": web}[sys.argv[1]]()
