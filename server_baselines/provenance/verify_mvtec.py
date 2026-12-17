"""Read-only preflight for the MVTec AD classes in this course project."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path, PurePosixPath


CLASSES = ("screw", "bottle", "grid")


def fail(message):
    raise ValueError(message)


def relative(root, value):
    if not isinstance(value, str) or not value or "\\" in value:
        fail(f"Invalid relative path: {value!r}")
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts:
        fail(f"Invalid relative path: {value!r}")
    actual = (root / p.as_posix()).resolve(strict=True)
    if not actual.is_relative_to(root) or not actual.is_file():
        fail(f"Path is not a file inside the dataset: {value}")
    return p, actual


def collect_images(root, subdir):
    path = root / subdir
    if not path.is_dir():
        fail(f"Missing MVTec directory: {subdir}")
    return {p.relative_to(root).as_posix() for p in path.glob("*/*.png")
            if p.is_file()}


def verify_meta(root, categories, check_images):
    from PIL import Image

    raw = (root / "meta.json").read_bytes()
    meta = json.loads(raw)
    summary = {}
    for cls in categories:
        results = {}
        masks = set()
        for split in ("train", "test"):
            rows = meta[split][cls]
            if not isinstance(rows, list) or not rows:
                fail(f"No samples for {cls}/{split}")
            seen = set()
            counts = Counter()
            species = Counter()
            for row in rows:
                name, image = relative(root, row["img_path"])
                if len(name.parts) != 4 or name.parts[:2] != (cls, split) or name.suffix != ".png":
                    fail(f"Image is in the wrong split or not a PNG: {name}")
                if str(name) in seen:
                    fail(f"Duplicate image path: {name}")
                seen.add(str(name))
                kind = name.parts[2]
                anomaly = int(kind != "good")
                if (row["cls_name"] != cls or row["specie_name"] != kind
                        or row["anomaly"] != anomaly or (split == "train" and anomaly)):
                    fail(f"Path and metadata label disagree: {name}")
                counts["anomalous" if anomaly else "normal"] += 1
                species[kind] += 1
                if anomaly:
                    m, mask = relative(root, row["mask_path"])
                    expected = PurePosixPath(cls, "ground_truth", kind, name.stem + "_mask.png")
                    if m != expected or str(m) in masks:
                        fail(f"Bad or duplicate image/mask pairing: {name} -> {m}; expected {expected}")
                    masks.add(str(m))
                    if check_images:
                        with Image.open(image) as pic, Image.open(mask) as msk:
                            if (pic.size != msk.size or msk.convert("L").getbbox() is None):
                                fail(f"Mask is empty or has the wrong native size: {m}")
                            pic.verify()
                else:
                    if row["mask_path"]:
                        fail(f"Normal image has a mask path in metadata: {name}")
                    if check_images:
                        with Image.open(image) as pic:
                            pic.verify()
            actual = collect_images(root, f"{cls}/{split}")
            if actual != seen:
                fail(f"Image paths differ for {cls}/{split}; on disk only: "
                     f"{sorted(actual-seen)[:5]}; metadata only: {sorted(seen-actual)[:5]}")
            results[split] = {"total": len(rows), "normal": counts["normal"],
                              "anomalous": counts["anomalous"],
                              "defect_type_counts": dict(sorted(species.items()))}
        actual_masks = collect_images(root, f"{cls}/ground_truth")
        if actual_masks != masks:
            fail(f"Masks differ for {cls}; on disk only: {sorted(actual_masks-masks)[:5]}")
        summary[cls] = results
    if "screw" in summary:
        s = summary["screw"]["test"]
        if (s["total"], s["normal"], s["anomalous"]) != (160, 41, 119):
            fail(f"Screw test split differs from acceptance reference: {s}")
    return {"meta_sha256": hashlib.sha256(raw).hexdigest(), "root": str(root),
            "image_contents_checked": check_images, "classes": summary}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--categories", nargs="+", choices=CLASSES, default=CLASSES)
    p.add_argument("--report", type=Path)
    p.add_argument("--check-images", action="store_true")
    a = p.parse_args()
    result = verify_meta(a.data.resolve(strict=True), a.categories, a.check_images)
    out = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if a.report:
        with a.report.open("x", encoding="utf-8") as f:
            f.write(out)
    print(out, end="")


if __name__ == "__main__":
    main()
