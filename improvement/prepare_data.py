"""Extract only auxiliary categories from the frozen official MVTec archive."""
import argparse
import importlib.util
from pathlib import Path, PurePosixPath
import shutil
import tarfile

from PIL import Image

from export_inputs import read, receipt, require, sha, write_json

CATEGORIES = ("carpet", "capsule")
HELDOUT = ("leather", "metal_nut", "transistor")
ARCHIVE_SHA = "cf4313b13603bec67abb49ca959488f7eedce2a9f7795ec54446c649ac98cd3d"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("archive", "out", "project"):
        p.add_argument("--"+k, type=Path, required=True)
    p.add_argument("--scope", choices=("validation","heldout"), default="validation")
    p.add_argument("--frozen-config", type=Path)
    a = p.parse_args()
    root = a.out.resolve()
    require(root.is_relative_to(a.project.resolve().parent/"improvement-stage"), "Use new improvement-stage")
    require(not root.exists(), "Data output already exists")
    categories = HELDOUT if a.scope=="heldout" else CATEGORIES
    if a.scope=="heldout":
        require(a.frozen_config is not None,"Independent evaluation requires freeze record")
        lock=read(a.frozen_config)
        require(lock["status"]=="frozen" and tuple(lock["heldout_categories"])==categories,
                "Invalid heldout freeze record")
    require(sha(a.archive)==ARCHIVE_SHA, "Unexpected MVTec archive checksum")
    root.mkdir(parents=True,mode=0o700)
    with tarfile.open(a.archive,"r|xz") as t:
        for member in t:
            q=PurePosixPath(member.name)
            require(not q.is_absolute() and ".." not in q.parts,"Unsafe input archive path")
            for i,c in enumerate(q.parts):
                if c not in categories:
                    continue
                bits=q.parts[i:]
                if len(bits)==4 and bits[1] in ("train","test","ground_truth") and bits[-1].endswith(".png"):
                    require(member.isfile(),"Expected regular image files")
                    target=root.joinpath(*bits)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    with t.extractfile(member) as src,target.open("xb") as dst:
                        shutil.copyfileobj(src,dst)
                break
    solver_path=a.project/"dataset/mvtec.py"
    spec=importlib.util.spec_from_file_location("frozen_mvtec_solver",solver_path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    solver=module.MVTecSolver(root=str(root))
    solver.CLSNAMES=categories
    solver.run()
    meta=read(root/"meta.json")
    counts={}
    for c in categories:
        cl=meta["test"][c]; train=meta["train"][c]
        require(len({r["img_path"] for r in cl})==len(cl),"Duplicate test images")
        require({r["anomaly"] for r in cl}=={0,1} and all(not r["anomaly"] for r in train),"Wrong splits")
        require(bool(train) and len({r["img_path"] for r in cl+train})==len(cl)+len(train),
                "Duplicate images or missing reference gallery")
        expected={r["img_path"] for r in cl+train}
        actual={x.relative_to(root).as_posix() for split in ("train","test")
                for x in (root/c/split).rglob("*.png")}
        masks={x.relative_to(root).as_posix() for x in (root/c/"ground_truth").rglob("*.png")}
        require(expected==actual and masks=={r["mask_path"] for r in cl if r["anomaly"]},
                "Missing metadata entry")
        for row in train+cl:
            source=root/row["img_path"]
            with Image.open(source) as im:
                wh=im.size
                im.verify()
            if row["anomaly"]:
                mask=PurePosixPath(row["mask_path"])
                require(mask.stem==source.stem+"_mask","Dataset/mask order mismatch")
                with Image.open(root/mask) as im:
                    require(im.size==wh and im.convert("L").getbbox() is not None,"Invalid native mask")
        counts[c]={"train_normal":len(train),"test":len(cl),
                   "normal":sum(not r["anomaly"] for r in cl),"anomalous":sum(r["anomaly"] for r in cl)}
    write_json(root/"data_receipt.json",{"classes":counts,"archive":{"path":str(a.archive),"sha256":ARCHIVE_SHA},
        "meta":receipt(root/"meta.json"),"generator":receipt(solver_path),
        "scope":a.scope,"heldout_extracted_or_scored":a.scope=="heldout",
        "frozen_config":receipt(a.frozen_config) if a.frozen_config else None,"passed":True})
    print(counts,flush=True)


if __name__=="__main__":
    main()
