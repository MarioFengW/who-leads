"""Make the light, drawing-only TidyBot model used by demo app v2 from MuJoCo Menagerie.

Keeps only the visual meshes, joints and the pinch site, and thins the meshes by vertex clustering
(the full model has 133k triangles per robot, too slow to draw without a GPU). Run once; the result
is in src/who_leads/rolecarry/assets/tidybot.

  git clone --depth 1 https://github.com/google-deepmind/mujoco_menagerie.git
  .venv/bin/python scripts/rolecarry/make_tidybot_assets.py mujoco_menagerie
"""

from __future__ import annotations

import argparse
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "src/who_leads/rolecarry/assets/tidybot"
STL = np.dtype([("normal", "<3f4"), ("v", "<9f4"), ("attr", "<u2")])
CELL = {"base": 0.008, "gen3": 0.008, "2f85": 0.003}  # cluster size (m) per mesh folder
UNIT = {"2f85": 0.001}  # the gripper's files are in millimetres
DROP_CLASSES = ("collision", "pad_box1", "pad_box2")
DROP_TAGS = ("option", "contact", "tendon", "equality", "actuator", "keyframe")


def thin(src: Path, dst: Path, cell: float) -> tuple[int, int]:
    """Merge all vertices of a grid cell into their mean and drop the triangles that collapse."""
    tri = np.fromfile(src, dtype=STL, offset=84)
    v = tri["v"].reshape(-1, 3).astype(float)
    _, idx = np.unique(np.round(v / cell).astype(int), axis=0, return_inverse=True)
    idx = idx.ravel()
    n = np.bincount(idx)
    mean = np.stack([np.bincount(idx, v[:, k]) / n for k in range(3)], axis=1)
    f = idx.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    f = np.unique(f, axis=0)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if len(f) < 12:  # too small to thin
        shutil.copyfile(src, dst)
        return len(tri), len(tri)
    out = np.zeros(len(f), dtype=STL)
    p = mean[f]
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    out["normal"] = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    out["v"] = p.reshape(-1, 9)
    with dst.open("wb") as fh:
        fh.write(b"thinned from mujoco_menagerie/stanford_tidybot".ljust(80, b"\0"))
        fh.write(np.uint32(len(out)).tobytes())
        fh.write(out.tobytes())
    return len(tri), len(f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("menagerie", type=Path)
    src = ap.parse_args().menagerie
    bot = src / "stanford_tidybot"
    OUT.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(bot / "tidybot.xml")
    root = tree.getroot()
    for tag in DROP_TAGS:
        for el in root.findall(tag):
            root.remove(el)
    for parent in list(root.find("worldbody").iter()):
        for el in list(parent):
            cls = el.get("class", "").split("/")[-1]
            if el.tag == "camera" or (el.tag == "geom" and cls in DROP_CLASSES):
                parent.remove(el)
    before = after = 0
    for mesh in root.find("asset").findall("mesh"):
        folder = mesh.get("file").split("/")[0]
        a, b = thin(
            bot / "assets" / mesh.get("file"),
            OUT / "assets" / mesh.get("file"),
            CELL[folder] / UNIT.get(folder, 1.0),
        )
        before, after = before + a, after + b
    ET.indent(tree)
    tree.write(OUT / "tidybot.xml")
    for name in ("stanford_tidybot", "kinova_gen3", "robotiq_2f85"):
        shutil.copyfile(src / name / "LICENSE", OUT / f"LICENSE.{name}")
    print(f"triangles in the mesh files: {before} -> {after}")


if __name__ == "__main__":
    main()
