"""Check the texture and provenance of the exported diffusion try-on."""

import hashlib
import json
import os
import struct
import sys
from io import BytesIO
from pathlib import Path

from PIL import Image

from vton3d.stage3_drape.metrics import fingerprint_inputs

r = Path(sys.argv[1])
photo_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(os.environ["SCRATCH"]) / "tryon-inputs"
a = r / "stage4/tryon_scene.glb"


def sha(p):
    return hashlib.file_digest(p.open("rb"), "sha256").hexdigest()


data = a.read_bytes()
n = struct.unpack_from("<I", data, 12)[0]
g = json.loads(data[20 : 20 + n])
garment = next(m for m in g["meshes"] if m["name"] == "garment")
pr = garment["primitives"][0]
assert "TEXCOORD_0" in pr["attributes"]
mat = g["materials"][pr["material"]]
tex = g["textures"][mat["pbrMetallicRoughness"]["baseColorTexture"]["index"]]
view = g["bufferViews"][g["images"][tex["source"]]["bufferView"]]
off = 28 + n + view.get("byteOffset", 0)
im = Image.open(BytesIO(data[off : off + view["byteLength"]])).convert("RGB")
assert (
    im.tobytes()
    == Image.open(r / "stage4/garment_texture.png").convert("RGB").tobytes()
)
ex = json.loads((r / "stage2/extraction.json").read_text())
m = json.loads((r / "stage3/metrics.json").read_text())
assert fingerprint_inputs(r) == m["input_sha256"]
assert g["accessors"][pr["indices"]]["count"] == 3 * m["triangles"]
ck = Path(ex["diffusion_checkpoint"])
report = dict(
    checkpoint=str(ck),
    checkpoint_sha256=sha(ck),
    seed=ex["seed"],
    fabric="cotton_jersey",
    run=r.name,
    photos={
        name: sha(photo_dir / name)
        for name in ("front.jpg", "profile.jpg", "garment-front.jpg", "garment-back.jpg")
    },
    specification_sha256=sha(r / "stage2/garment_specification.json"),
    scene_sha256=sha(a),
    mesh_names=[x["name"] for x in g["meshes"]],
    texture_size=list(im.size),
    panels=m["learned_panels"],
    seams=m["seams"],
    triangles=m["triangles"],
    stages=[
        "stage1 SAM-3D and profile/depth refinement",
        "stage2 trained diffusion",
        "stage3 Warp XPBD",
        "stage4 GLB export",
    ],
)
(r / "provenance.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
