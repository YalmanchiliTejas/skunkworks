import json, os
from pathlib import Path
import numpy as np
import torch, trimesh
from PIL import Image, ImageOps, ImageDraw
from scipy.spatial.transform import Rotation
from vton3d.garment_diffusion.storage import root
from vton3d.garment_diffusion.sample import white_square
from vton3d.stage2_garment.extract_pattern import extract_foreground
from vton3d.garment_diffusion.preprocess import FrozenCLIP
from vton3d.garment_diffusion.diffusion import load_sampler, sample_patterns
from vton3d.garment_diffusion.stage2_adapter import build_placed_panels
from vton3d.garment_diffusion.tokenizer import sample_edge
out=Path(os.environ["GD_PHOTO_OUT"])
photos=Path(os.environ["SCRATCH"])/"tryon-inputs"
views=[]
for view in ("front","back"):
    with Image.open(photos/f"garment-{view}.jpg") as photo:
        rgba,_,_=extract_foreground(ImageOps.exif_transpose(photo),None,42)
    views.append(white_square(rgba))
encoder=FrozenCLIP("cuda")
features=encoder.encode(views)
del encoder
checkpoint=root()/"checkpoints/overfit-64/latest.pt"
model,stats=load_sampler(checkpoint,"cuda")
attempts=[]
for seed in (42,43,44):
    entry={"seed":seed}
    attempts.append(entry)
    try:
        spec,=sample_patterns(model,stats,features[:1],features[1:],steps=50,cfg_scale=2.,generator=torch.Generator(device="cuda").manual_seed(seed))
    except ValueError as e:
        entry["decode_error"]=str(e); continue
    panels=spec["pattern"]["panels"]; units=spec["properties"]["units_in_meter"]
    prefix=f"seed-{seed}"
    (out/f"{prefix}_specification.json").write_text(json.dumps(spec, indent=2))
    entry.update(panels=len(panels),stitches=len(spec["pattern"]["stitches"]))
    try:
        mesh,xyz=build_placed_panels(spec)
    except ValueError as e:
        entry["topology_error"]=str(e).splitlines()[:4]
    else:
        tm=trimesh.Trimesh(vertices=xyz,faces=mesh.faces,process=False)
        tm.export(out/f"{prefix}-placed-panels.glb")
        entry["faces"]=len(mesh.faces)
    curves=[]
    for name,p in panels.items():
        transform=Rotation.from_euler("XYZ",p["rotation"],degrees=True)
        for i in range(len(p["edges"])):
            xy=sample_edge(p,i,units,np.linspace(0,1,32))
            curves.append(transform.apply(np.c_[xy,np.zeros(len(xy))])+np.asarray(p["translation"])/units)
    # A line drawing preserves the prediction even when it fails sewing validation.
    path=trimesh.load_path(np.concatenate([np.stack([c[:-1],c[1:]],axis=1) for c in curves]))
    scene=trimesh.Scene(path)
    scene.export(out/f"{prefix}-outlines.glb")
    reopened=trimesh.load(out/f"{prefix}-outlines.glb")
    assert len(reopened.geometry)
    canvas=Image.new("RGB",(640,640),"white")
    draw=ImageDraw.Draw(canvas)
    axes=np.array([[.90,-.12],[0,-1],[-.43,-.25]])
    projected=[c@axes for c in curves]; points=np.concatenate(projected)
    scale=560/max(1e-9,np.ptp(points,axis=0).max()); center=(points.min(0)+points.max(0))/2
    for c in projected: draw.line(list(map(tuple,(c-center)*scale+320)),fill=(29,64,105),width=2)
    canvas.save(out/f"{prefix}-outlines.png")
    if "faces" in entry: break
(out/"photo-result.json").write_text(json.dumps({"checkpoint":str(checkpoint),"attempts":attempts},indent=2))
print(json.dumps(attempts),flush=True)
