"""Stage-1 data exchange and geometry checks shared by export, refinement and Gate 1."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from vton3d.schemas import BodyArtifact, BodyInput, RigState

from .rasterize import overlay, silhouette


def parser(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    return cli


def write_contract(path, model):
    path.write_text(model.model_dump_json(indent=2) + "\n")


def read_contract(path, model):
    return model.model_validate_json(path.read_text())


def read_image(path, mode=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Cannot decode {path}")
    return image


def write_png(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def validate_mask(array, image):
    if array.shape == (*image.shape[:2], 1):
        array = array[:, :, 0]
    if array.shape != image.shape[:2]:
        raise ValueError("Person mask must match the original image dimensions")
    if not np.isin(array, (0, 1, 255)).all():
        raise ValueError("Use a binary person mask with values 0/1 or 0/255")
    mask = (array != 0).astype(np.uint8) * 255
    if mask.min() == mask.max():
        raise ValueError("Person mask must contain both foreground and background")
    return mask


def check_mesh(vertices, faces):
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Mesh needs finite XYZ vertices")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not faces.size
        or not np.issubdtype(faces.dtype, np.integer)
        or faces.min() < 0
        or faces.max() >= len(vertices)
    ):
        raise ValueError("Mesh needs valid indexed triangles")


def write_obj(path, vertices, faces):
    check_mesh(vertices, faces)
    with path.open("w") as stream:
        np.savetxt(stream, vertices, fmt="v %.10g %.10g %.10g")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")


def read_obj(path):
    vertices, faces = [], []
    with path.open() as stream:
        for line in stream:
            values = line.split()
            if values and values[0] == "v":
                vertices.append([float(x) for x in values[1:]])
            elif values and values[0] == "f":
                faces.append([int(x) - 1 for x in values[1:]])
    vertices, faces = np.asarray(vertices, np.float32), np.asarray(faces)
    check_mesh(vertices, faces)
    return vertices, faces


def person_image(stage):
    inputs = read_contract(stage / "input.json", BodyInput)
    return read_image(stage / inputs.image)


def rig_mesh(rig, state: RigState, device, apose=False):
    import torch

    with torch.no_grad():
        identity, pose, expr = (
            torch.tensor([v], dtype=torch.float32, device=device)
            for v in (
                state.identity_coeffs,
                state.model_parameters,
                state.face_expr_coeffs,
            )
        )
        if apose:
            # MHRHead.mhr_forward packs 136 rigid/articulation parameters then 68 scales.
            pose[:, :136] = 0
        vertices_cm, _ = rig(identity, pose, expr)
        return vertices_cm[0].detach().cpu().numpy() / 100


def export_body(dest, posed, apose, faces, camera, image, mask, state):
    artifact = BodyArtifact()
    if posed.shape != apose.shape:
        raise ValueError("MHR posed and A-pose vertex counts differ")
    write_obj(dest / artifact.body_posed, posed, faces)
    write_obj(dest / artifact.body_apose, apose, faces)
    rendered = silhouette(posed, faces, camera)
    write_png(dest / artifact.debug_overlay, overlay(image, rendered, mask))
    write_png(dest / artifact.person_mask, mask)
    write_contract(dest / artifact.camera, camera)
    write_contract(dest / "mhr.json", state)
    write_contract(dest / "body.json", artifact)
    return rendered
