import json

import numpy as np
import pytest
from PIL import Image

from vton3d.schemas import CompositeArtifact, CompositeMetrics
from vton3d.stage4_composite.diffuse_refine import geometry_masks
from vton3d.stage4_composite.verify_gate4 import verify


def test_arm_and_background_preserved_even_after_dilation_and_feather(tmp_path):
    stage = tmp_path / "stage4"
    stage.mkdir()
    (tmp_path / "stage1").mkdir()
    body = np.full((64, 72), np.inf, dtype=np.float32)
    garment = body.copy()
    garment[20:45, 20:50] = 1.8
    body[32:36, 16:58] = 1.2
    raw = np.isfinite(garment)
    visible = raw & (garment < body + 0.008)
    for name, values in [("vis_mask", visible), ("mask_garment_raw", raw)]:
        Image.fromarray(values.astype(np.uint8) * 255).save(stage / (name + ".png"))
    np.save(stage / "depth_body.npy", body)
    np.save(stage / "depth_garment.npy", garment)
    (stage / "raster_metrics.json").write_text(
        json.dumps({"eps": 0.008, "latency_sec": 0.1})
    )
    _, allowed, alpha = geometry_masks(stage)
    assert allowed[18, 30] and 0 < alpha[18, 30] < 1
    assert not allowed[32:36, 16:58].any()
    assert not alpha[32:36, 16:58].any()
    assert not allowed[0, 0]
    person = Image.new("RGB", (72, 64), (180, 120, 70))
    person.save(tmp_path / "stage1/person.png")
    composite = Image.composite(
        Image.new("RGB", person.size, "blue"),
        person,
        Image.fromarray(np.rint(255 * alpha).astype(np.uint8)),
    )
    composite.save(stage / "final_composite.png")
    Image.fromarray(allowed.astype(np.uint8) * 255).save(stage / "mask_inpaint.png")
    (stage / "composite.json").write_text(
        CompositeArtifact(prompt="a cotton shirt").model_dump_json()
    )
    (stage / "metrics.json").write_text(
        CompositeMetrics(
            latency_sec=1,
            seed=42,
            denoise_strength=0.35,
            unmasked_max_abs_diff=0,
            visible_garment_px_ratio=visible.mean(),
            offload="sequential_cpu",
        ).model_dump_json()
    )
    assert verify(tmp_path).unmasked_max_abs_diff == 0
    composite.putpixel((25, 33), (179, 120, 70))
    composite.save(stage / "final_composite.png")
    with pytest.raises(ValueError, match="Unmasked pixel difference 1"):
        verify(tmp_path)
