import json

import pytest
from PIL import Image


@pytest.mark.parametrize(
    "name", ["t_shirt", "long_sleeve_shirt", "sleeveless_top", "a_line_dress"]
)
def test_offline_gate2(tmp_path, monkeypatch, name):
    from vton3d.stage2_garment.extract_pattern import extract
    from vton3d.stage2_garment.infer_material import infer
    from vton3d.stage2_garment.verify_gate2 import verify

    for key in ("OPENAI_API_KEY", "VLM_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    source = tmp_path / "input.png"
    image = Image.new("RGBA", (32, 48))
    image.paste((32, 45, 160, 255), (7, 6, 25, 42))
    image.save(source)
    extract(tmp_path, seed=42, garment=source, template=name)
    infer(tmp_path, seed=42, override_fabric="cotton_jersey")
    result = verify(tmp_path)
    assert result["panel_count"] == (
        6 if name in ("t_shirt", "long_sleeve_shirt") else 2
    )
    assert result["stitch_vertex_pairs"] > 0
    physics = json.loads((tmp_path / "stage2/fabric_physics.json").read_text())
    assert physics["density_kg_m2"] == pytest.approx(0.16)
    with Image.open(tmp_path / "stage2/garment_mask.png") as mask:
        assert mask.getextrema() == (0, 255)
