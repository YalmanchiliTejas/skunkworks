"""Shared image-to-contract request to an OpenAI-compatible chat endpoint."""

import base64
import io
import json
import os

from PIL import Image


def offline_enabled():
    return os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in {
        "1",
        "true",
        "on",
        "yes",
    }


def image_contract(image, prompt, contract, seed):
    if offline_enabled():
        raise ValueError("Cannot request a live VLM while HF_HUB_OFFLINE is enabled.")
    from openai import OpenAI

    key = os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise ValueError(
            "Set VLM_API_KEY or OPENAI_API_KEY, or use --template and --override-fabric offline"
        )
    model = os.environ.get("VLM_MODEL", "gpt-4o-mini")
    client = OpenAI(
        api_key=key,
        base_url=os.environ.get("VLM_BASE_URL") or os.environ.get("OPENAI_BASE_URL"),
    )
    preview = image.convert("RGBA")
    matte = Image.new("RGB", preview.size, "white")
    matte.paste(preview, mask=preview.getchannel("A"))
    matte.thumbnail((1536, 1536), Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    matte.save(buffer, format="JPEG", quality=90)
    uri = "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode(
        "ascii"
    )
    schema = contract.model_json_schema()
    response = client.chat.completions.create(
        model=model,
        temperature=0,
        seed=seed,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                        + "\nReturn only JSON matching "
                        + json.dumps(schema),
                    },
                    {"type": "image_url", "image_url": {"url": uri}},
                ],
            }
        ],
        response_format={"type": "json_object"},
    )
    result = response.choices[0].message.content
    if not result:
        raise ValueError(f"{model} returned no JSON for {contract.__name__}")
    return contract.model_validate_json(result, strict=True), model
