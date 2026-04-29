"""The second model: Florence-2 fine-tuned in the vlm-defect-inspection project. It writes its
findings as text, has no score, and is about fifteen times slower than the detector, so it is
only asked about findings the detector is unsure of."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import NAMES, SIZE
from .detector import iou

BASE_ID = "florence-community/Florence-2-base-ft"


class SecondModel:
    def __init__(self, weights: Path, device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration
        self.torch = torch
        try:                                        # the processor is kept next to the weights after the first use
            self.processor = AutoProcessor.from_pretrained(str(weights))
        except Exception:
            self.processor = AutoProcessor.from_pretrained(BASE_ID)
            self.processor.save_pretrained(str(weights))
        self.model = Florence2ForConditionalGeneration.from_pretrained(str(weights), dtype=torch.float32).to(device).eval()

    def __call__(self, image_path: Path) -> list[dict]:
        """Findings of one board: type and box in pixels."""
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        inputs = self.processor(text=["<OD>"], images=[image], return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            ids = self.model.generate(**inputs, max_new_tokens=400, num_beams=3, do_sample=False)
        raw = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        out = self.processor.post_process_generation(raw, task="<OD>", image_size=(SIZE, SIZE))["<OD>"]
        return [{"type": label.strip().lower(), "box": [int(round(v)) for v in box]}
                for box, label in zip(out.get("bboxes", []), out.get("labels", [])) if label.strip().lower() in NAMES]


def confirms(finding: dict, second: list[dict], min_iou: float = 0.3) -> bool:
    """True if the second model reports a defect of the same type at the same place."""
    same = [s["box"] for s in second if s["type"] == finding["type"]]
    if not same:
        return False
    return bool(iou(np.array(finding["box"], np.float32), np.array(same, np.float32)).max() >= min_iou)
