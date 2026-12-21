"""
EKG-GDS-2026: Precision conversion for deployment (fp32 -> fp16).

Repository layout for models/:
  ekg_multiscale_se_bigru_v2_fp32.onnx  master weights (Git LFS)
  ekg_multiscale_se_bigru_v2_fp16.onnx  inference copy, half the size (Git LFS)
  *.json                  sidecar metadata (plain git)

fp16 graphs keep fp32 inputs and outputs (keep_io_types=True), so the classifier
code is the same for both precisions.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


def to_fp16(src_onnx: PathLike, dst_onnx: PathLike) -> Path:
    """Convert an fp32 ONNX model to fp16 weights and write its sidecar with precision='fp16'."""
    import onnx
    from onnxconverter_common import float16

    src_onnx, dst_onnx = Path(src_onnx), Path(dst_onnx)
    src_meta_path = src_onnx.with_suffix(".json")
    if not src_meta_path.exists():
        raise FileNotFoundError(f"Sidecar metadata not found: {src_meta_path}")

    model = onnx.load(str(src_onnx))
    with warnings.catch_warnings():
        # Tiny weights are flushed to fp16's smallest normal value; this is expected.
        warnings.filterwarnings("ignore", message=".*will be truncated.*")
        model16 = float16.convert_float_to_float16(model, keep_io_types=True)

    dst_onnx.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model16, str(dst_onnx))

    meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
    meta["precision"] = "fp16"
    meta["source_model"] = src_onnx.name
    dst_onnx.with_suffix(".json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return dst_onnx
