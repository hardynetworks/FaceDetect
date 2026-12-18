"""Shared helpers for the duplicate-finder tests: a photo folder with derived
variants made by Pillow, and a tiny ONNX stand-in for the DINOv2 image model."""
from __future__ import annotations

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance

TESTPHOTOS = Path(os.environ.get("FACESORT_TESTPHOTOS", "/home/user/testphotos"))
ORIGINAL = TESTPHOTOS / "a" / "two_people.jpg"
UNRELATED = ["a/biden.jpg", "a/obama.jpg", "a/alex-lacamoire.png", "a/lin-manuel-miranda.png",
             "b/t1.jpg", "a/obama2.jpg"]


def have_photos() -> bool:
    return ORIGINAL.is_file() and all((TESTPHOTOS / u).is_file() for u in UNRELATED)


def make_variants(d: Path) -> dict[str, Path]:
    """Folder with an original, derived copies and unrelated photos. Returns name -> path."""
    d.mkdir(parents=True, exist_ok=True)
    (d / "sub").mkdir(exist_ok=True)
    out = {}
    out["orig"] = d / "orig.jpg"
    shutil.copyfile(ORIGINAL, out["orig"])
    out["bytecopy"] = d / "sub" / "orig - Copy.jpg"
    shutil.copyfile(ORIGINAL, out["bytecopy"])
    im = Image.open(ORIGINAL)
    im.load()
    w, h = im.size
    out["half"] = d / "half.jpg"
    im.resize((w // 2, h // 2), Image.Resampling.LANCZOS).save(out["half"], quality=90)
    out["q60"] = d / "q60.jpg"
    im.save(out["q60"], quality=60)
    out["rot90"] = d / "rot90.jpg"                      # pixels rotated, no EXIF
    im.transpose(Image.Transpose.ROTATE_90).save(out["rot90"], quality=92)
    out["rot_exif"] = d / "rot_exif.jpg"                # pixels rotated, EXIF says rotate back
    ex = Image.Exif()
    ex[0x0112] = 6
    im.transpose(Image.Transpose.ROTATE_90).save(out["rot_exif"], quality=92, exif=ex)
    out["mirror"] = d / "mirror.jpg"
    im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(out["mirror"], quality=92)
    out["cropbright"] = d / "cropbright.jpg"            # slight crop + brighter
    crop = im.crop((int(w * .03), int(h * .03), int(w * .97), int(h * .97)))
    ImageEnhance.Brightness(crop).enhance(1.12).save(out["cropbright"], quality=90)
    for u in UNRELATED:
        p = d / Path(u).name
        shutil.copyfile(TESTPHOTOS / u, p)
        out[Path(u).stem] = p
    # tiny file: ignored by min_file_bytes
    Image.new("RGB", (16, 16), (200, 10, 10)).save(d / "icon.png")
    return out


def build_tiny_dinov2(path: Path, seed: int = 0) -> Path:
    """ONNX model with the DINOv2 interface: pixel_values [N,3,224,224] ->
    last_hidden_state [N,257,384] (CLS = token 0) and pooler_output [N,384].
    Features: 8x8 average colour layout, mean-removed, random projection."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(192, 384)).astype(np.float32)
    nodes = [
        helper.make_node("AveragePool", ["pixel_values"], ["pooled"], kernel_shape=[28, 28], strides=[28, 28]),
        helper.make_node("Flatten", ["pooled"], ["flat"], axis=1),
        helper.make_node("ReduceMean", ["flat", "axes1"], ["mu"], keepdims=1),
        helper.make_node("Sub", ["flat", "mu"], ["centred"]),
        helper.make_node("MatMul", ["centred", "W"], ["pooler_output"]),
        helper.make_node("Unsqueeze", ["pooler_output", "axes1"], ["tok"]),
        helper.make_node("Expand", ["tok", "shape"], ["last_hidden_state"]),
    ]
    inits = [numpy_helper.from_array(W, "W"),
             numpy_helper.from_array(np.array([1], np.int64), "axes1"),
             numpy_helper.from_array(np.array([1, 257, 1], np.int64), "shape")]
    g = helper.make_graph(
        nodes, "tiny_dinov2",
        [helper.make_tensor_value_info("pixel_values", TensorProto.FLOAT, ["batch_size", 3, 224, 224])],
        [helper.make_tensor_value_info("last_hidden_state", TensorProto.FLOAT, ["batch_size", 257, 384]),
         helper.make_tensor_value_info("pooler_output", TensorProto.FLOAT, ["batch_size", 384])],
        inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 18)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(path))
    return path
