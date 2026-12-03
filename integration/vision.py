"""Score the 25 report-derived labels on one frontal chest X-ray."""

import hashlib
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F
from torchvision.models import resnet18


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs/integration/vision"
WEIGHTS = "resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
SIZE = 224
MEAN = torch.tensor([0.485, 0.456, 0.406]).reshape(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).reshape(3, 1, 1)
UNSUPPORTED_IMAGE = "تعذّر التحقق إن الصورة أشعة صدر أمامية. ارفع صورة الأشعة الأصلية بصيغة PNG أو JPEG."


class UnsupportedImageError(ValueError):
    """The input did not pass the frontal image screen."""


def load_encoder(directory):
    path = Path(directory) / WEIGHTS
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHTS_SHA256:
            raise ValueError(f"Unexpected SHA-256 for pretrained encoder: {path}")
    encoder = resnet18(weights=None)
    encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return encoder.eval().to(memory_format=torch.channels_last)


def image_tensor(source):
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    with Image.open(stream, formats=("PNG", "JPEG")) as opened:
        if opened.width * opened.height > 32_000_000:
            raise ValueError("Image exceeds 32 megapixels")
        image = ImageOps.exif_transpose(opened)
        if image.mode.startswith("I") or image.mode == "F":
            pixels = np.array(image, dtype=np.float32)
            low, high = np.percentile(pixels, (0.5, 99.5))
            if high <= low:
                low, high = pixels.min(), pixels.max()
            if high <= low:
                raise UnsupportedImageError(UNSUPPORTED_IMAGE)
            scaled = np.clip((pixels - low) * (255 / (high - low)), 0, 255)
            gray = Image.fromarray(scaled.astype(np.uint8))
        else:
            gray = image.convert("L")
        if gray.getextrema()[0] == gray.getextrema()[1]:
            raise UnsupportedImageError(UNSUPPORTED_IMAGE)
        square = ImageOps.pad(gray, (SIZE, SIZE), method=Image.Resampling.BILINEAR, color=0)
        pixels = torch.from_numpy(np.array(square, dtype=np.float32)).div_(255)
    return (pixels.unsqueeze(0) - MEAN) / STD


@torch.inference_mode()
def encode(encoder, images):
    x = images.contiguous(memory_format=torch.channels_last)
    x = encoder.maxpool(encoder.relu(encoder.bn1(encoder.conv1(x))))
    x = encoder.layer2(encoder.layer1(x))
    x = encoder.layer3(x)
    middle = F.adaptive_avg_pool2d(x, 1).flatten(1)
    final = F.adaptive_avg_pool2d(encoder.layer4(x), (2, 2)).flatten(1)
    return torch.cat((middle, final), dim=1)


def scores_from_features(features, state):
    normalized = (features - state["mean"]) / state["scale"]
    projected = (normalized @ state["basis"]) / state["pc_scale"]
    return torch.sigmoid(projected @ state["coefficients"] + state["intercepts"])


def load_model(directory=OUTPUT):
    directory = Path(directory)
    state = torch.load(directory / "head.pt", map_location="cpu", weights_only=True)
    if state["format_version"] != 1:
        raise ValueError("Incompatible vision checkpoint")
    gate = torch.load(directory / "input_gate.pt", map_location="cpu", weights_only=True)
    if gate["encoder_sha256"] != WEIGHTS_SHA256:
        raise RuntimeError("Image gate and encoder do not match")
    state["input_gate"] = gate
    return load_encoder(directory), state


def check_color(source):
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    with Image.open(stream, formats=("PNG", "JPEG")) as image:
        if image.mode not in {"1", "L", "LA", "I", "I;16", "I;16L", "I;16B", "F"}:
            rgb = np.asarray(image.convert("RGB").resize((224, 224)), dtype=np.int16)
            if np.mean(np.ptp(rgb, axis=2) > 16) > 0.015:
                raise UnsupportedImageError(UNSUPPORTED_IMAGE)


def reference_distance(features, references):
    similarities = F.normalize(features) @ references.T
    return 1 - similarities.topk(5, dim=1).values.mean(dim=1)


@torch.inference_mode()
def predict_image(source, model):
    """Return model scores and validation-qualified review flags, keyed by CSV label."""
    encoder, state = model
    check_color(source)
    features = encode(encoder, image_tensor(source).unsqueeze(0))
    gate = state["input_gate"]
    distance = reference_distance(features, gate["references"])
    if not torch.isfinite(distance).all() or distance.item() > gate["max_distance"]:
        raise UnsupportedImageError(UNSUPPORTED_IMAGE)
    scores = scores_from_features(features, state)[0].tolist()
    result = {}
    for label, score, threshold in zip(state["labels"], scores, state["thresholds"], strict=True):
        result[label] = {
            "score": score,
            "threshold": threshold,
            "flagged": threshold is not None and score >= threshold,
            "review_enabled": threshold is not None,
        }
    return result
