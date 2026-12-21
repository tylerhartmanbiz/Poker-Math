"""Thin Apple-Vision OCR wrapper. Returns pixel boxes with a top-left origin.

Pixels go to Vision directly (ocrmac encodes a PNG first); the results are bit-identical and it is faster.
"""
from __future__ import annotations
import numpy as np
from PIL import Image
import objc, Quartz, Vision

_RGB = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceSRGB)


def _recognize(im, level):
    w, h = im.size
    a = np.empty((h, w, 4), np.uint8)
    a[..., :3] = np.asarray(im)
    a[..., 3] = 255
    with objc.autorelease_pool():
        data = Quartz.CFDataCreate(None, a.tobytes(), a.nbytes)
        cg = Quartz.CGImageCreate(w, h, 8, 32, w * 4, _RGB, Quartz.kCGImageAlphaNoneSkipLast,
                                  Quartz.CGDataProviderCreateWithCFData(data), None, False, Quartz.kCGRenderingIntentDefault)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(1 if level == "fast" else 0)
        ok = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg, None).performRequests_error_([req], None)
        if not (ok[0] if isinstance(ok, tuple) else ok):
            raise RuntimeError(f"Vision OCR failed: {ok}")
        out = []
        for r in req.results():
            b = r.boundingBox()
            out.append((r.text(), r.confidence(), (b.origin.x, b.origin.y, b.size.width, b.size.height)))
        return out


def ocr(img_bgr: np.ndarray, scale: float = 1.0, level: str = "accurate", pad: int = 6):
    """OCR a BGR crop. -> list of (text, conf, (x, y, w, h)) in the crop's own pixel coords (top-left origin)."""
    h, w = img_bgr.shape[:2]
    rgb = img_bgr[:, :, ::-1]
    if pad:
        rgb = np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    im = Image.fromarray(np.ascontiguousarray(rgb))
    if scale != 1.0:
        im = im.resize((int(im.width * scale), int(im.height * scale)), Image.BICUBIC)
    res = _recognize(im, level)
    W, H = im.size
    out = []
    for text, conf, (x, y, bw, bh) in res:
        px, py = x * W / scale - pad, (1 - y - bh) * H / scale - pad
        out.append((text.strip(), float(conf), (px, py, bw * W / scale, bh * H / scale)))
    return out
