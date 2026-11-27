import importlib.util
import os
import sys
from typing import Any

import numpy as np
from PIL import Image


# Apple Vision（VNRequestTextRecognitionLevelAccurate）的置信度是离散三档
# {0.3, 0.5, 1.0}；而业务层按 RapidOCR 连续分数设置了 0.52（全图）/ 0.72（局部单行）
# 的过滤阈值。这里将其线性映射到 [0.65, 1.0]：0.3 -> 0.755, 0.5 -> 0.825, 1.0 -> 1.0，
# 既保留相对高低排序，又避免大量正确的 0.3/0.5 识别结果被业务阈值误过滤。
VISION_CONFIDENCE_FLOOR = 0.65
VISION_TINY_CROP_THRESHOLD = 80
VISION_TINY_CROP_PADDING = 16


def is_macos_vision_available() -> bool:
    """检查当前环境是否支持 macOS Apple Vision OCR。"""
    if sys.platform != "darwin":
        return False
    required = ("objc", "Foundation", "Quartz", "Vision")
    return all(importlib.util.find_spec(name) is not None for name in required)


def calibrate_vision_confidence(raw_score: float) -> float:
    """将 Apple Vision 离散置信度映射到与 RapidOCR 业务阈值兼容的区间。"""
    clamped = max(0.0, min(1.0, float(raw_score)))
    return min(1.0, VISION_CONFIDENCE_FLOOR + (1.0 - VISION_CONFIDENCE_FLOOR) * clamped)


def vision_bbox_to_pixels(
    x: float,
    y: float,
    width: float,
    height: float,
    work_width: int,
    work_height: int,
    *,
    pad: int = 0,
    orig_width: int | None = None,
    orig_height: int | None = None,
) -> list[list[float]]:
    """将 Vision 左下角归一化边界框转换为左上角像素四点框。"""
    bound_w = float(orig_width if orig_width is not None else work_width)
    bound_h = float(orig_height if orig_height is not None else work_height)
    x1 = max(0.0, min(bound_w, x * work_width - pad))
    x2 = max(0.0, min(bound_w, (x + width) * work_width - pad))
    y2 = max(0.0, min(bound_h, (1.0 - y) * work_height - pad))
    y1 = max(0.0, min(bound_h, (1.0 - (y + height)) * work_height - pad))
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def _to_pil_image(img: Any) -> Image.Image:
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, str):
        return Image.open(os.path.abspath(img))
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)
    raise TypeError(f"不支持的图像输入类型: {type(img).__name__}")


def _pad_edge_rgb(pil_img: Image.Image, pad: int) -> Image.Image:
    rgb = pil_img if pil_img.mode == "RGB" else pil_img.convert("RGB")
    arr = np.asarray(rgb)
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    return Image.fromarray(padded)


class MacOSVisionEngine:
    """基于 macOS 原生 Vision Framework 的 OCR 后端（按需加载，不干扰其他平台）。"""

    def __init__(
        self,
        *,
        languages: tuple[str, ...] = ("zh-Hans", "en-US"),
        language_correction: bool = False,
        minimum_text_height: float = 0.0,
    ):
        if sys.platform != "darwin":
            raise RuntimeError("Apple Vision OCR 仅支持 macOS")
        import objc
        import Quartz
        import Vision
        from Foundation import NSData

        self._objc = objc
        self._quartz = Quartz
        self._vision = Vision
        self._nsdata = NSData
        self.languages = list(languages)
        self.language_correction = bool(language_correction)
        self.minimum_text_height = float(minimum_text_height)

    def _pil_to_cgimage(self, img: Image.Image):
        rgba = img if img.mode == "RGBA" else img.convert("RGBA")
        width, height = rgba.size
        raw = rgba.tobytes("raw", "RGBA")
        data = self._nsdata.dataWithBytes_length_(raw, len(raw))
        provider = self._quartz.CGDataProviderCreateWithCFData(data)
        color_space = self._quartz.CGColorSpaceCreateDeviceRGB()
        bitmap_info = self._quartz.kCGBitmapByteOrderDefault | self._quartz.kCGImageAlphaLast
        cg_image = self._quartz.CGImageCreate(
            width,
            height,
            8,
            32,
            width * 4,
            color_space,
            bitmap_info,
            provider,
            None,
            False,
            self._quartz.kCGRenderingIntentDefault,
        )
        return cg_image, width, height

    def infer(self, img: Any, recognition_only: bool = False) -> list[dict[str, Any]]:
        """执行 OCR 推理，返回与 RapidOCR to_json() 一致的结果列表。"""
        pil_img = _to_pil_image(img)
        orig_w, orig_h = pil_img.size
        if orig_w <= 0 or orig_h <= 0:
            return []

        pad = VISION_TINY_CROP_PADDING if (recognition_only or min(orig_w, orig_h) < VISION_TINY_CROP_THRESHOLD) else 0
        work_img = _pad_edge_rgb(pil_img, pad) if pad > 0 else pil_img

        rows: list[dict[str, Any]] = []
        with self._objc.autorelease_pool():
            cg_image, work_w, work_h = self._pil_to_cgimage(work_img)
            request = self._vision.VNRecognizeTextRequest.alloc().init()
            request.setRecognitionLevel_(self._vision.VNRequestTextRecognitionLevelAccurate)
            request.setRecognitionLanguages_(self.languages)
            request.setUsesLanguageCorrection_(self.language_correction)
            request.setMinimumTextHeight_(self.minimum_text_height)

            handler = self._vision.VNImageRequestHandler.alloc().initWithCGImage_options_(cg_image, None)
            ok, error = handler.performRequests_error_([request], None)
            if not ok:
                raise RuntimeError(f"Apple Vision OCR 推理失败: {error}")

            for obs in request.results() or ():
                candidates = obs.topCandidates_(1)
                if not candidates:
                    continue
                candidate = candidates[0]
                text = str(candidate.string()).strip()
                if not text:
                    continue
                score = calibrate_vision_confidence(float(candidate.confidence()))
                bbox = obs.boundingBox()
                box = vision_bbox_to_pixels(
                    float(bbox.origin.x),
                    float(bbox.origin.y),
                    float(bbox.size.width),
                    float(bbox.size.height),
                    work_w,
                    work_h,
                    pad=pad,
                    orig_width=orig_w,
                    orig_height=orig_h,
                )
                rows.append({"box": box, "txt": text, "score": score})

        if not rows:
            return []

        if recognition_only:
            # 与 RapidOCR recognize_txt([pixels]) 契约保持一致：单行局部裁剪合并为一条结果。
            rows.sort(key=lambda item: (item["box"][0][1], item["box"][0][0]))
            merged_text = " ".join(item["txt"] for item in rows).strip()
            min_score = min(item["score"] for item in rows)
            full_box = [[0, 0], [orig_w, 0], [orig_w, orig_h], [0, orig_h]]
            return [{"box": full_box, "txt": merged_text, "score": min_score}] if merged_text else []

        return rows
