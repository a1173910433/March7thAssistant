from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image

from module.ocr import macos_vision
from module.ocr.macos_vision import (
    calibrate_vision_confidence,
    is_macos_vision_available,
    vision_bbox_to_pixels,
)
from module.ocr.ocr import (
    OCR,
    OCR_MODE_CHOICES,
    OCR_MODE_CPU,
    OCR_MODE_MACOS_VISION,
    OCR_MODE_ONNX_CPU,
)


class _FakeConfig:
    def __init__(self, mode):
        self.ocr_gpu_acceleration = mode
        self._values = {"ocr_gpu_acceleration": mode}

    def get_value(self, key, default=None):
        return self._values.get(key, default)

    def set_value(self, key, value):
        self._values[key] = value
        if key == "ocr_gpu_acceleration":
            self.ocr_gpu_acceleration = value


def _make_ocr(mode=OCR_MODE_MACOS_VISION, replacements=None):
    instance = OCR(logger=MagicMock(), replacements=replacements)
    instance._cfg = _FakeConfig(mode)
    return instance


def test_macos_vision_mode_is_registered_without_altering_existing_modes():
    assert OCR_MODE_MACOS_VISION in OCR_MODE_CHOICES
    assert {"auto", "gpu", "onnx_dml", "cpu", "openvino_cpu", "onnx_cpu"} < OCR_MODE_CHOICES


def test_calibrate_vision_confidence_maps_discrete_tiers_above_business_thresholds():
    # Apple Vision Accurate 离散三档 {0.3, 0.5, 1.0} 需同时通过全图(0.52)与局部单行(0.72)阈值
    low = calibrate_vision_confidence(0.3)
    mid = calibrate_vision_confidence(0.5)
    high = calibrate_vision_confidence(1.0)
    assert 0.72 < low < mid < high == 1.0
    assert calibrate_vision_confidence(-0.5) >= 0.65
    assert calibrate_vision_confidence(1.5) == 1.0


def test_vision_bbox_to_pixels_flips_y_and_removes_padding():
    # Vision 坐标系原点在左下角；(x=0.25, y=0.25, w=0.5, h=0.25) 在 200x100 图中应对应 y=[50, 75]
    box = vision_bbox_to_pixels(0.25, 0.25, 0.5, 0.25, 200, 100)
    assert box == [[50.0, 50.0], [150.0, 50.0], [150.0, 75.0], [50.0, 75.0]]

    # 带 16px padding 的 100x40 原图（工作尺寸 132x72）应正确还原并裁回原图范围
    padded_box = vision_bbox_to_pixels(
        16 / 132, 16 / 72, 100 / 132, 40 / 72, 132, 72,
        pad=16, orig_width=100, orig_height=40,
    )
    assert padded_box[0] == pytest.approx([0.0, 0.0])
    assert padded_box[2] == pytest.approx([100.0, 40.0])


def test_is_macos_vision_available_false_off_darwin(monkeypatch):
    monkeypatch.setattr(macos_vision.sys, "platform", "win32")
    assert is_macos_vision_available() is False


def test_instance_ocr_activates_macos_vision_when_selected_and_available(monkeypatch):
    fake_engine = MagicMock()
    fake_engine.infer.return_value = [
        {"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "刻律德拉", "score": 0.9},
    ]
    monkeypatch.setattr(macos_vision, "is_macos_vision_available", lambda: True)
    monkeypatch.setattr(macos_vision, "MacOSVisionEngine", Mock(return_value=fake_engine))

    ocr = _make_ocr(
        OCR_MODE_MACOS_VISION,
        replacements={"direct": {"刻律德拉": "刻律德菈"}, "conditional": {}},
    )
    img = Image.new("RGB", (64, 32), "black")
    result = ocr.recognize_multi_lines(img)

    assert ocr._using_macos_vision is True
    assert ocr._resolved_mode == OCR_MODE_MACOS_VISION
    assert ocr._use_dml is False
    assert result == [[[[0, 0], [40, 0], [40, 20], [0, 20]], ("刻律德菈", 0.9)]]
    fake_engine.infer.assert_called_once_with(img, recognition_only=False)

    ocr.recognize_multi_lines(img, recognition_only=True)
    assert fake_engine.infer.call_args.kwargs == {"recognition_only": True}


def test_instance_ocr_falls_back_to_cpu_when_vision_unavailable(monkeypatch):
    import rapidocr

    fake_rapid = MagicMock()
    rapid_factory = Mock(return_value=fake_rapid)
    monkeypatch.setattr(macos_vision, "is_macos_vision_available", lambda: False)
    monkeypatch.setattr(rapidocr, "RapidOCR", rapid_factory)

    ocr = _make_ocr(OCR_MODE_MACOS_VISION)
    monkeypatch.setattr(ocr, "_can_use_openvino_fallback", Mock(return_value=(False, "disabled")))
    ocr.instance_ocr()

    assert ocr._using_macos_vision is False
    assert ocr.ocr is fake_rapid
    assert ocr._resolved_mode == OCR_MODE_ONNX_CPU
    rapid_factory.assert_called_once()


def test_runtime_vision_error_falls_back_to_rapidocr_cpu(monkeypatch):
    fake_vision = MagicMock()
    fake_vision.infer.side_effect = RuntimeError("vision crashed")
    fake_rapid = MagicMock()
    fake_rapid.return_value.to_json.return_value = [
        {"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "备战阶段", "score": 0.99},
    ]

    ocr = _make_ocr(OCR_MODE_MACOS_VISION)
    ocr.ocr = fake_vision
    ocr._using_macos_vision = True
    ocr._resolved_mode = OCR_MODE_MACOS_VISION
    ocr._use_dml = False
    ocr._periodic_gc_interval = 0

    def fake_instance_ocr(force_cpu=False, force_onnx=False, **kwargs):
        if force_cpu:
            ocr.ocr = fake_rapid
            ocr._using_macos_vision = False
            ocr._resolved_mode = OCR_MODE_CPU

    monkeypatch.setattr(ocr, "instance_ocr", MagicMock(side_effect=fake_instance_ocr))

    img = Image.new("RGB", (64, 32), "white")
    rows = ocr.run(img)

    assert ocr._macos_vision_fallback is True
    assert ocr._using_macos_vision is False
    assert rows == [{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "备战阶段", "score": 0.99}]
    # 不覆盖用户持久化配置，仅本次运行降级
    assert ocr._cfg.get_value("ocr_gpu_acceleration") == OCR_MODE_MACOS_VISION
