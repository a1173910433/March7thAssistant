import importlib.util
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from PIL import Image

from module.ocr.ocr import (
    OCR,
    OCR_MODE_CHOICES,
    OCR_MODE_MNN_CPU,
    OCR_MODE_MNN_METAL,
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


def _make_ocr(mode=OCR_MODE_MNN_METAL):
    instance = OCR(logger=MagicMock())
    instance._cfg = _FakeConfig(mode)
    return instance


def test_mnn_modes_are_registered_without_altering_existing_modes():
    assert OCR_MODE_MNN_CPU in OCR_MODE_CHOICES
    assert OCR_MODE_MNN_METAL in OCR_MODE_CHOICES
    assert {"auto", "gpu", "onnx_dml", "cpu", "openvino_cpu", "onnx_cpu", "macos_vision"} < OCR_MODE_CHOICES


def test_resolve_mnn_metal_on_darwin_and_fallback_off_darwin(monkeypatch):
    from rapidocr import EngineType

    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name, package=None):
        if name == "MNN":
            return object()
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    monkeypatch.setattr(sys, "platform", "darwin")

    ocr = _make_ocr(OCR_MODE_MNN_METAL)
    engine, use_dml, resolved = ocr._resolve_engine(OCR_MODE_MNN_METAL)
    assert engine == EngineType.MNN
    assert use_dml is False
    assert resolved == OCR_MODE_MNN_METAL

    monkeypatch.setattr(sys, "platform", "win32")
    engine_win, _, resolved_win = ocr._resolve_engine(OCR_MODE_MNN_METAL)
    assert engine_win == EngineType.MNN
    assert resolved_win == OCR_MODE_MNN_CPU


def test_resolve_mnn_falls_back_to_onnx_cpu_when_mnn_not_installed(monkeypatch):
    from rapidocr import EngineType

    orig_find_spec = importlib.util.find_spec

    def fake_find_spec(name, package=None):
        if name == "MNN":
            return None
        return orig_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    ocr = _make_ocr(OCR_MODE_MNN_CPU)
    engine, use_dml, resolved = ocr._resolve_engine(OCR_MODE_MNN_CPU)
    assert engine == EngineType.ONNXRUNTIME
    assert use_dml is False
    assert resolved == OCR_MODE_ONNX_CPU


def test_instance_ocr_activates_mnn_metal_and_configures_session(monkeypatch):
    import rapidocr
    from rapidocr import EngineType

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "MNN" else orig_find_spec(name, package),
    )
    monkeypatch.setattr(sys, "platform", "darwin")

    cfg_calls = []
    fake_rapid = MagicMock()
    rapid_factory = Mock(return_value=fake_rapid)
    monkeypatch.setattr(rapidocr, "RapidOCR", rapid_factory)

    ocr = _make_ocr(OCR_MODE_MNN_METAL)
    monkeypatch.setattr(
        ocr,
        "_configure_mnn_for_rapidocr",
        lambda *, use_metal=False, num_threads=4: cfg_calls.append((use_metal, num_threads)),
    )
    ocr.instance_ocr()

    assert ocr._using_mnn is True
    assert ocr._resolved_mode == OCR_MODE_MNN_METAL
    assert cfg_calls == [(True, 4)]
    passed_params = rapid_factory.call_args.kwargs["params"]
    assert passed_params["Det.engine_type"] == EngineType.MNN
    assert passed_params["Rec.engine_type"] == EngineType.MNN


def test_instance_ocr_mnn_metal_init_error_falls_back_to_mnn_cpu_then_onnx(monkeypatch):
    import rapidocr
    from rapidocr import EngineType

    orig_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, package=None: object() if name == "MNN" else orig_find_spec(name, package),
    )
    monkeypatch.setattr(sys, "platform", "darwin")

    cfg_calls = []
    fake_onnx_rapid = MagicMock()
    call_engines = []

    def fake_rapid_factory(*, params):
        call_engines.append(params["Det.engine_type"])
        if params["Det.engine_type"] == EngineType.MNN:
            raise RuntimeError("mnn init boom")
        return fake_onnx_rapid

    monkeypatch.setattr(rapidocr, "RapidOCR", fake_rapid_factory)

    ocr = _make_ocr(OCR_MODE_MNN_METAL)
    monkeypatch.setattr(
        ocr,
        "_configure_mnn_for_rapidocr",
        lambda *, use_metal=False, num_threads=4: cfg_calls.append(use_metal),
    )
    monkeypatch.setattr(ocr, "_disable_kleidiai_for_rapidocr", Mock())
    ocr.instance_ocr()

    assert cfg_calls == [True, False]
    assert call_engines == [EngineType.MNN, EngineType.MNN, EngineType.ONNXRUNTIME]
    assert ocr._using_mnn is False
    assert ocr._mnn_fallback is True
    assert ocr._resolved_mode == OCR_MODE_ONNX_CPU
    assert ocr.ocr is fake_onnx_rapid


def test_runtime_mnn_error_falls_back_to_onnx_cpu(monkeypatch):
    fake_mnn = MagicMock(side_effect=RuntimeError("metal runtime error"))
    fake_onnx_result = MagicMock()
    fake_onnx_result.to_json.return_value = [
        {"box": [[0, 0], [10, 0], [10, 10], [0, 10]], "txt": "备战阶段", "score": 0.99}
    ]
    fake_onnx = MagicMock(return_value=fake_onnx_result)

    ocr = _make_ocr(OCR_MODE_MNN_METAL)
    ocr.ocr = fake_mnn
    ocr._using_mnn = True
    ocr._resolved_mode = OCR_MODE_MNN_METAL

    def fake_instance_ocr(log_level="error", force_cpu=False, force_onnx=False, *, runtime_params=None):
        if force_onnx:
            ocr.ocr = fake_onnx
            ocr._using_mnn = False
            ocr._resolved_mode = OCR_MODE_ONNX_CPU

    monkeypatch.setattr(ocr, "instance_ocr", fake_instance_ocr)

    img = Image.new("RGB", (64, 32), "black")
    res = ocr.run(img)

    assert ocr._mnn_fallback is True
    assert ocr._resolved_mode == OCR_MODE_ONNX_CPU
    assert res == [{"box": [[0, 0], [10, 0], [10, 10], [0, 10]], "txt": "备战阶段", "score": 0.99}]


def test_macos_autorelease_pool_is_noop_off_darwin(monkeypatch):
    monkeypatch.setattr(sys, "platform", "win32")
    with OCR._macos_autorelease_pool():
        ran = True
    assert ran is True


def test_mnn_metal_det_uses_shape_pool_and_skips_redundant_resize(monkeypatch):
    import numpy as np
    from rapidocr.inference_engine.mnn import main as mnn_main

    created = []
    resized = []
    released = []

    class FakeTensor:
        def __init__(self, shape, *_args):
            self._shape = tuple(shape)
            self._data = np.zeros(self._shape, dtype=np.float32)

        def getShape(self):
            return self._shape

        def copyFromHostTensor(self, other):
            self._data = other._data

        def copyToHostTensor(self, other):
            other._data = self._data

        def getNumpyData(self):
            return self._data

    class FakeInterpreter:
        def __init__(self):
            self._counter = 0

        def createSession(self, cfg):
            self._counter += 1
            sid = f"s{self._counter}"
            created.append((sid, dict(cfg)))
            return sid

        def getSessionInput(self, sess):
            return FakeTensor((1, 3, 1088, 1920))

        def resizeTensor(self, inp, shape):
            inp._shape = tuple(shape)

        def resizeSession(self, sess):
            resized.append(sess)

        def runSession(self, sess):
            pass

        def getSessionOutput(self, sess):
            return FakeTensor((1, 1, 8, 8))

        def releaseSession(self, sess):
            released.append(sess)

    fake_mnn_mod = SimpleNamespace(
        Tensor=FakeTensor,
        Halide_Type_Float=0,
        Tensor_DimensionType_Caffe=0,
    )
    monkeypatch.setitem(sys.modules, "MNN", fake_mnn_mod)

    class DummyMNNInferSession:
        def __init__(self, cfg):
            self.interpreter = FakeInterpreter()
            self.session = "orig"
            self.input_tensor = FakeTensor((1, 3, 1088, 1920))

    monkeypatch.setattr(mnn_main, "MNNInferSession", DummyMNNInferSession)
    OCR._configure_mnn_for_rapidocr(use_metal=True)

    sess = DummyMNNInferSession({})
    assert released == ["orig"]
    # 第 1 种 DET 尺寸复用初始会话 s1，连续两次同尺寸只 resize 一次
    sess(np.zeros((1, 3, 1088, 1920), dtype=np.float32))
    sess(np.zeros((1, 3, 1088, 1920), dtype=np.float32))
    # 第 2 种 DET 尺寸新建独立会话 s2，不复用/不二次 resize s1
    sess(np.zeros((1, 3, 736, 1120), dtype=np.float32))
    # 切回第 1 种 DET 尺寸直接命中缓存池，零新增 resize
    sess(np.zeros((1, 3, 1088, 1920), dtype=np.float32))

    assert resized == ["s1", "s2"]
    assert set(sess._march7th_det_pool.keys()) == {(1, 3, 1088, 1920), (1, 3, 736, 1120)}


