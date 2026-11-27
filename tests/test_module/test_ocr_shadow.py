import json
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock

from PIL import Image

from module.ocr.ocr import OCR, OCR_MODE_ONNX_CPU
from module.ocr.shadow import OCRShadowComparator, compare_ocr_outputs


def test_compare_ocr_outputs_detects_diffs_merges_and_center_shift():
    primary = [
        {"box": [[10, 10], [50, 10], [50, 30], [10, 30]], "txt": "备战阶段", "score": 0.99},
        {"box": [[100, 10], [160, 10], [160, 30], [100, 30]], "txt": "那刻夏", "score": 0.98},
        {"box": [[200, 10], [260, 10], [260, 30], [200, 30]], "txt": "刻律德菈", "score": 0.97},
    ]
    shadow = [
        {"box": [[13, 14], [53, 14], [53, 34], [13, 34]], "txt": "备战阶段", "score": 1.0},
        {"box": [[100, 10], [260, 10], [260, 30], [100, 30]], "txt": "那刻夏 刻律德菈", "score": 0.825},
    ]
    diff = compare_ocr_outputs(primary, shadow)

    assert diff["exact_match"] is False
    assert diff["only_primary"] == ["刻律德菈", "那刻夏"]
    assert diff["only_shadow"] == ["那刻夏刻律德菈"]
    assert diff["merged_suspects"] == [{"shadow": "那刻夏刻律德菈", "primary_parts": ["刻律德菈", "那刻夏"]}]
    assert diff["max_center_diff_px"] == 5.0


def test_shadow_comparator_writes_jsonl_and_summary(tmp_path):
    fake_engine = MagicMock()
    fake_engine.infer.side_effect = [
        [{"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "备战阶段", "score": 1.0}],
        [{"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "刻律德拉", "score": 0.825}],
    ]

    def replace_fn(rows):
        for r in rows:
            r["txt"] = r["txt"].replace("刻律德拉", "刻律德菈")
        return rows

    comp = OCRShadowComparator(
        fake_engine,
        replace_fn=replace_fn,
        logger=MagicMock(),
        log_dir=str(tmp_path),
    )
    img = Image.new("RGB", (64, 32), "black")
    assert comp.submit(
        img,
        recognition_only=False,
        primary_rows=[{"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "备战阶段", "score": 0.99}],
        primary_elapsed_s=0.5,
        primary_mode=OCR_MODE_ONNX_CPU,
    ) is True
    assert comp.submit(
        img,
        recognition_only=True,
        primary_rows=[{"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "刻律德菈", "score": 0.98}],
        primary_elapsed_s=0.02,
        primary_mode=OCR_MODE_ONNX_CPU,
    ) is True
    comp.close(timeout=5.0)

    lines = Path(comp.jsonl_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert all(r["exact_match"] is True for r in records)
    assert records[1]["recognition_only"] is True
    summary_text = Path(comp.summary_path).read_text(encoding="utf-8")
    assert "对比总帧数: 2（完全一致: 2 / 100.0%" in summary_text


def test_shadow_comparator_drops_when_queue_full_and_never_raises(tmp_path):
    gate = threading.Event()

    class BlockingEngine:
        def infer(self, img, recognition_only=False):
            gate.wait(timeout=2.0)
            raise RuntimeError("boom")

    comp = OCRShadowComparator(
        BlockingEngine(),
        logger=MagicMock(),
        log_dir=str(tmp_path),
        max_queue_size=1,
    )
    img = Image.new("RGB", (32, 32), "white")
    results = [
        comp.submit(img, recognition_only=False, primary_rows=[], primary_elapsed_s=0.1, primary_mode="onnx_cpu")
        for _ in range(10)
    ]
    assert any(r is False for r in results)
    gate.set()
    comp.close(timeout=5.0)
    assert comp._stats["dropped"] > 0
    assert comp._stats["errors"] >= 1


def test_ocr_run_feeds_shadow_without_affecting_primary_result(tmp_path, monkeypatch):
    fake_primary = MagicMock()
    fake_primary.return_value.to_json.return_value = [
        {"box": [[0, 0], [50, 0], [50, 20], [0, 20]], "txt": "出战", "score": 0.99},
    ]
    fake_vision = MagicMock()
    fake_vision.infer.return_value = [
        {"box": [[0, 0], [50, 0], [50, 20], [0, 20]], "txt": "出战", "score": 1.0},
    ]

    ocr = OCR(logger=MagicMock(), replacements=None)
    ocr.ocr = fake_primary
    ocr._resolved_mode = OCR_MODE_ONNX_CPU
    ocr._use_dml = False
    ocr._periodic_gc_interval = 0
    ocr._shadow_comparator = OCRShadowComparator(fake_vision, logger=ocr.logger, log_dir=str(tmp_path))
    ocr._shadow_init_attempted = True

    img = Image.new("RGB", (64, 32), "white")
    primary_out = ocr.recognize_multi_lines(img)
    assert primary_out == [[[[0, 0], [50, 0], [50, 20], [0, 20]], ("出战", 0.99)]]

    comp = ocr._shadow_comparator
    ocr.exit_ocr()
    assert ocr._shadow_comparator is None
    lines = Path(comp.jsonl_path).read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["exact_match"] is True


def test_shadow_comparator_saves_unique_uuid_diff_images_and_respects_cap(tmp_path):
    fake_engine = MagicMock()
    fake_engine.infer.side_effect = [
        [{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "一致", "score": 1.0}],
        [{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "6", "score": 0.755}],
        [{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "L.4", "score": 0.755}],
        [{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "星神大阿哈", "score": 0.825}],
    ]
    logger = MagicMock()
    comp = OCRShadowComparator(
        fake_engine,
        logger=logger,
        log_dir=str(tmp_path),
        save_diff_images=True,
        max_saved_images=2,
    )
    img = Image.new("RGB", (48, 24), "black")
    comp.submit(img, recognition_only=False, primary_rows=[{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "一致", "score": 0.99}], primary_elapsed_s=0.1, primary_mode="onnx_cpu")
    comp.submit(img, recognition_only=True, primary_rows=[{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "9", "score": 0.99}], primary_elapsed_s=0.01, primary_mode="onnx_cpu")
    comp.submit(img, recognition_only=False, primary_rows=[{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "Lv.4", "score": 0.99}], primary_elapsed_s=0.1, primary_mode="onnx_cpu")
    comp.submit(img, recognition_only=False, primary_rows=[{"box": [[0, 0], [20, 0], [20, 10], [0, 10]], "txt": "星神★阿哈", "score": 0.99}], primary_elapsed_s=0.1, primary_mode="onnx_cpu")
    comp.close(timeout=5.0)

    records = [json.loads(line) for line in Path(comp.jsonl_path).read_text(encoding="utf-8").strip().splitlines()]
    assert len(records) == 4
    # 第 1 帧一致不留图；第 2、3 帧留图且 UUID 互不相同；第 4 帧触达上限 max_saved_images=2 不再留图
    assert "image_file" not in records[0]
    assert records[1]["image_file"].startswith("images/") and records[1]["image_file"].endswith(".png")
    assert records[2]["image_file"].startswith("images/") and records[2]["image_file"].endswith(".png")
    assert records[1]["image_file"] != records[2]["image_file"]
    assert "image_file" not in records[3]
    assert (tmp_path / records[1]["image_file"]).is_file()
    assert (tmp_path / records[2]["image_file"]).is_file()
    assert any("[OCR影子差异]" in str(call.args[0]) for call in logger.info.call_args_list)
    summary_text = Path(comp.summary_path).read_text(encoding="utf-8")
    assert "已留存差异截图: 2 张" in summary_text


def test_shadow_supports_onnx_cpu_engine_when_primary_is_mnn_cpu(tmp_path, monkeypatch):
    from module.ocr import shadow as shadow_mod
    from module.ocr.ocr import OCR_MODE_MNN_CPU

    monkeypatch.delenv("MARCH7TH_OCR_SHADOW_VISION", raising=False)
    monkeypatch.delenv("MARCH7TH_OCR_SHADOW_ENGINE", raising=False)

    fake_onnx_shadow = MagicMock()
    fake_onnx_shadow.infer.return_value = [
        {"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "备战阶段", "score": 0.99},
    ]
    monkeypatch.setattr(shadow_mod, "RapidOCROnnxShadowEngine", lambda: fake_onnx_shadow)
    monkeypatch.setattr(shadow_mod, "SHADOW_LOG_DIR", str(tmp_path))

    class _Cfg:
        def get_value(self, key, default=None):
            return {
                "ocr_shadow_vision_enable": True,
                "ocr_shadow_engine": "onnx_cpu",
                "ocr_shadow_vision_save_images": False,
            }.get(key, default)

    ocr = OCR(logger=MagicMock(), replacements=None)
    ocr._cfg = _Cfg()
    ocr._resolved_mode = OCR_MODE_MNN_CPU
    monkeypatch.setattr(ocr, "_disable_kleidiai_for_rapidocr", MagicMock())

    comp = ocr._ensure_shadow_comparator()
    assert comp is not None
    assert comp._shadow_label == "ONNX CPU"
    comp.submit(
        Image.new("RGB", (64, 32), "black"),
        recognition_only=False,
        primary_rows=[{"box": [[0, 0], [40, 0], [40, 20], [0, 20]], "txt": "备战阶段", "score": 0.99}],
        primary_elapsed_s=0.3,
        primary_mode=OCR_MODE_MNN_CPU,
    )
    comp.close(timeout=5.0)
    fake_onnx_shadow.close.assert_called_once()
    record = json.loads(Path(comp.jsonl_path).read_text(encoding="utf-8").strip().splitlines()[0])
    assert record["primary_mode"] == OCR_MODE_MNN_CPU
    assert record["shadow_mode"] == "ONNX CPU"
    assert record["exact_match"] is True
    assert "ONNX CPU=" in Path(comp.summary_path).read_text(encoding="utf-8")

