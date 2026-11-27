"""OCR 影子比对（Shadow Testing）：主流程继续使用原 OCR，异步将同帧图像送入 Apple Vision 自动比对并留档。"""

from collections import Counter
from datetime import datetime
import json
import os
import queue
import threading
import time
from typing import Any, Callable
import uuid

import numpy as np
from PIL import Image


SHADOW_LOG_DIR = os.path.join("logs", "ocr_shadow")
SHADOW_QUEUE_MAXSIZE = 8
SHADOW_DEFAULT_MAX_IMAGES = 500


def _norm_text(text: str) -> str:
    return "".join(str(text).split())


def _box_center(box) -> tuple[float, float] | None:
    if not box:
        return None
    try:
        xs = [float(p[0]) for p in box]
        ys = [float(p[1]) for p in box]
        return sum(xs) / len(xs), sum(ys) / len(ys)
    except Exception:
        return None


def _snapshot_image(img: Any):
    """安全拷贝图像供后台线程使用，避免主线程后续复用或释放产生竞态。"""
    if isinstance(img, Image.Image):
        return img.copy(), list(img.size)
    if isinstance(img, np.ndarray):
        arr = img.copy()
        h, w = arr.shape[:2]
        return arr, [int(w), int(h)]
    if isinstance(img, str):
        with Image.open(os.path.abspath(img)) as opened:
            copied = opened.copy()
        return copied, list(copied.size)
    return img, None


def _extract_items(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    items = []
    for row in rows or ():
        if not isinstance(row, dict) or "txt" not in row:
            continue
        items.append({
            "txt": str(row.get("txt", "")),
            "score": round(float(row.get("score", 0.0)), 4),
            "box": row.get("box"),
        })
    return items


def compare_ocr_outputs(
    primary_rows: list[dict[str, Any]] | None,
    shadow_rows: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """比较主引擎与影子引擎的 OCR 输出，提取差异、疑似合并行与中心点偏差。"""
    primary_items = _extract_items(primary_rows)
    shadow_items = _extract_items(shadow_rows)

    p_texts = [_norm_text(i["txt"]) for i in primary_items if _norm_text(i["txt"])]
    s_texts = [_norm_text(i["txt"]) for i in shadow_items if _norm_text(i["txt"])]
    p_set = set(p_texts)
    s_set = set(s_texts)

    only_primary = sorted(p_set - s_set)
    only_shadow = sorted(s_set - p_set)

    # 检测疑似“多条主结果被 Vision 合并为一条”的情况
    merged_suspects = []
    if len(only_primary) >= 2 and only_shadow:
        for s_txt in only_shadow:
            contained = [p_txt for p_txt in only_primary if len(p_txt) >= 2 and p_txt in s_txt]
            if len(contained) >= 2:
                merged_suspects.append({"shadow": s_txt, "primary_parts": contained})

    # 计算同名唯一文本的中心点最大偏差（像素）
    p_centers: dict[str, list[tuple[float, float]]] = {}
    for item in primary_items:
        nt = _norm_text(item["txt"])
        center = _box_center(item["box"])
        if nt and center is not None:
            p_centers.setdefault(nt, []).append(center)

    s_centers: dict[str, list[tuple[float, float]]] = {}
    for item in shadow_items:
        nt = _norm_text(item["txt"])
        center = _box_center(item["box"])
        if nt and center is not None:
            s_centers.setdefault(nt, []).append(center)

    max_center_diff = 0.0
    for nt in p_set & s_set:
        if len(p_centers.get(nt, ())) == 1 and len(s_centers.get(nt, ())) == 1:
            px, py = p_centers[nt][0]
            sx, sy = s_centers[nt][0]
            dist = ((px - sx) ** 2 + (py - sy) ** 2) ** 0.5
            if dist > max_center_diff:
                max_center_diff = dist

    return {
        "exact_match": not only_primary and not only_shadow,
        "primary_count": len(p_texts),
        "shadow_count": len(s_texts),
        "only_primary": only_primary,
        "only_shadow": only_shadow,
        "merged_suspects": merged_suspects,
        "max_center_diff_px": round(max_center_diff, 1),
        "primary_texts": [i["txt"] for i in primary_items],
        "shadow_texts": [i["txt"] for i in shadow_items],
    }


def format_shadow_summary(stats: dict[str, Any], jsonl_path: str, shadow_label: str = "Apple Vision") -> str:
    """将累计统计格式化为可读分析报告。"""
    total = stats["compared"]
    matched = stats["exact_matched"]
    rate = (matched / total * 100.0) if total else 0.0
    p_avg = (stats["primary_ms_sum"] / total) if total else 0.0
    s_avg = (stats["shadow_ms_sum"] / total) if total else 0.0
    speedup = (p_avg / s_avg) if s_avg > 0 else 0.0

    lines = [
        "=== OCR 影子比对汇总报告 ===",
        f"明细日志: {os.path.abspath(jsonl_path)}",
        f"对比总帧数: {total}（完全一致: {matched} / {rate:.1f}%，跳过丢弃: {stats['dropped']}，影子报错: {stats['errors']}）",
        f"平均耗时: 主引擎={p_avg:.1f}ms | {shadow_label}={s_avg:.1f}ms（约 {speedup:.2f}x）",
        f"疑似行合并次数: {stats['merged_count']}，最大中心点偏差: {stats['max_center_diff_px']:.1f}px",
        f"已留存差异截图: {stats.get('saved_images', 0)} 张",
        "",
        f"--- 主引擎有 / {shadow_label} 缺失或不同（TOP 30）---",
    ]
    for text, count in stats["only_primary"].most_common(30):
        lines.append(f"  {count:4d}x  {text}")
    lines.append("")
    lines.append(f"--- {shadow_label} 多出或不同（TOP 30）---")
    for text, count in stats["only_shadow"].most_common(30):
        lines.append(f"  {count:4d}x  {text}")
    return "\n".join(lines) + "\n"


class RapidOCROnnxShadowEngine:
    """旧版 RapidOCR (ONNXRuntime CPU) 影子推理适配层，供新 OCR 作为主引擎时做反向影子校验。"""

    def __init__(self, log_level: str = "error"):
        self._log_level = log_level
        self._engine = None

    def _ensure_engine(self):
        if self._engine is not None:
            return self._engine
        from rapidocr import EngineType, LangDet, ModelType, OCRVersion, RapidOCR

        params = {
            "Global.use_cls": False,
            "Global.min_height": 155,
            "Global.log_level": self._log_level,
            "EngineConfig.onnxruntime.use_dml": False,
            "Det.lang_type": LangDet.CH,
            "Det.ocr_version": OCRVersion.PPOCRV4,
            "Cls.ocr_version": OCRVersion.PPOCRV4,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
            "Det.model_type": ModelType.MOBILE,
            "Rec.model_type": ModelType.MOBILE,
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
        }
        self._engine = RapidOCR(params=params)
        return self._engine

    def infer(self, img: Any, *, recognition_only: bool = False) -> list[dict[str, Any]]:
        engine = self._ensure_engine()
        if not recognition_only:
            return engine(img).to_json() or []
        pixels = engine.load_img(img)
        result = engine.recognize_txt([pixels])
        height, width = pixels.shape[:2]
        box = [[0, 0], [width, 0], [width, height], [0, height]]
        return [
            {"box": box, "txt": text.strip(), "score": float(score)}
            for text, score in zip(result.txts or (), result.scores or ())
            if text.strip() and score >= engine.text_score
        ]

    def close(self):
        self._engine = None


class OCRShadowComparator:
    """后台异步影子比对器：绝不阻塞主循环、绝不抛出异常影响主 OCR。"""

    def __init__(
        self,
        shadow_engine,
        *,
        shadow_label: str = "Apple Vision",
        replace_fn: Callable[[list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        logger=None,
        log_dir: str = SHADOW_LOG_DIR,
        max_queue_size: int = SHADOW_QUEUE_MAXSIZE,
        save_diff_images: bool = False,
        max_saved_images: int = SHADOW_DEFAULT_MAX_IMAGES,
    ):
        self._engine = shadow_engine
        self._shadow_label = str(shadow_label or "Apple Vision")
        self._replace_fn = replace_fn
        self._logger = logger
        self._log_dir = log_dir
        self._save_diff_images = bool(save_diff_images)
        self._max_saved_images = max(0, int(max_saved_images))
        os.makedirs(self._log_dir, exist_ok=True)
        self.images_dir = os.path.join(self._log_dir, "images")
        if self._save_diff_images:
            os.makedirs(self.images_dir, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        pid = os.getpid()
        self.jsonl_path = os.path.join(self._log_dir, f"shadow_{stamp}_{pid}.jsonl")
        self.summary_path = os.path.join(self._log_dir, f"shadow_{stamp}_{pid}_summary.txt")

        self._queue: queue.Queue = queue.Queue(maxsize=max(1, int(max_queue_size)))
        self._stop_event = threading.Event()
        self._closed = False
        self._seq = 0
        self._lock = threading.Lock()
        self._stats = {
            "compared": 0,
            "exact_matched": 0,
            "dropped": 0,
            "errors": 0,
            "merged_count": 0,
            "saved_images": 0,
            "primary_ms_sum": 0.0,
            "shadow_ms_sum": 0.0,
            "max_center_diff_px": 0.0,
            "only_primary": Counter(),
            "only_shadow": Counter(),
        }

        self._thread = threading.Thread(
            target=self._worker_loop,
            name="ocr-shadow-worker",
            daemon=True,
        )
        self._thread.start()
        if self._logger is not None:
            image_hint = f"，差异截图留存：{self.images_dir}（上限 {self._max_saved_images or '不限'}）" if self._save_diff_images else ""
            self._logger.info(f"已开启 OCR 影子比对（{self._shadow_label}），日志写入：{self.jsonl_path}{image_hint}")

    def submit(
        self,
        img: Any,
        *,
        recognition_only: bool,
        primary_rows: list[dict[str, Any]] | None,
        primary_elapsed_s: float,
        primary_mode: str,
    ) -> bool:
        """非阻塞提交一帧待比对数据；队列满时安全丢弃。"""
        if self._closed:
            return False
        try:
            img_copy, size = _snapshot_image(img)
            primary_copy = _extract_items(primary_rows)
            with self._lock:
                self._seq += 1
                seq = self._seq
            payload = (
                seq,
                datetime.now().isoformat(timespec="milliseconds"),
                img_copy,
                size,
                bool(recognition_only),
                primary_copy,
                float(primary_elapsed_s) * 1000.0,
                str(primary_mode),
            )
            self._queue.put_nowait(payload)
            return True
        except queue.Full:
            with self._lock:
                self._stats["dropped"] += 1
            return False
        except Exception as error:
            if self._logger is not None:
                self._logger.debug(f"OCR 影子比对入队跳过: {error}")
            return False

    def _save_diff_image(self, img_copy: Any) -> str | None:
        """将出现差异的截图以 UUID 命名保存为无损 PNG，防止重名覆盖。"""
        if not self._save_diff_images:
            return None
        with self._lock:
            if self._max_saved_images > 0 and self._stats["saved_images"] >= self._max_saved_images:
                return None
        try:
            if isinstance(img_copy, Image.Image):
                pil_img = img_copy
            elif isinstance(img_copy, np.ndarray):
                pil_img = Image.fromarray(img_copy)
            else:
                return None
            filename = f"{uuid.uuid4().hex}.png"
            abs_path = os.path.join(self.images_dir, filename)
            pil_img.save(abs_path, format="PNG")
            with self._lock:
                self._stats["saved_images"] += 1
            return os.path.join("images", filename).replace("\\", "/")
        except Exception as error:
            if self._logger is not None:
                self._logger.debug(f"保存 OCR 影子差异截图失败: {error}")
            return None

    def _process_one(self, payload):
        seq, ts, img_copy, size, recognition_only, primary_items, primary_ms, primary_mode = payload
        record: dict[str, Any] = {
            "seq": seq,
            "ts": ts,
            "size": size,
            "recognition_only": recognition_only,
            "primary_mode": primary_mode,
            "shadow_mode": self._shadow_label,
            "primary_ms": round(primary_ms, 1),
        }
        start = time.monotonic()
        has_diff = False
        try:
            raw_shadow = self._engine.infer(img_copy, recognition_only=recognition_only)
            shadow_ms = (time.monotonic() - start) * 1000.0
            if self._replace_fn is not None and raw_shadow:
                shadow_rows = self._replace_fn([dict(item) for item in raw_shadow])
            else:
                shadow_rows = raw_shadow
            diff = compare_ocr_outputs(primary_items, shadow_rows)
            record["shadow_ms"] = round(shadow_ms, 1)
            record.update(diff)
            has_diff = not diff["exact_match"]

            with self._lock:
                self._stats["compared"] += 1
                self._stats["exact_matched"] += int(diff["exact_match"])
                self._stats["primary_ms_sum"] += primary_ms
                self._stats["shadow_ms_sum"] += shadow_ms
                if diff["merged_suspects"]:
                    self._stats["merged_count"] += 1
                if diff["max_center_diff_px"] > self._stats["max_center_diff_px"]:
                    self._stats["max_center_diff_px"] = diff["max_center_diff_px"]
                self._stats["only_primary"].update(diff["only_primary"])
                self._stats["only_shadow"].update(diff["only_shadow"])
                should_flush_summary = self._stats["compared"] % 50 == 0
        except Exception as error:
            should_flush_summary = False
            has_diff = True
            record["shadow_ms"] = round((time.monotonic() - start) * 1000.0, 1)
            record["shadow_error"] = str(error)
            with self._lock:
                self._stats["errors"] += 1

        if has_diff and self._save_diff_images:
            rel_img = self._save_diff_image(img_copy)
            if rel_img:
                record["image_file"] = rel_img
                if self._logger is not None:
                    self._logger.info(
                        f"[OCR影子差异] seq={seq} rec_only={recognition_only} img={rel_img} "
                        f"| only_primary={record.get('only_primary', [])[:6]} "
                        f"| only_shadow={record.get('only_shadow', [])[:6]}"
                    )

        try:
            with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as error:
            if self._logger is not None:
                self._logger.debug(f"写入 OCR 影子日志失败: {error}")

        if should_flush_summary:
            self.write_summary()

    def _worker_loop(self):
        while not self._stop_event.is_set() or not self._queue.empty():
            try:
                payload = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                self._process_one(payload)
            except Exception as error:
                if self._logger is not None:
                    self._logger.debug(f"OCR 影子比对异常: {error}")
            finally:
                self._queue.task_done()

    def write_summary(self) -> str:
        with self._lock:
            snapshot = {
                **self._stats,
                "only_primary": Counter(self._stats["only_primary"]),
                "only_shadow": Counter(self._stats["only_shadow"]),
            }
        summary = format_shadow_summary(snapshot, self.jsonl_path, shadow_label=self._shadow_label)
        try:
            with open(self.summary_path, "w", encoding="utf-8") as fh:
                fh.write(summary)
        except Exception as error:
            if self._logger is not None:
                self._logger.debug(f"写入 OCR 影子汇总失败: {error}")
        return summary

    def close(self, timeout: float = 3.0):
        if self._closed:
            return
        self._closed = True
        self._stop_event.set()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout)
        if hasattr(self._engine, "close"):
            try:
                self._engine.close()
            except Exception:
                pass
        summary = self.write_summary()
        if self._logger is not None and self._stats["compared"] > 0:
            self._logger.info(f"OCR 影子比对汇总已写入：{self.summary_path}")
            for line in summary.splitlines()[:4]:
                self._logger.info(line)
