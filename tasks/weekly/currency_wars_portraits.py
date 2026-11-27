"""货币战争 S2 商店角色肖像自学习缓存与懒触发 OpenCV 兜底匹配。

设计原则：
1. 仅在 OCR 漏检或返回非闭集未知角色名时懒触发匹配，正常帧零额外开销。
2. 2-次一致确认（2-sighting consensus）：单帧滑入动画或特效遮挡（与稳定帧 NCC ~0.33）
   绝不会被写入已确认模板库，只有两次稳定识别结果 NCC >= 0.85 时才晋升为可信模板。
3. 严苛双阈值（score >= 0.72 且 margin >= 0.12）+ HSV 费用档位候选过滤，
   宁缺毋滥，绝不把玩家自定义开拓者昵称误判成其他角色。
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from tasks.weekly.currency_wars_roster import S2_EMPLOYEE_COSTS

PORTRAIT_SIZE = (78, 45)  # (width, height)
DEFAULT_PORTRAIT_CACHE_PATH = Path("temp/currency_wars_s2_portraits.npz")


def extract_shop_portrait(card: np.ndarray) -> np.ndarray | None:
    """从商店卡面裁片（107x201x3）提取去除右上角前后台方块和试用角标后的特征缩略图。"""
    if card is None or card.ndim != 3 or card.shape[2] != 3:
        return None
    height, width = card.shape[:2]
    if height < 80 or width < 140:
        return None
    sub = card[12:min(102, height), 12:min(168, width)]
    if sub.size == 0 or float(sub.std(axis=(0, 1)).max()) < 24.0:
        return None
    return cv2.resize(sub, PORTRAIT_SIZE, interpolation=cv2.INTER_AREA).astype(np.uint8, copy=False)


def _portrait_ncc(sample: np.ndarray, template: np.ndarray) -> float:
    return float(cv2.matchTemplate(sample, template, cv2.TM_CCOEFF_NORMED)[0, 0])


class ShopPortraitCache:
    """进程内商店角色肖像自学习缓存（支持可选 .npz 跨局持久化）。"""

    CONFIRM_THRESHOLD = 0.85
    MATCH_THRESHOLD = 0.72
    MATCH_MARGIN = 0.12

    def __init__(self) -> None:
        self._pending: dict[str, np.ndarray] = {}
        self._confirmed: dict[str, np.ndarray] = {}
        self._dirty: bool = False

    @property
    def confirmed_names(self) -> frozenset[str]:
        return frozenset(self._confirmed)

    def reset(self) -> None:
        self._pending.clear()
        self._confirmed.clear()
        self._dirty = False

    def observe(self, name: str, card: np.ndarray) -> bool:
        """记录高置信度精确识别的 1 星商店卡肖像。两次一致确认后晋升为可信模板。"""
        if name not in S2_EMPLOYEE_COSTS or name in self._confirmed:
            return False
        feat = extract_shop_portrait(card)
        if feat is None:
            return False
        previous = self._pending.get(name)
        if previous is None:
            self._pending[name] = feat
            return False
        if _portrait_ncc(previous, feat) >= self.CONFIRM_THRESHOLD:
            merged = ((previous.astype(np.uint16) + feat.astype(np.uint16)) // 2).astype(np.uint8)
            self._confirmed[name] = merged
            self._pending.pop(name, None)
            self._dirty = True
            return True
        # 两次观测不一致（例如前一次落在滑入/刷新动画帧），丢弃旧样本保留新样本等待下一次复核。
        self._pending[name] = feat
        return False

    def match(self, card: np.ndarray, *, cost: int | None = None) -> tuple[str, float] | None:
        """在已确认模板中查找匹配角色。提供费用时仅检索对应费阶，降低误匹配并提速。"""
        if not self._confirmed:
            return None
        feat = extract_shop_portrait(card)
        if feat is None:
            return None
        if cost is not None:
            candidates = [
                (cname, tmpl) for cname, tmpl in self._confirmed.items()
                if cost in S2_EMPLOYEE_COSTS.get(cname, ())
            ]
        else:
            candidates = list(self._confirmed.items())
        if not candidates:
            return None
        scores = sorted(((_portrait_ncc(feat, tmpl), cname) for cname, tmpl in candidates), reverse=True)
        best_score, best_name = scores[0]
        second_score = scores[1][0] if len(scores) > 1 else 0.0
        if best_score >= self.MATCH_THRESHOLD and (len(scores) == 1 or best_score - second_score >= self.MATCH_MARGIN):
            return best_name, best_score
        return None

    def load_file(self, path: Path = DEFAULT_PORTRAIT_CACHE_PATH) -> int:
        """从 .npz 加载已确认的商店角色肖像模板。文件不存在或损坏时安全忽略。"""
        target = Path(path)
        if not target.exists():
            return 0
        loaded = 0
        expected_shape = (PORTRAIT_SIZE[1], PORTRAIT_SIZE[0], 3)
        try:
            with np.load(target, allow_pickle=False) as archive:
                for name in archive.files:
                    if name not in S2_EMPLOYEE_COSTS or name in self._confirmed:
                        continue
                    arr = archive[name]
                    if isinstance(arr, np.ndarray) and arr.shape == expected_shape and arr.dtype == np.uint8:
                        self._confirmed[name] = arr.copy()
                        loaded += 1
        except Exception:
            return loaded
        return loaded

    def save_file(self, path: Path = DEFAULT_PORTRAIT_CACHE_PATH, *, force: bool = False) -> bool:
        """仅在有新确认模板时将已确认模板库压缩保存到 .npz。"""
        if not self._confirmed or (not self._dirty and not force):
            return False
        target = Path(path)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, **self._confirmed)
            self._dirty = False
            return True
        except Exception:
            return False


SHOP_PORTRAIT_CACHE = ShopPortraitCache()
