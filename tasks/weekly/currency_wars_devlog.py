"""货币战争开发模式结构化日志（JSONL + 人类可读时间线 + 可选关键帧截图）。

默认关闭（零开销、零写盘）；通过配置 `currencywars_dev_log_enable: true` 或环境变量
`MARCH7TH_CW_DEV_LOG=1` 启用。另支持开发测试环境变量 `MARCH7TH_CW_STOP_STAGE=1-3`
在抵达指定节点时记录完整现场并优雅停机。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any

from tasks.weekly import currency_wars_strategy as strategy

DEV_LOG_DIR = Path("logs/currency_wars_dev")


def _env_flag(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return raw.strip().lower() in ("1", "true", "yes", "on")


def get_dev_stop_stage() -> str | None:
    raw = os.environ.get("MARCH7TH_CW_STOP_STAGE", "").strip()
    return raw or None


def get_dev_stop_abandon() -> bool:
    return bool(_env_flag("MARCH7TH_CW_STOP_ABANDON"))


def _role_tag(front: bool, back: bool | None) -> str:
    if front and back:
        return "前后台"
    if front:
        return "前台"
    if back:
        return "后台"
    return "未知"


def serialize_slot(slot: strategy.Slot) -> dict[str, Any]:
    unit = slot.unit
    if unit is None:
        return {"zone": slot.zone, "idx": slot.index, "occupied": slot.occupied, "blocked": slot.blocked, "name": None}
    return {
        "zone": slot.zone,
        "idx": slot.index,
        "name": unit.name,
        "role": _role_tag(unit.front, unit.back),
        "stars": unit.stars,
        "output": unit.is_output,
        "equip": unit.equipment,
        "cost": unit.cost,
        "sell_price": strategy.opening_sell_price(slot),
        "has_halo": unit.has_halo,
        "blocked": slot.blocked,
    }


def serialize_board(board: strategy.Board | None) -> dict[str, Any] | None:
    if board is None:
        return None
    front = [serialize_slot(s) for s in board.slots if s.zone == "front" and s.occupied]
    back = [serialize_slot(s) for s in board.slots if s.zone == "back" and s.occupied]
    bench = [serialize_slot(s) for s in board.slots if s.zone == "bench" and s.occupied]
    return {
        "stage": board.stage,
        "gold": board.gold,
        "interest_tier": (board.gold // 10) if board.gold is not None else None,
        "hp": board.hp,
        "level": board.level,
        "exp": list(board.exp) if board.exp is not None else None,
        "used": board.used,
        "capacity": board.capacity,
        "front_count": board.front_count,
        "empty_bench": len(board.empty_bench),
        "front": front,
        "back": back,
        "bench": bench,
    }


def serialize_offers(offers: tuple[strategy.Offer, ...] | list[strategy.Offer]) -> list[dict[str, Any]]:
    return [
        {
            "col": o.column + 1,
            "name": o.name,
            "cost": o.cost,
            "stars": o.stars,
            "role": _role_tag(o.front, o.back),
        }
        for o in offers
    ]


def _unsellable_reason(slot: strategy.Slot) -> str:
    unit = slot.unit
    if slot.blocked:
        return "locked"
    if unit is None:
        return "unidentified"
    if unit.name in strategy.SPECIAL:
        return "special"
    if unit.has_halo:
        return "has_halo"
    if unit.stars != 1:
        return f"stars={unit.stars}"
    if unit.equipment not in (None, 0):
        return f"equipped={unit.equipment}"
    return "unknown_cost"


def analyze_opening_board(board: strategy.Board, *, interest_cap: int = strategy.OPENING_INTEREST_CAP) -> dict[str, Any]:
    """生成开局吃息 Phase B 的完整审计详情：每张卡为何可卖、不可卖、最终选卖哪些卡及目标利息档。"""
    sellable = []
    unsellable = []
    for slot in board.slots:
        if not slot.occupied:
            continue
        price = strategy.opening_sell_price(slot)
        if price is not None:
            sellable.append({
                "zone": slot.zone,
                "idx": slot.index,
                "name": slot.unit.name,
                "role": _role_tag(slot.unit.front, slot.unit.back),
                "output": slot.unit.is_output,
                "price": price,
            })
        else:
            unsellable.append({
                "zone": slot.zone,
                "idx": slot.index,
                "name": slot.unit.name if slot.unit else None,
                "reason": _unsellable_reason(slot),
            })
    planned = strategy.opening_interest_sales(board, interest_cap=interest_cap)
    planned_sum = sum(strategy.opening_sell_price(s) or 0 for s in planned)
    gold = board.gold
    cur_tier = min(interest_cap, gold // 10) if gold is not None else None
    sellable_total = sum(item["price"] for item in sellable)
    expected_gold = (gold + planned_sum) if gold is not None else None
    expected_tier = min(interest_cap, expected_gold // 10) if expected_gold is not None else None
    return {
        "gold": gold,
        "cur_tier": cur_tier,
        "has_front": strategy.opening_has_front(board),
        "sellable": sellable,
        "unsellable": unsellable,
        "sellable_total": sellable_total,
        "max_possible_gold": (gold + sellable_total) if gold is not None else None,
        "planned_sales": [
            {"zone": s.zone, "idx": s.index, "name": s.unit.name, "price": strategy.opening_sell_price(s)}
            for s in planned
        ],
        "expected_gold_after": expected_gold,
        "expected_tier_after": expected_tier,
    }


def _short_units(items: list[dict[str, Any]]) -> str:
    if not items:
        return "无"
    parts = []
    for u in items:
        name = u.get("name") or "?"
        role = u.get("role", "")
        stars = f"{u['stars']}★" if u.get("stars") else ""
        price = f"{u['sell_price']}金" if u.get("sell_price") is not None else ""
        out = "输" if u.get("output") else ""
        meta = "/".join(x for x in (role, stars, price, out) if x)
        parts.append(f"{name}({meta})" if meta else name)
    return ", ".join(parts)


class CurrencyWarsDevLogger:
    """货币战争开发模式结构化日志记录器（异常静默，绝不影响主流程）。"""

    def __init__(
        self,
        *,
        enabled: bool = False,
        save_images: bool = False,
        logger=None,
        log_dir: Path | str = DEV_LOG_DIR,
    ) -> None:
        self.enabled = bool(enabled)
        self.save_images = bool(enabled and save_images)
        self._logger = logger
        self._log_dir = Path(log_dir)
        self._started = time.monotonic()
        self._seq = 0
        self._last_stage_state: dict[str, Any] | None = None
        self.jsonl_path: Path | None = None
        self.text_path: Path | None = None
        self.images_dir: Path | None = None

        if self.enabled:
            try:
                self._log_dir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                pid = os.getpid()
                self.jsonl_path = self._log_dir / f"cw_dev_{stamp}_{pid}.jsonl"
                self.text_path = self._log_dir / f"cw_dev_{stamp}_{pid}.log"
                if self.save_images:
                    self.images_dir = self._log_dir / "images"
                    self.images_dir.mkdir(parents=True, exist_ok=True)
                if self._logger is not None:
                    img_hint = f"，截图目录：{self.images_dir}" if self.save_images else ""
                    self._logger.info(
                        f"[CW-DEV] 已开启开发模式日志：{self.text_path} / {self.jsonl_path}{img_hint}"
                    )
            except Exception:
                self.enabled = False

    @classmethod
    def from_config(cls, cfg, *, logger=None, log_dir: Path | str = DEV_LOG_DIR) -> "CurrencyWarsDevLogger":
        env_en = _env_flag("MARCH7TH_CW_DEV_LOG")
        if env_en is not None:
            enabled = env_en
        else:
            try:
                enabled = bool(cfg.get_value("currencywars_dev_log_enable", False))
            except Exception:
                enabled = False
        env_img = _env_flag("MARCH7TH_CW_DEV_SAVE_IMAGES")
        if env_img is not None:
            save_images = env_img
        else:
            try:
                save_images = bool(cfg.get_value("currencywars_dev_log_save_images", False))
            except Exception:
                save_images = False
        return cls(enabled=enabled, save_images=save_images, logger=logger, log_dir=log_dir)

    def _save_image(self, image, seq: int, stage: str | None, event: str) -> str | None:
        if not self.save_images or image is None or self.images_dir is None:
            return None
        try:
            safe_stage = (stage or "none").replace("/", "_")
            fname = f"{seq:04d}_{safe_stage}_{event}.png"
            target = self.images_dir / fname
            image.save(target, format="PNG")
            return f"images/{fname}"
        except Exception:
            return None

    def _format_human(self, seq: int, elapsed_s: float, event: str, stage: str | None, summary: str | None, data: dict[str, Any]) -> str:
        st = stage or "-"
        if summary:
            return f"#{seq:04d} +{elapsed_s:7.1f}s | [{st}] {event:<20s} | {summary}"
        compact = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if len(compact) > 220:
            compact = compact[:217] + "..."
        return f"#{seq:04d} +{elapsed_s:7.1f}s | [{st}] {event:<20s} | {compact}"

    def emit(
        self,
        event: str,
        *,
        stage: str | None = None,
        summary: str | None = None,
        image=None,
        echo: bool = True,
        **payload: Any,
    ) -> None:
        if not self.enabled:
            return
        try:
            self._seq += 1
            seq = self._seq
            elapsed_s = round(time.monotonic() - self._started, 2)
            record: dict[str, Any] = {
                "seq": seq,
                "ts": datetime.now().isoformat(timespec="milliseconds"),
                "elapsed_s": elapsed_s,
                "stage": stage,
                "event": event,
                **payload,
            }
            if img_rel := self._save_image(image, seq, stage, event):
                record["image"] = img_rel
            line_text = self._format_human(seq, elapsed_s, event, stage, summary, payload)
            if self.jsonl_path is not None:
                with open(self.jsonl_path, "a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            if self.text_path is not None:
                with open(self.text_path, "a", encoding="utf-8") as fh:
                    fh.write(f"{record['ts']} | {line_text}\n")
            if echo and self._logger is not None:
                self._logger.info(f"[CW-DEV] {line_text}")
        except Exception:
            pass

    def emit_board(
        self,
        event: str,
        board: strategy.Board | None,
        *,
        note: str = "",
        image=None,
        **extra: Any,
    ) -> None:
        if not self.enabled or board is None:
            return
        bdict = serialize_board(board)
        prefix = f"{note} | " if note else ""
        summary = (
            f"{prefix}金={board.gold}(息{bdict['interest_tier']}) 血={board.hp} "
            f"人口={board.used}/{board.capacity}(Lv.{board.level}) "
            f"| 前[{_short_units(bdict['front'])}] 后[{_short_units(bdict['back'])}] 备[{_short_units(bdict['bench'])}]"
        )
        self.emit(event, stage=board.stage, summary=summary, image=image, board=bdict, **extra)

    def track_stage_transition(self, stage: str | None, *, gold: int | None, hp: int | None, board: strategy.Board | None = None, image=None) -> None:
        """进入新节点时自动计算上一节点的耗时、金币净变化和掉血量。"""
        if not self.enabled or not stage:
            return
        now = time.monotonic()
        prev = self._last_stage_state
        if prev is not None and prev["stage"] == stage:
            return
        delta: dict[str, Any] = {}
        if prev is not None:
            dt = round(now - prev["at"], 1)
            g_delta = (gold - prev["gold"]) if gold is not None and prev["gold"] is not None else None
            hp_delta = (hp - prev["hp"]) if hp is not None and prev["hp"] is not None else None
            delta = {
                "from_stage": prev["stage"],
                "prev_elapsed_s": dt,
                "gold_delta": g_delta,
                "hp_delta": hp_delta,
            }
            g_txt = f"{g_delta:+d}" if g_delta is not None else "?"
            h_txt = f"{hp_delta:+d}" if hp_delta is not None else "?"
            summary = (
                f"切入 {stage}（上节点 {prev['stage']} 用时 {dt:.1f}s，"
                f"金 {prev['gold']}→{gold}({g_txt})，血 {prev['hp']}→{hp}({h_txt})）"
            )
        else:
            summary = f"首入节点 {stage}（金={gold}，血={hp}）"

        self._last_stage_state = {"stage": stage, "at": now, "gold": gold, "hp": hp}
        self.emit(
            "stage_enter",
            stage=stage,
            summary=summary,
            image=image,
            gold=gold,
            hp=hp,
            delta=delta,
            board=serialize_board(board),
        )

    def mark_stage_exit(self, stage: str | None, *, gold: int | None, hp: int | None) -> None:
        """在点击出战离开备战页时刷新基线金币/血量，让下一节点的 gold_delta/hp_delta 精准反映战斗+结算收益。"""
        if not self.enabled or not stage:
            return
        self._last_stage_state = {"stage": stage, "at": time.monotonic(), "gold": gold, "hp": hp}
