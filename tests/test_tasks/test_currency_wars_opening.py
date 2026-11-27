"""货币战争常规模式 1-1 / 1-2 开局极限吃息规划与执行器单元测试。"""

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tasks.weekly import currency_wars_strategy as strategy
from tasks.weekly.currency_wars import CurrencyWars
from tasks.weekly.currency_wars_strategy import (
    Board,
    Offer,
    Slot,
    Unit,
    opening_cheapest_front_offer,
    opening_deployment_moves,
    opening_emergency_sell,
    opening_has_front,
    opening_interest_sales,
    opening_sell_price,
)
from tasks.weekly.currency_wars_ui import Label, Page


def _make_board(
    *,
    stage="1-1",
    gold=8,
    capacity=3,
    field_units=(),
    bench_units=(),
    blocked_bench=(),
):
    slots = []
    front_idx = 0
    back_idx = 0
    for zone, unit in field_units:
        if zone == "front":
            slots.append(Slot("front", front_idx, (745 + front_idx * 143, 405), True, unit))
            front_idx += 1
        else:
            slots.append(Slot("back", back_idx, (605 + back_idx * 143, 667), True, unit))
            back_idx += 1
    for i in range(front_idx, 4):
        slots.append(Slot("front", i, (745 + i * 143, 405), False, None))
    for i in range(back_idx, 6):
        slots.append(Slot("back", i, (605 + i * 143, 667), False, None))
    for i in range(9):
        if i < len(bench_units) and bench_units[i] is not None:
            slots.append(Slot("bench", i, (440 + i * 125, 912), True, bench_units[i], blocked=(i in blocked_bench)))
        else:
            slots.append(Slot("bench", i, (440 + i * 125, 912), False, None, blocked=(i in blocked_bench)))
    used = sum(1 for s in slots if s.zone != "bench" and s.occupied)
    return Board(stage, gold, 100, used, capacity, 3, (0, 2), tuple(slots), strategy.LINEUPS[strategy.HIGH_ANAXA], "3-7")


def _u(name, *, front=True, back=False, stars=1, output=True, equipment=0, cost=None, has_halo=False):
    return Unit(name, front, back, stars=stars, output=output, equipment=equipment, has_halo=has_halo, cost=cost)


def test_opening_example_1_8g_with_2g_and_1g_front_sells_2g_keeps_1g_front():
    # 例 1：8 金 + 2 金前台 + 1 金前台 -> 卖 2 金凑 10 金利息，留 1 金前台
    board = _make_board(
        gold=8,
        bench_units=(
            _u("大黑塔", front=True, back=False, cost=2),
            _u("桂乃芬", front=True, back=False, cost=1),
        ),
    )
    sales = opening_interest_sales(board)
    assert [s.unit.name for s in sales] == ["大黑塔"]


def test_opening_example_2_8g_with_2g_and_1g_back_has_no_front():
    # 例 2：8 金 + 2 金后台 + 1 金后台（无前台）-> Phase A 识别为无前台，Phase B 绝不卖空
    board = _make_board(
        gold=8,
        bench_units=(
            _u("白露", front=False, back=True, output=False, cost=2),
            _u("刻律德菈", front=False, back=True, output=False, cost=1),
        ),
    )
    assert opening_has_front(board) is False
    assert opening_interest_sales(board) == ()

    # 若 Phase A 从商店买入 1 金前台卡 -> 剩 7 金 + 2金后台 + 1金后台 + 1金前台 -> 卖掉两张后台凑 10 金
    after_buy_1g = _make_board(
        gold=7,
        bench_units=(
            _u("白露", front=False, back=True, output=False, cost=2),
            _u("刻律德菈", front=False, back=True, output=False, cost=1),
            _u("桂乃芬", front=True, back=False, output=True, cost=1),
        ),
    )
    assert [s.unit.name for s in opening_interest_sales(after_buy_1g)] == ["白露", "刻律德菈"]

    # 若 Phase A 商店最低前台卡为 2 金 -> 买完剩 6 金 + 2金后台 + 1金后台 -> 最高 9 金凑不到 10 -> 一张不卖
    after_buy_2g = _make_board(
        gold=6,
        bench_units=(
            _u("白露", front=False, back=True, output=False, cost=2),
            _u("刻律德菈", front=False, back=True, output=False, cost=1),
            _u("大黑塔", front=True, back=False, output=True, cost=2),
        ),
    )
    assert opening_interest_sales(after_buy_2g) == ()


def test_opening_minimal_selling_does_not_oversell_and_preserves_output_front():
    # 9 金 + 3 张 1 金前台（含 1 张输出 + 2 张非输出）：只需卖 1 张到 10 金，绝不多卖第 2 张，且保留输出前台
    board = _make_board(
        gold=9,
        bench_units=(
            _u("那刻夏", front=True, output=True, cost=1),
            _u("瓦尔特", front=True, output=False, cost=1),
            _u("灵砂", front=True, output=False, cost=1),
        ),
    )
    sales = opening_interest_sales(board)
    assert len(sales) == 1
    assert sales[0].unit.name != "那刻夏"


def test_opening_respects_interest_cap_and_excludes_unsellable_cards():
    # 1. 已达 50 金利息上限 -> 不卖卡
    capped = _make_board(
        gold=58,
        bench_units=(
            _u("大黑塔", front=True, cost=2),
            _u("桂乃芬", front=True, cost=1),
        ),
    )
    assert opening_interest_sales(capped) == ()

    # 2. 排除不可售卡（SPECIAL / 锁定 / 带装备 / 2 星 / 未知费用）
    special_slot = Slot("bench", 0, (440, 912), True, _u("佩佩", front=False, back=True, cost=2))
    equipped_slot = Slot("bench", 1, (565, 912), True, _u("白露", front=False, back=True, equipment=1, cost=2))
    two_star_slot = Slot("bench", 2, (690, 912), True, _u("大黑塔", front=True, stars=2, cost=2))
    locked_slot = Slot("bench", 3, (815, 912), True, _u("花火", front=True, cost=2), blocked=True)
    unknown_slot = Slot("bench", 4, (940, 912), True, _u("SHETOU777", front=True, cost=None))
    normal_slot = Slot("bench", 5, (1065, 912), True, _u("白露", front=False, back=True, cost=None))

    assert opening_sell_price(special_slot) is None
    assert opening_sell_price(equipped_slot) is None
    assert opening_sell_price(two_star_slot) is None
    assert opening_sell_price(locked_slot) is None
    assert opening_sell_price(unknown_slot) is None
    # 未显式传 cost 时可从 S2 闭集固定费用表解析（白露 = 2 金）
    assert opening_sell_price(normal_slot) == 2

    # 仅有不可售的 2 星卡（前台）+ 可售 2 金后台，8 金时可卖后台凑 10 金且不会动 2 星前台
    board = _make_board(
        gold=8,
        bench_units=(
            _u("大黑塔", front=True, stars=2, cost=2),
            _u("白露", front=False, back=True, cost=2),
            _u("佩佩", front=False, back=True, cost=2),
        ),
    )
    assert [s.unit.name for s in opening_interest_sales(board)] == ["白露"]


def test_opening_preserves_10g_line_after_forced_front_purchase():
    # 10 金 + 2 张 1 金后台 -> Phase A 买入 1 金前台后变 9 金 -> Phase B 卖 1 张后台保回 10 金利息线
    after_buy = _make_board(
        gold=9,
        bench_units=(
            _u("刻律德菈", front=False, back=True, cost=1),
            _u("托帕&账账", front=False, back=True, cost=1),
            _u("那刻夏", front=True, back=False, cost=1),
        ),
    )
    sales = opening_interest_sales(after_buy)
    assert len(sales) == 1
    assert sales[0].unit.front is False


def test_opening_cheapest_front_offer_and_emergency_sell():
    offers = (
        Offer("白露", 2, (473, 194), 0, front=False, back=True),
        Offer("星神★阿哈", 4, (742, 194), 1, front=True, back=False),
        Offer("大黑塔", 2, (1011, 194), 2, front=True, back=False),
        Offer("波提欧", 1, (1280, 194), 3, front=True, back=False),
    )
    assert opening_cheapest_front_offer(offers).name == "波提欧"

    # 紧急卖卡优先卖最便宜的备战席后台卡
    board = _make_board(
        gold=0,
        field_units=(("back", _u("白露", front=False, back=True, cost=2)),),
        bench_units=(
            _u("花火", front=False, back=True, cost=2),
            _u("刻律德菈", front=False, back=True, cost=1),
        ),
    )
    assert opening_emergency_sell(board).unit.name == "刻律德菈"


def test_opening_deployment_moves_fills_front_and_leaves_under_capacity_ready():
    # 情况 1：只留了 1 张前台卡在备战席 -> 拖到前台 1 号位；拖完后备战为空、前台 1/3 -> 返回空（直接点出战跳过确认）
    b1 = _make_board(gold=10, bench_units=(_u("桂乃芬", front=True, cost=1),))
    moves = opening_deployment_moves(b1)
    assert len(moves) == 1
    assert moves[0][0].unit.name == "桂乃芬" and moves[0][1].zone == "front"

    b1_done = _make_board(gold=10, field_units=(("front", _u("桂乃芬", front=True, cost=1)),))
    assert opening_deployment_moves(b1_done) == ()

    # 情况 2：满编全后台（3/3）+ 备战席刚买进 1 张前台卡 -> 退下 1 张后台卡、补上前台卡
    b2 = _make_board(
        gold=6,
        capacity=3,
        field_units=(
            ("back", _u("白露", front=False, back=True, cost=2)),
            ("back", _u("刻律德菈", front=False, back=True, cost=1)),
            ("back", _u("托帕&账账", front=False, back=True, cost=1)),
        ),
        bench_units=(_u("桂乃芬", front=True, cost=1),),
    )
    swap = opening_deployment_moves(b2)
    assert len(swap) == 2
    assert swap[0][0].zone == "back" and swap[0][1].zone == "bench"
    assert swap[1][0].unit.name == "桂乃芬" and swap[1][1].zone == "front"


def test_use_opening_interest_switch_and_executor_flow(monkeypatch):
    from tasks.weekly import currency_wars as cw_mod

    cw = CurrencyWars()
    cw.default_strategy = False
    cw.mode = "normal"
    cw.lineup = strategy.LINEUPS[strategy.HIGH_ANAXA]

    # 1. 验证开关与模式/节点门控
    monkeypatch.setattr(cw_mod.cfg, "get_value", lambda k, d=None: True if k == "currencywars_opening_interest_enable" else d)
    assert cw._use_opening_interest("1-1") is True
    assert cw._use_opening_interest("1-2") is True
    assert cw._use_opening_interest("1-3") is False
    cw.mode = "overclock"
    assert cw._use_opening_interest("1-1") is False
    cw.mode = "normal"
    monkeypatch.setattr(cw_mod.cfg, "get_value", lambda k, d=None: False if k == "currencywars_opening_interest_enable" else d)
    assert cw._use_opening_interest("1-1") is False

    # 2. 验证执行器完整链路：无前台(0金, 两张后台) -> 开店看1金前台 -> 卖1金后台凑钱 -> 买1金前台 -> 上阵 -> 直接出战（跳过配装）
    monkeypatch.setattr(cw_mod.cfg, "get_value", lambda k, d=None: True if k == "currencywars_opening_interest_enable" else d)
    state = {
        "board": _make_board(
            stage="1-1",
            gold=0,
            bench_units=(
                _u("刻律德菈", front=False, back=True, cost=1),
                _u("白露", front=False, back=True, cost=2),
            ),
        ),
        "actions": [],
    }
    board_frame = SimpleNamespace(
        page=Page.BOARD, stage="1-1", board_advance=Label("出战", (1818, 750)),
    )
    shop_frame = SimpleNamespace(
        page=Page.SHOP,
        stage="1-1",
        gold=0,
        offers=(Offer("桂乃芬", 1, (473, 194), 0, front=True, back=False),),
        shop_refresh_price=2,
    )

    monkeypatch.setattr(cw, "_read_board", lambda f: (board_frame, state["board"]))
    monkeypatch.setattr(cw, "_open_shop", lambda f: replace_shop_gold(shop_frame, state["board"].gold))
    monkeypatch.setattr(cw, "_settle_shop", lambda f: f)
    monkeypatch.setattr(cw, "_close_shop", lambda f: board_frame)

    def fake_sell(f, slot, *, identified=False):
        price = opening_sell_price(slot)
        state["actions"].append(("sell", slot.unit.name, price))
        new_slots = tuple(
            replace(s, occupied=False, unit=None) if (s.zone, s.index) == (slot.zone, slot.index) else s
            for s in state["board"].slots
        )
        state["board"] = replace(state["board"], gold=state["board"].gold + price, slots=new_slots)
        return board_frame, True

    def fake_buy(f, b, offer):
        state["actions"].append(("buy", offer.name, offer.cost))
        new_slots = list(state["board"].slots)
        empty_idx = next(i for i, s in enumerate(new_slots) if s.zone == "bench" and not s.occupied)
        new_slots[empty_idx] = replace(
            new_slots[empty_idx],
            occupied=True,
            unit=_u(offer.name, front=offer.front, back=bool(offer.back), cost=offer.cost),
        )
        state["board"] = replace(state["board"], gold=state["board"].gold - offer.cost, slots=tuple(new_slots))
        return board_frame, True

    def fake_move(f, b, src, dst):
        state["actions"].append(("move", src.unit.name, dst.zone))
        new_slots = []
        for s in state["board"].slots:
            if (s.zone, s.index) == (src.zone, src.index):
                new_slots.append(replace(s, occupied=False, unit=None))
            elif (s.zone, s.index) == (dst.zone, dst.index):
                new_slots.append(replace(s, occupied=True, unit=src.unit))
            else:
                new_slots.append(s)
        used = sum(1 for s in new_slots if s.zone != "bench" and s.occupied)
        state["board"] = replace(state["board"], used=used, slots=tuple(new_slots))
        return board_frame

    def fake_advance(f, fight):
        state["actions"].append(("advance", fight.text, state["board"].used, state["board"].gold))
        return SimpleNamespace(page=Page.CONFIRM_FIGHT, stage="1-1")

    monkeypatch.setattr(cw, "_sell_reserve", fake_sell)
    monkeypatch.setattr(cw, "_buy_opening_front_offer", fake_buy)
    monkeypatch.setattr(cw, "_move", fake_move)
    monkeypatch.setattr(cw, "_advance_board", fake_advance)
    monkeypatch.setattr(cw, "_equip", MagicMock(side_effect=AssertionError("1-1/1-2 开局吃息不应穿装备")))

    result = cw._prepare_opening_interest(board_frame)
    assert result.page == Page.CONFIRM_FIGHT
    assert state["actions"] == [
        ("sell", "刻律德菈", 1),
        ("buy", "桂乃芬", 1),
        ("move", "桂乃芬", "front"),
        ("move", "白露", "back"),
        ("advance", "出战", 2, 0),
    ]


def replace_shop_gold(sf, gold):
    return SimpleNamespace(
        page=sf.page,
        stage=sf.stage,
        gold=gold,
        offers=sf.offers,
        shop_refresh_price=sf.shop_refresh_price,
    )


def test_executor_has_front_skips_shop_sells_2g_and_deploys_single_front(monkeypatch):
    """8 金 + 2 金前台 + 1 金前台：不开商店、卖 2 金凑 10 金、只上 1 金前台（1/3 未满编）直接进出战确认。"""
    from tasks.weekly import currency_wars as cw_mod

    cw = CurrencyWars()
    cw.default_strategy = False
    cw.mode = "normal"
    cw.lineup = strategy.LINEUPS[strategy.HIGH_ANAXA]
    monkeypatch.setattr(cw_mod.cfg, "get_value", lambda k, d=None: True if k == "currencywars_opening_interest_enable" else d)

    state = {
        "board": _make_board(
            stage="1-2",
            gold=8,
            bench_units=(
                _u("大黑塔", front=True, back=False, cost=2),
                _u("桂乃芬", front=True, back=False, cost=1),
            ),
        ),
        "actions": [],
    }
    board_frame = SimpleNamespace(page=Page.BOARD, stage="1-2", board_advance=Label("出战", (1818, 750)))
    monkeypatch.setattr(cw, "_read_board", lambda f: (board_frame, state["board"]))
    monkeypatch.setattr(cw, "_open_shop", MagicMock(side_effect=AssertionError("已有前台卡时不应开商店")))
    monkeypatch.setattr(cw, "_equip", MagicMock(side_effect=AssertionError("开局吃息不应穿装备")))

    def fake_sell(f, slot, *, identified=False):
        price = opening_sell_price(slot)
        state["actions"].append(("sell", slot.unit.name, price))
        new_slots = tuple(
            replace(s, occupied=False, unit=None) if (s.zone, s.index) == (slot.zone, slot.index) else s
            for s in state["board"].slots
        )
        state["board"] = replace(state["board"], gold=state["board"].gold + price, slots=new_slots)
        return board_frame, True

    def fake_move(f, b, src, dst):
        state["actions"].append(("move", src.unit.name, dst.zone))
        new_slots = [
            replace(s, occupied=False, unit=None) if (s.zone, s.index) == (src.zone, src.index)
            else replace(s, occupied=True, unit=src.unit) if (s.zone, s.index) == (dst.zone, dst.index)
            else s
            for s in state["board"].slots
        ]
        used = sum(1 for s in new_slots if s.zone != "bench" and s.occupied)
        state["board"] = replace(state["board"], used=used, slots=tuple(new_slots))
        return board_frame

    def fake_advance(f, fight):
        state["actions"].append(("advance", state["board"].used, state["board"].gold))
        return SimpleNamespace(page=Page.CONFIRM_FIGHT, stage="1-2")

    monkeypatch.setattr(cw, "_sell_reserve", fake_sell)
    monkeypatch.setattr(cw, "_move", fake_move)
    monkeypatch.setattr(cw, "_advance_board", fake_advance)

    res = cw._prepare_opening_interest(board_frame)
    assert res.page == Page.CONFIRM_FIGHT
    assert state["actions"] == [
        ("sell", "大黑塔", 2),
        ("move", "桂乃芬", "front"),
        ("advance", 1, 10),
    ]


def test_executor_no_front_in_shop_sells_to_refresh_then_buys_front(monkeypatch):
    """无前台(1金) + 商店全后台(刷新2金) + 手牌有1金/2金后台：先卖1金凑刷新费 -> 刷新 -> 买1金前台 -> 上阵。"""
    from tasks.weekly import currency_wars as cw_mod

    cw = CurrencyWars()
    cw.default_strategy = False
    cw.mode = "normal"
    cw.lineup = strategy.LINEUPS[strategy.HIGH_ANAXA]
    monkeypatch.setattr(cw_mod.cfg, "get_value", lambda k, d=None: True if k == "currencywars_opening_interest_enable" else d)

    state = {
        "board": _make_board(
            stage="1-1",
            gold=1,
            bench_units=(
                _u("刻律德菈", front=False, back=True, cost=1),
                _u("白露", front=False, back=True, cost=2),
            ),
        ),
        "refreshed": False,
        "actions": [],
    }
    board_frame = SimpleNamespace(page=Page.BOARD, stage="1-1", board_advance=Label("出战", (1818, 750)))

    def fake_open_shop(f):
        offers = (
            (Offer("桂乃芬", 1, (473, 194), 0, front=True, back=False),)
            if state["refreshed"]
            else (Offer("白露", 2, (473, 194), 0, front=False, back=True),)
        )
        return SimpleNamespace(
            page=Page.SHOP, stage="1-1", gold=state["board"].gold, offers=offers, shop_refresh_price=2,
        )

    def fake_refresh(sf, price, refreshes, stage):
        state["actions"].append(("refresh", price))
        state["refreshed"] = True
        state["board"] = replace(state["board"], gold=state["board"].gold - price)
        return SimpleNamespace(
            page=Page.SHOP, stage="1-1", gold=state["board"].gold,
            offers=(Offer("桂乃芬", 1, (473, 194), 0, front=True, back=False),), shop_refresh_price=2,
        ), True

    def fake_sell(f, slot, *, identified=False):
        price = opening_sell_price(slot)
        state["actions"].append(("sell", slot.unit.name, price))
        new_slots = tuple(
            replace(s, occupied=False, unit=None) if (s.zone, s.index) == (slot.zone, slot.index) else s
            for s in state["board"].slots
        )
        state["board"] = replace(state["board"], gold=state["board"].gold + price, slots=new_slots)
        return board_frame, True

    def fake_buy(f, b, offer):
        state["actions"].append(("buy", offer.name, offer.cost))
        new_slots = list(state["board"].slots)
        empty_idx = next(i for i, s in enumerate(new_slots) if s.zone == "bench" and not s.occupied)
        new_slots[empty_idx] = replace(
            new_slots[empty_idx], occupied=True, unit=_u(offer.name, front=True, back=False, cost=offer.cost),
        )
        state["board"] = replace(state["board"], gold=state["board"].gold - offer.cost, slots=tuple(new_slots))
        return board_frame, True

    def fake_move(f, b, src, dst):
        state["actions"].append(("move", src.unit.name, dst.zone))
        new_slots = [
            replace(s, occupied=False, unit=None) if (s.zone, s.index) == (src.zone, src.index)
            else replace(s, occupied=True, unit=src.unit) if (s.zone, s.index) == (dst.zone, dst.index)
            else s
            for s in state["board"].slots
        ]
        used = sum(1 for s in new_slots if s.zone != "bench" and s.occupied)
        state["board"] = replace(state["board"], used=used, slots=tuple(new_slots))
        return board_frame

    monkeypatch.setattr(cw, "_read_board", lambda f: (board_frame, state["board"]))
    monkeypatch.setattr(cw, "_open_shop", fake_open_shop)
    monkeypatch.setattr(cw, "_settle_shop", lambda f: f)
    monkeypatch.setattr(cw, "_close_shop", lambda f: board_frame)
    monkeypatch.setattr(cw, "_refresh_shop", fake_refresh)
    monkeypatch.setattr(cw, "_sell_reserve", fake_sell)
    monkeypatch.setattr(cw, "_buy_opening_front_offer", fake_buy)
    monkeypatch.setattr(cw, "_move", fake_move)
    monkeypatch.setattr(cw, "_advance_board", lambda f, fight: SimpleNamespace(page=Page.CONFIRM_FIGHT, stage="1-1"))

    res = cw._prepare_opening_interest(board_frame)
    assert res.page == Page.CONFIRM_FIGHT
    assert state["actions"] == [
        ("sell", "刻律德菈", 1),
        ("refresh", 2),
        ("sell", "白露", 2),
        ("buy", "桂乃芬", 1),
        ("move", "桂乃芬", "front"),
    ]


def test_dev_logger_writes_jsonl_text_and_images_and_stops_at_target_stage(tmp_path, monkeypatch):
    import json
    from PIL import Image
    from tasks.weekly import currency_wars_devlog as devlog
    from tasks.weekly.currency_wars import CurrencyWarsDevStop

    # 1. 关闭状态零写盘
    disabled = devlog.CurrencyWarsDevLogger(enabled=False, log_dir=tmp_path)
    disabled.emit("match_start", summary="should_not_write")
    assert list(tmp_path.iterdir()) == []

    # 2. 开启状态写入 .jsonl + .log + 可选 PNG，并输出完整的开局吃息分析与节点差值
    mock_log = MagicMock()
    dl = devlog.CurrencyWarsDevLogger(enabled=True, save_images=True, logger=mock_log, log_dir=tmp_path)
    b1 = _make_board(
        stage="1-1",
        gold=8,
        bench_units=(
            _u("大黑塔", front=True, back=False, cost=2),
            _u("桂乃芬", front=True, back=False, cost=1),
            _u("佩佩", front=False, back=True, cost=2),
        ),
    )
    img = Image.new("RGB", (64, 36), (12, 34, 56))
    dl.track_stage_transition("1-1", gold=8, hp=100, board=b1, image=img)
    analysis = devlog.analyze_opening_board(b1)
    assert analysis["planned_sales"] == [{"zone": "bench", "idx": 0, "name": "大黑塔", "price": 2}]
    assert analysis["unsellable"] == [{"zone": "bench", "idx": 2, "name": "佩佩", "reason": "special"}]
    assert analysis["expected_gold_after"] == 10 and analysis["expected_tier_after"] == 1
    dl.mark_stage_exit("1-1", gold=10, hp=100)
    dl.track_stage_transition("1-2", gold=16, hp=100)

    records = [json.loads(ln) for ln in dl.jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 2
    assert records[0]["event"] == "stage_enter" and records[0]["image"].startswith("images/")
    assert (tmp_path / records[0]["image"]).is_file()
    assert records[1]["delta"]["from_stage"] == "1-1"
    assert records[1]["delta"]["gold_delta"] == 6
    assert records[1]["delta"]["hp_delta"] == 0
    assert "[1-2]" in dl.text_path.read_text(encoding="utf-8")

    # 3. 定点停机：到达 MARCH7TH_CW_STOP_STAGE=1-3 时抛出 CurrencyWarsDevStop 且记录完整选项
    cw = CurrencyWars()
    cw.devlog = dl
    cw.dev_stop_stage = "1-3"
    choice_frame = SimpleNamespace(
        page=Page.CHOICE,
        stage="1-3",
        choice="投资策略",
        image=img,
        investment_titles=lambda: ("利息上调", "红钻", "梦境转"),
    )
    with pytest.raises(CurrencyWarsDevStop):
        cw._play_step(choice_frame)

    last_rec = json.loads(dl.jsonl_path.read_text(encoding="utf-8").splitlines()[-1])
    assert last_rec["event"] == "dev_stop_stage"
    assert last_rec["stage"] == "1-3"
    assert last_rec["options"] == ["利息上调", "红钻", "梦境转"]

    # 4. 开启退局模式 (MARCH7TH_CW_STOP_ABANDON=1)：
    # 4a) 1-3 BOARD 读盘期间若滑入 CHOICE 投资弹窗，不提前停机，先交回主循环处理选择；
    # 4b) 1-3 CHOICE 页先处理选择，落回稳定 BOARD 页后再执行退局结算。
    cw2 = CurrencyWars()
    cw2.devlog = dl
    cw2.dev_stop_stage = "1-3"
    cw2.dev_stop_abandon = True

    board_1_3 = _make_board(stage="1-3", gold=28, field_units=(("front", _u("那刻夏", front=True, cost=1)),))
    board_frame_1_3 = SimpleNamespace(page=Page.BOARD, stage="1-3", capacity=(1, 4), image=img)
    monkeypatch.setattr(cw2, "_read_board", lambda f: (choice_frame, None))
    interrupted = cw2._play_step(board_frame_1_3)
    assert interrupted.page == Page.CHOICE

    called = []
    monkeypatch.setattr(cw2, "_choose", lambda f: (called.append("choose"), SimpleNamespace(page=Page.BOARD, stage="1-3", capacity=(1, 4)))[1])
    ret = cw2._play_step(choice_frame)
    assert called == ["choose"] and ret.page == Page.BOARD

    monkeypatch.setattr(cw2, "_read_board", lambda f: (board_frame_1_3, board_1_3))
    restart_calls = []

    def fake_restart(f, *, can_exit, start_new=True, **kw):
        restart_calls.append((f.stage, start_new, can_exit(f)))
        return SimpleNamespace(page=Page.MODES, stage=None, image=img), True

    monkeypatch.setattr(cw2, "_restart_match", fake_restart)
    with pytest.raises(CurrencyWarsDevStop):
        cw2._play_step(board_frame_1_3)

    assert restart_calls == [("1-3", False, True)]
    end_rec = json.loads(dl.jsonl_path.read_text(encoding="utf-8").splitlines()[-1])
    assert end_rec["event"] == "dev_stop_abandoned"
    assert end_rec["abandoned"] is True
    assert end_rec["final_page"] == Page.MODES.value

    # 5. 1-3 刚进场时「等级提升」遮挡 capacity 也不应落入兜底出战，应等待稳定后在 1-3 退局
    cw3 = CurrencyWars()
    cw3.devlog = dl
    cw3.dev_stop_stage = "1-3"
    cw3.dev_stop_abandon = True
    unsettled_1_3 = SimpleNamespace(page=Page.BOARD, stage="1-3", capacity=None, image=img)
    monkeypatch.setattr(cw3, "_wait", lambda pred, sec: board_frame_1_3 if pred(board_frame_1_3) else None)
    monkeypatch.setattr(cw3, "_read_board", lambda f: (board_frame_1_3, board_1_3))
    monkeypatch.setattr(cw3, "_advance_existing_team", lambda: (_ for _ in ()).throw(AssertionError("不应触发兜底出战")))
    restart_calls_3 = []
    monkeypatch.setattr(
        cw3, "_restart_match",
        lambda f, *, can_exit, start_new=True, **kw: (
            restart_calls_3.append((f.stage, start_new, can_exit(f))),
            (SimpleNamespace(page=Page.MODES, stage=None, image=img), True),
        )[1],
    )
    with pytest.raises(CurrencyWarsDevStop):
        cw3._play(unsettled_1_3, resume_current=True)
    assert restart_calls_3 == [("1-3", False, True)]


def test_sell_reserve_equipped_slot_threshold_28(monkeypatch):
    """空装备格标准差在 24~27.9 区间（如真珠详情页高对比底纹）应正常放行出售；>=28 仍拒售。"""
    import numpy as np
    from tasks.weekly import currency_wars_devlog as devlog

    cw = CurrencyWars()
    cw.mode = "normal"
    cw.devlog = devlog.CurrencyWarsDevLogger(enabled=False)
    slot = Slot("back", 1, (747, 667), True, unit=_u("真珠", front=False, back=True, cost=1))
    before = SimpleNamespace(
        page=Page.BOARD,
        stage="1-2",
        gold=19,
        capacity=(2, 3),
        slot_mark=lambda pt: np.zeros((12, 12, 3), dtype=np.uint8),
    )

    def make_patch(target_std):
        # 构造二维 RGB 块，通道标准差精确等于 target_std
        arr = np.zeros((54, 52, 3), dtype=np.uint8)
        arr[:27, :, :] = int(round(target_std * 2))
        return arr

    def make_detail(slot_std):
        return SimpleNamespace(
            page=Page.DETAIL,
            stage="1-2",
            preparation_banner=False,
            shop_open=False,
            employee_deployment_locked=lambda: False,
            employee_name=lambda local=False: "真珠",
            equipped_slots=lambda: (make_patch(10), make_patch(slot_std), make_patch(10)),
            find=lambda *t, area=None, contains=False: SimpleNamespace(point=(1772, 916)) if "出售" in t else None,
        )

    after = SimpleNamespace(
        page=Page.BOARD,
        stage="1-2",
        gold=20,
        shop_open=False,
        slot_occupied=lambda pt: False,
    )

    # 1. std=25 (<28)：应进入 _action 正常出售成功
    detail_25 = make_detail(25)
    monkeypatch.setattr(cw, "_open_detail", lambda *a, **kw: detail_25)
    action_called = []

    def fake_action(frame, locate, send, adv, msg, **kw):
        pt = locate(frame)
        assert pt == ((1772, 916),)
        action_called.append(pt)
        cw.reserve_sales[("1-2", slot.point)] = "attempt"
        return after

    monkeypatch.setattr(cw, "_action", fake_action)
    res_frame, sold = cw._sell_reserve(before, slot, identified=True)
    assert sold is True and res_frame is after and len(action_called) == 1

    # 2. std=30 (>=28)：真戴装备，必须拒售并关闭详情
    detail_30 = make_detail(30)
    monkeypatch.setattr(cw, "_open_detail", lambda *a, **kw: detail_30)
    closed = []
    monkeypatch.setattr(cw, "_close_detail", lambda f: (closed.append(True), before)[1])
    res_frame2, sold2 = cw._sell_reserve(before, slot, identified=True)
    assert sold2 is False and closed == [True]




