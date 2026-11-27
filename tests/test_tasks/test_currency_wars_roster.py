import pytest
from PIL import Image

from tasks.weekly.currency_wars_roster import (
    S2_EMPLOYEE_COSTS,
    S2_EQUIPMENT_NAMES,
    match_employee_name,
    match_equipment_name,
    resolve_employee_name,
    resolve_equipment_name,
)
from tasks.weekly.currency_wars_ui import Frame, Label


def test_roster_covers_all_61_s2_employees_and_equipment():
    assert len(S2_EMPLOYEE_COSTS) >= 61
    assert len(S2_EQUIPMENT_NAMES) >= 206
    for name in S2_EMPLOYEE_COSTS:
        res = match_employee_name(name)
        assert res.name == name
        assert res.status == "exact"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("白路", "白露"),
        ("白日露", "白露"),
        ("日露", "白露"),
        ("月七", "三月七"),
        ("万故", "万敌"),
        ("万散", "万敌"),
        ("飞腎", "飞霄"),
        ("K霄", "飞霄"),
        ("知更乌", "知更鸟"),
        ("知美鸟", "知更鸟"),
        ("那刻复", "那刻夏"),
        ("邢刻夏", "那刻夏"),
        ("卡美卡", "卡芙卡"),
        ("皇期日", "星期日"),
        ("托帕&账赈", "托帕&账账"),
        ("干冶·刃", "千冶·刃"),
        ("知更鸟•晴歌", "知更鸟·晴歌"),
        ("砂金•戏浪", "砂金·戏浪"),
        ("星神*阿哈", "星神★阿哈"),
        ("星神大阿哈", "星神★阿哈"),
        ("星神女阿哈", "星神★阿哈"),
        ("刻律德", "刻律德菈"),
        ("知更鸟晴歌", "知更鸟·晴歌"),
        ("光", "爻光"),
    ],
)
def test_employee_real_world_ocr_misreads_are_rescued(raw, expected):
    assert resolve_employee_name(raw) == expected


def test_two_char_position_aware_separates_hanabi_and_huohua():
    assert resolve_employee_name("花X") == "花火"
    assert resolve_employee_name("X火") == "花火"
    assert resolve_employee_name("火X") == "火花"
    assert resolve_employee_name("X花") == "火花"


def test_ambiguous_bai_requires_cost_to_disambiguate():
    # 白厄(5费) 与 白露(2费) 共享第一位「白」，无费用时必须拒判
    amb = match_employee_name("白X")
    assert amb.name is None
    assert amb.status == "ambiguous"
    assert amb.candidates == ("白厄", "白露")

    assert resolve_employee_name("白X", cost=2) == "白露"
    assert resolve_employee_name("白X", cost=5) == "白厄"
    assert resolve_employee_name("白X", cost=1, strict_unknown=True) is None


def test_single_char_truncation_respects_uniqueness_cost_and_noise_filter():
    # 「光」在全部 61 人中唯一属于 3 费「爻光」
    assert resolve_employee_name("光", cost=3) == "爻光"
    assert resolve_employee_name("光", cost=1) is None

    # 「露」同时出现在 白露(2费) 与 希露瓦(4费)：无费用拒判，带费用 2 唯一确定白露
    assert match_employee_name("露").status == "ambiguous"
    assert resolve_employee_name("露", cost=2) == "白露"

    # 常见噪声单字与 UI 停用词绝不误纠成角色
    for noise in ("白", "日", "星", "火", "风", "品", "山", "备战阶段", "试用", "输出", "辅助", "刷新"):
        assert resolve_employee_name(noise) is None


def test_unknown_future_character_falls_back_gracefully():
    res = match_employee_name("未来新角色")
    assert res.name == "未来新角色"
    assert res.status == "passthrough"
    assert resolve_employee_name("未来新角色", strict_unknown=True) is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("反重力皮靴•特权", "反重力皮靴·特权"),
        ("火力风爆潮", "火力风暴潮"),
        ("反螺旋舞部", "反螺旋舞步"),
        ("梦境交织星微", "梦境交织星徽"),
        ("生俞之花", "生命之花"),
        ("数据拷员仪LV.1", "数据拷贝仪LV.1"),
        ("火力风暴", "火力风暴潮"),
    ],
)
def test_equipment_safe_fuzzy_corrections(raw, expected):
    assert resolve_equipment_name(raw) == expected


def test_equipment_blocks_near_twin_and_variant_collisions():
    # 生命之花 vs 生命之环 在差异位碰撞 -> 必须拒判
    assert match_equipment_name("生命之X").status == "ambiguous"
    assert resolve_equipment_name("生命之X") is None

    # 2 字装备 红钻 vs 蓝钻 不允许单字纠偏
    assert resolve_equipment_name("绿钻", strict_unknown=True) is None

    # LV.1/2/3 数字位不允许纠偏
    assert resolve_equipment_name("数据拷贝仪LV.4", strict_unknown=True) is None

    # 基础名精确命中，不会被错误改写成 + 或 极· 变体
    assert resolve_equipment_name("反重力皮靴") == "反重力皮靴"
    assert resolve_equipment_name("圣杯") == "圣杯"


def test_frame_offers_and_employee_name_use_closed_set_correction():
    blank = Image.new("RGB", (1920, 1080), (0, 0, 0))
    shop_frame = Frame(
        blank,
        (
            # 第 1 列：白路2 -> 白露 (2费)
            Label("白路", (410, 305), 0.9),
            Label("2", (590, 305), 0.9),
            # 第 2 列：光3 -> 爻光 (3费)
            Label("光3", (700, 305), 0.9),
            # 第 3 列：万故2 -> 万敌 (2费)
            Label("万故2", (970, 305), 0.9),
            # 详情页：知更乌 -> 知更鸟
            Label("前台", (1550, 280), 0.99),
            Label("知更乌", (1560, 240), 0.9),
        ),
    )
    offers = {o.column: (o.name, o.cost) for o in shop_frame.offers}
    assert offers[0] == ("白露", 2)
    assert offers[1] == ("爻光", 3)
    assert offers[2] == ("万敌", 2)
    assert shop_frame.employee_name() == "知更鸟"

    item_frame = Frame(
        blank,
        (
            Label("梦境交织星微", (500, 320), 0.9),
            Label("查看详情", (500, 380), 0.99),
        ),
    )
    assert [c.text for c in item_frame.item_cards()] == ["梦境交织星徽"]


def test_player_nickname_with_middle_digits_and_hsv_five_tier_cost_bar():
    # 开拓者自定义昵称中间含数字（如 O 被 OCR 误读成 0 的 SHET0U777）应正常通过
    assert resolve_employee_name("SHET0U777") == "SHET0U777"
    assert resolve_employee_name("12345") is None

    # 验证 1~5 费底栏颜色（兼容旧版 PC RGB 与云游戏实测 RGB）均能精准识别
    color_cases = [
        ((128, 131, 146), 1),
        ((140, 142, 153), 1),
        ((52, 139, 119), 2),
        ((90, 140, 128), 2),
        ((90, 107, 220), 3),
        ((118, 130, 211), 3),
        ((153, 128, 232), 4),
        ((198, 174, 117), 5),
        ((20, 20, 20), None),
        ((255, 255, 255), None),
    ]
    for rgb, expected in color_cases:
        img = Image.new("RGB", (1920, 1080), rgb)
        assert Frame(img, ()).offer_border_cost(367) == expected


def _make_textured_card(seed: int) -> "np.ndarray":
    import numpy as np

    rng = np.random.default_rng(seed)
    base = rng.integers(30, 225, size=(107, 201, 3), dtype=np.uint8)
    # 叠加大块色块结构，确保缩放至 (78, 45) 后依然保持高对比度和独特性
    for _ in range(8):
        y1, x1 = int(rng.integers(10, 70)), int(rng.integers(10, 130))
        y2, x2 = min(100, y1 + int(rng.integers(18, 36))), min(168, x1 + int(rng.integers(24, 50)))
        base[y1:y2, x1:x2] = rng.integers(0, 255, size=(3,), dtype=np.uint8)
    return base


def test_aha_alias_stopword_typo_and_slide_in_row_filter():
    # 星神★阿哈多重符号误读（如 Vision 的「星椰士阿哈」）在合法费阶下应被纠偏，非法费阶拦截
    assert resolve_employee_name("星椰士阿哈", cost=4) == "星神★阿哈"
    assert resolve_employee_name("星椰士阿哈", cost=1) is None
    # 实局详情页高频双字形近误读别名（带费用校验）
    assert resolve_employee_name("利律德药") == "刻律德菈"
    assert resolve_employee_name("利律德药", cost=1) == "刻律德菈"
    assert resolve_employee_name("利律德药", cost=5) is None
    assert resolve_employee_name("铂夏鸟") == "知更鸟"
    assert resolve_employee_name("铂夏鸟", cost=2) == "知更鸟"
    assert resolve_employee_name("铂夏鸟", cost=5) is None

    # 4 字及以上 UI 停用词的单字形近误读（如 奖励预览 -> 笑励预览）应被拦截，不影响真实 4 字角色
    assert resolve_employee_name("笑励预览") is None
    assert resolve_employee_name("刻律德菈") == "刻律德菈"

    # 商店滑入动画期间，上方羁绊标签（y=283）与底部角色名（y=318）同时落在 SHOP_ROW，必须只保留底部行
    blank = Image.new("RGB", (1920, 1080), (0, 0, 0))
    slide_frame = Frame(
        blank,
        (
            Label("星间旅人", (466, 283), 0.99),
            Label("波提欧", (440, 318), 0.99),
            Label("1", (585, 318), 0.99),
            Label("开拓银轨", (750, 284), 0.99),
            Label("月七", (715, 319), 0.99),
            Label("1", (855, 319), 0.99),
        ),
    )
    offers = {o.column: (o.name, o.cost) for o in slide_frame.offers}
    assert offers[0] == ("波提欧", 1)
    assert offers[1] == ("三月七", 1)
    assert slide_frame.shop_column_name(0) == "波提欧"


def test_shop_portrait_cache_consensus_persistence_and_lazy_fallback(tmp_path):
    import numpy as np
    from tasks.weekly.currency_wars_portraits import SHOP_PORTRAIT_CACHE, ShopPortraitCache

    cache = ShopPortraitCache()
    card_aha = _make_textured_card(101)
    card_aha_anim = _make_textured_card(999)  # 模拟滑入动画被污染的第一帧
    card_hanya = _make_textured_card(202)
    card_unknown = _make_textured_card(303)

    # 1. 动画污染帧不会污染模板库，随后连续两帧稳定卡面才晋升确认
    assert cache.observe("星神★阿哈", card_aha_anim) is False
    assert "星神★阿哈" not in cache.confirmed_names
    assert cache.observe("星神★阿哈", card_aha) is False  # 与动画帧不一致 -> 覆盖 pending
    assert cache.observe("星神★阿哈", card_aha) is True   # 连续两帧一致 -> 晋升 confirmed
    assert "星神★阿哈" in cache.confirmed_names

    assert cache.observe("寒鸦", card_hanya) is False
    assert cache.observe("寒鸦", card_hanya) is True

    # 2. 同费阶匹配精准命中，未知卡面（如玩家自定义开拓者）因低于阈值严格拒绝
    hit = cache.match(card_aha, cost=4)
    assert hit is not None and hit[0] == "星神★阿哈" and hit[1] >= 0.95
    assert cache.match(card_aha, cost=1) is None  # 费用过滤生效
    assert cache.match(card_unknown, cost=4) is None

    # 3. .npz 持久化往返
    npz_path = tmp_path / "portraits.npz"
    assert cache.save_file(npz_path) is True
    assert cache.save_file(npz_path) is False  # 未变更时不重复写盘
    reloaded = ShopPortraitCache()
    assert reloaded.load_file(npz_path) == 2
    assert reloaded.confirmed_names == frozenset(("星神★阿哈", "寒鸦"))

    # 4. 集成到 Frame.offers：OCR 整框漏检时自动靠 HSV 底栏颜色 + 肖像兜底救回；未知开拓者保留昵称
    SHOP_PORTRAIT_CACHE.reset()
    try:
        assert SHOP_PORTRAIT_CACHE.observe("星神★阿哈", card_aha) is False
        assert SHOP_PORTRAIT_CACHE.observe("星神★阿哈", card_aha) is True

        canvas = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # col=2 (x = 367 + 269*2 = 905): 放置 4 费紫色底栏 + 阿哈卡面，不给任何 OCR 文字
        x2 = 367 + 269 * 2
        canvas[78:185, x2 + 20:x2 + 221] = card_aha
        canvas[283:335, x2:x2 + 242] = (153, 128, 232)  # 4 费紫色
        # col=1 (x = 367 + 269 = 636): 放置未知开拓者卡面 + 3 费蓝色底栏 + 昵称 SHETOU777
        x1 = 367 + 269
        canvas[78:185, x1 + 20:x1 + 221] = card_unknown
        canvas[283:335, x1:x1 + 242] = (118, 130, 211)  # 3 费蓝色

        frame = Frame(
            Image.fromarray(canvas, "RGB"),
            (Label("SHETOU777", (x1 + 80, 305), 0.99),),
        )
        offers = {o.column: (o.name, o.cost) for o in frame.offers}
        assert offers[2] == ("星神★阿哈", 4)
        assert offers[1] == ("SHETOU777", 3)
    finally:
        SHOP_PORTRAIT_CACHE.reset()


