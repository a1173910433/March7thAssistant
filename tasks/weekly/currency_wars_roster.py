"""货币战争 S2「入画奇航」全量角色与装备闭集校验与唯一纠偏。"""

from dataclasses import dataclass
import re


EMPLOYEE_NAME_PATTERN = r"(?:[\u3400-\u9fffA-Za-z&＆·.★☆][\u3400-\u9fffA-Za-z0-9&＆·.★☆_]{1,17}|刃)(?:\d{1,3})?"

# 数据源自 BWIKI 货币战争 S2「入画奇航」全量 61 名员工及费用。
S2_EMPLOYEE_COSTS: dict[str, tuple[int, ...]] = {
    '星神★阿哈': (4, 5, 7),
    '帕姆王': (5,),
    '克拉拉': (5,),
    '雪衣': (5,),
    '不死途': (5,),
    '丹恒·腾荒': (5,),
    '卡芙卡': (5,),
    '白厄': (5,),
    '翡翠': (5,),
    '丹恒·饮月': (5,),
    '阿格莱雅': (5,),
    '希露瓦': (4,),
    '寒鸦': (4,),
    '砂金·戏浪': (4,),
    '千冶·刃': (4,),
    '姬子·启行': (4,),
    '砂金': (4,),
    '黄泉': (4,),
    '刃': (4,),
    '缇宝': (4,),
    '昔涟': (4,),
    '藿藿': (4,),
    '风堇': (4,),
    '开拓者·欢愉': (3,),
    '银狼LV.999': (3,),
    '爻光': (3,),
    '大丽花': (3,),
    '罗刹': (3,),
    '遐蝶': (3,),
    '符玄': (3,),
    '乱破': (3,),
    '镜流': (3,),
    '椒丘': (3,),
    '飞霄': (3,),
    '赛飞儿': (3,),
    '白露': (2,),
    '知更鸟·晴歌': (2,),
    '绯英': (2,),
    '大黑塔': (2,),
    '花火': (2,),
    '流萤': (2,),
    '海瑟音': (2,),
    '万敌': (2,),
    '知更鸟': (2,),
    '星期日': (2,),
    '云璃': (2,),
    '娜塔莎': (2,),
    '真珠': (1,),
    '三月七·巡猎': (1,),
    '三月七': (1,),
    '桂乃芬': (1,),
    '火花': (1,),
    '景元': (1,),
    '忘归人': (1,),
    '长夜月': (1,),
    '黑天鹅': (1,),
    '灵砂': (1,),
    '那刻夏': (1,),
    '瓦尔特': (1,),
    '波提欧': (1,),
    '托帕&账账': (1,),
    '刻律德菈': (1,),
}

# 特殊伙伴/召唤对象（非商店常驻，但可能出现在棋盘/详情中）。
S2_SPECIAL_PARTNERS: frozenset[str] = frozenset(("佩佩", "姵姵", "叽米"))
KNOWN_EMPLOYEES: frozenset[str] = frozenset(S2_EMPLOYEE_COSTS) | S2_SPECIAL_PARTNERS

# 明确的 UI 按钮/标签停用词，防止在限定名字框内把误入的界面词纠偏成角色名。
EMPLOYEE_STOPWORDS: frozenset[str] = frozenset((
    "备战阶段", "战斗阶段", "试用", "试用角色", "装备追踪中", "角色详情",
    "前台", "后台", "前后台", "前台区域", "后台区域", "品前台区域", "品后台区域", "吕后台区域", "号前台区域", "号后台区域", "日后台区域",
    "输出", "辅助", "治疗", "守护", "护盾", "击破", "连击", "能量", "召唤", "追击", "反击", "群攻", "欢愉",
    "刷新", "免费刷新", "出售", "商店", "详情", "查看详情", "购买经验", "收起", "出战", "确认", "确定",
    "点击空白处继续", "候选角色", "强化模组", "奖励预览",
))

# 易在界面图标或杂词中独立出现的单字，不做无费用单字截断猜测。
NOISE_SINGLE_CHARS: frozenset[str] = frozenset((
    "白", "日", "星", "火", "风", "大", "小", "长", "不", "死", "千", "万", "云",
    "黑", "银", "金", "雪", "流", "花", "前", "后", "区", "台", "品", "吕", "回",
    "山", "囚", "田", "输", "出", "辅", "助", "刷", "新", "商", "店", "试", "用",
    "战", "斗", "阶", "段", "买", "卖", "级", "费", "元", "王", "飞", "鸟", "人",
))

# 数据源自 BWIKI 货币战争装备一览 + S2 实局星徽/补给装备全集。
S2_EQUIPMENT_NAMES: frozenset[str] = frozenset((
    '专家邀请函', '云上五骁星徽', '仙舟星徽', '仙舟舰队星徽', '以太钻头',
    '以牙还牙甲', '以牙还牙甲·特权', '信心注入器', '信心注入器·特权', '光能电池',
    '光能盾牌', '光能盾牌·特权', '光速螺旋桨', '光速螺旋桨·特权', '冶金炉',
    '冷笑话引擎', '冷笑话引擎·特权', '减益星徽', '击云掣电', '击破星徽',
    '分裂·圣杯', '分身墨镜', '分身墨镜Max', '列车同行星徽', '动能激发剑',
    '动能激发剑·特权', '千星商会星徽', '千星特权卡', '反击星徽', '反卫星狙击枪',
    '反卫星狙击枪·特权', '反螺旋舞步', '反重力皮靴', '反重力皮靴·特权', '召唤星徽',
    '员工投影仪', '命运圣杯星徽', '和平手枪', '圣杯', '坍缩奇点',
    '垃圾袋', '夜之半神星徽', '天地乖离开辟之星', '天基轨道炮', '天基轨道炮·特权',
    '奇兽花园星徽', '奇巧零食（装备）', '奇美拉投影仪', '好运令牌', '完美投影仪',
    '宝石剑泽尔里奇', '实习生投影仪', '少女乐队星徽', '巡海游侠星徽', '干将莫邪',
    '幸运星', '幻月·主角光环', '幻月游戏卡带', '幻月游戏卡带+', '幻月游戏星徽',
    '开拓·员工投影仪', '开拓·完美投影仪', '开拓·实习生投影仪', '开拓的鸣笛', '开拓银轨星徽',
    '很硬的甲', '很硬的甲·特权', '战场进化手册', '战场进化手册·特权', '战技点奖券',
    '战技点星徽', '扑满病毒', '扑满病毒+', '扑满病毒Max', '扑满病毒Pro',
    '折叠小刀', '护盾星徽', '拆装扳手', '持续伤害星徽', '掩体生成枪',
    '掩体生成枪·特权', '改件·反重力皮靴', '改件·天基轨道炮', '改件·碎星斩舰刀', '救世烩面',
    '数据拷贝仪', '数据拷贝仪LV.1', '数据拷贝仪LV.2', '数据拷贝仪LV.3', '数据拷贝仪Max',
    '数据拷贝仪Pro', '斩首行动', '斩首行动·特权', '明星苏乐达', '星核猎手卡带',
    '星核猎手卡带+', '星核猎手卡带Max', '星核猎手星徽', '星狩誓言星徽', '星航履',
    '星间旅人星徽', '昼之半神星徽', '机心巧匠星徽', '杀红眼', '杀红眼·特权',
    '极·天地乖离开辟之星', '极·宝石剑泽尔里奇', '极·干将莫邪', '极·白昼·光速螺旋桨', '极·白昼·斩首行动',
    '极·白昼·武器大师', '极·阿瓦隆', '梦境交织星徽', '欢愉卡带', '欢愉卡带+',
    '欢愉卡带Max', '欢愉星徽', '欢聚套餐', '步步生花', '步步生花·特权',
    '武器大师', '武器大师·特权', '永动机', '永动机·特权', '治疗星徽',
    '流星飞翼', '流星飞翼·特权', '火力风暴潮', '火力风暴潮·特权', '炫酷墨镜LV.1',
    '炫酷墨镜LV.2', '炫酷墨镜LV.3', '热血沸腾拳', '热血沸腾拳·特权', '燃血星徽',
    '物质分解液', '物质分解液·特权', '特权武装箱', '特权赋予卡', '狼狩星徽',
    '生命之环', '生命之环·特权', '生命之花', '电光履', '电光履·特权',
    '电磁弹射器', '电磁弹射器·特权', '病毒防火墙', '病毒防火墙LV.1', '病毒防火墙LV.2',
    '病毒防火墙LV.3', '病毒防火墙Max', '痛觉阻断芯片', '痛觉阻断芯片·特权', '白昼·光速螺旋桨',
    '白昼·斩首行动', '白昼·武器大师', '盛会之星星徽', '破解芯片', '破解芯片LV.1',
    '破解芯片LV.2', '破解芯片LV.3', '碎星斩舰刀', '碎星斩舰刀·特权', '穿刺死棘之枪',
    '简易武装箱', '管理员手⬛？！', '管理员手套ProMax', '精密拆装扳手', '红烧狮子头',
    '红钻', '绝对热量', '绝对热量·特权', '罪孽王冠', '群攻星徽',
    '翻飞之币（装备）', '胜利之旗', '胜利之旗·特权', '能量星徽', '自适应外骨骼',
    '自适应外骨骼·特权', '蓄能帆', '蓄能帆·特权', '蓝钻', '虫洞掘进钻头',
    '虫洞掘进钻头·特权', '蝶豆糕', '行星钻地弹', '行星钻地弹·特权', '诅咒·圣杯',
    '诅咒·天地乖离开辟之星', '诅咒·宝石剑泽尔里奇', '诅咒·干将莫邪', '诅咒·阿瓦隆', '贝洛伯格星徽',
    '财富', '财富宝钻', '超载能源模块', '轮滑鞋', '进化改装模块',
    '进阶武装箱', '连击星徽', '迷境烤红薯', '追击星徽', '追逐星辰',
    '追逐星辰·特权', '量产型装甲', '量子同频星徽', '金垃圾袋', '银河学者星徽',
    '闪光手榴弹', '闪光手榴弹·特权', '阿哈·冶金炉', '阿哈·拆装扳手', '阿哈·特权赋予卡',
    '阿瓦隆', '随便骰子', '随便骰子·特权', '领航旗帜', '高周波电锯',
    '高周波电锯·特权', '黄金大饭店星徽',
))

_AHA_ALIAS_RE = re.compile(r"^星.{1,2}阿哈$")
# 已在实局中反复验证的高确定性形近误读别名（尤其用于白路这类与白厄共享前缀的情况）。
KNOWN_EMPLOYEE_ALIASES: dict[str, str] = {
    "白路": "白露",
    "白日露": "白露",
    "交光": "爻光",
    "昔连": "昔涟",
    "刻律德拉": "刻律德菈",
    "利律德药": "刻律德菈",
    "铂夏鸟": "知更鸟",
    "干冶·刃": "千冶·刃",
}

_LONG_STOPWORDS: tuple[str, ...] = tuple(w for w in EMPLOYEE_STOPWORDS if len(w) >= 4)


def _is_employee_stopword(text: str) -> bool:
    if text in EMPLOYEE_STOPWORDS:
        return True
    if len(text) >= 4 and text not in KNOWN_EMPLOYEES:
        return any(len(sw) == len(text) and _hamming_distance(text, sw) <= 1 for sw in _LONG_STOPWORDS)
    return False


@dataclass(frozen=True)
class MatchResult:
    name: str | None
    status: str  # exact | alias | fuzzy_hamming1 | fuzzy_del1 | fuzzy_single | ambiguous | invalid | passthrough | unknown
    candidates: tuple[str, ...] = ()


def normalize_roster_text(text: str | None) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"[\s「」『』【】]", "", str(text))
    return cleaned.replace("•", "·").replace("・", "·").replace("＆", "&")


def _hamming_distance(a: str, b: str) -> int:
    return sum(ch1 != ch2 for ch1, ch2 in zip(a, b))


def _is_subsequence(short: str, full: str) -> bool:
    it = iter(full)
    return all(ch in it for ch in short)


def _cost_matches(candidate: str, cost: int | None) -> bool:
    if cost is None:
        return True
    allowed = S2_EMPLOYEE_COSTS.get(candidate)
    if not allowed:
        return False
    return cost in allowed


def match_employee_name(
    raw: str | None,
    *,
    cost: int | None = None,
    allow_truncated: bool = True,
    strict_unknown: bool = False,
) -> MatchResult:
    """在 S2 61 角色闭集中做严格唯一纠偏：
    - L1: 精确命中（含星神★阿哈符号变体）
    - L2: 同长度汉明距离 = 1 且全集唯一（提供 cost 时联动费用校验）
    - L3: 缺 1 字截断且唯一命中（单字截断需避开常见噪声字）
    - 存在多个候选时严格判为 ambiguous 返回 None，宁拒不误猜。
    """
    text = normalize_roster_text(raw)
    if not text or _is_employee_stopword(text):
        return MatchResult(None, "invalid")
    if text in KNOWN_EMPLOYEES:
        return MatchResult(text, "exact", (text,))
    if text in KNOWN_EMPLOYEE_ALIASES:
        aliased = KNOWN_EMPLOYEE_ALIASES[text]
        if _cost_matches(aliased, cost):
            return MatchResult(aliased, "alias", (aliased,))
        return MatchResult(None, "invalid")
    if _AHA_ALIAS_RE.fullmatch(text):
        if _cost_matches("星神★阿哈", cost):
            return MatchResult("星神★阿哈", "alias", ("星神★阿哈",))
        return MatchResult(None, "invalid")

    # L2: 同长度单字纠偏（如 白路->白露, 万故->万敌, 飞腎->飞霄, 知更乌->知更鸟, 那刻复->那刻夏）
    if len(text) >= 2:
        h1 = [c for c in S2_EMPLOYEE_COSTS if len(c) == len(text) and _hamming_distance(text, c) == 1]
        if cost is not None:
            h1 = [c for c in h1 if _cost_matches(c, cost)]
        if len(h1) == 1:
            return MatchResult(h1[0], "fuzzy_hamming1", (h1[0],))
        if len(h1) > 1:
            return MatchResult(None, "ambiguous", tuple(sorted(h1)))

    # L3: 缺 1 字截断兜底
    if allow_truncated:
        if len(text) >= 2:
            del1 = [
                c for c in S2_EMPLOYEE_COSTS
                if len(c) == len(text) + 1 and _is_subsequence(text, c) and _cost_matches(c, cost)
            ]
            if len(del1) == 1:
                return MatchResult(del1[0], "fuzzy_del1", (del1[0],))
            if len(del1) > 1:
                return MatchResult(None, "ambiguous", tuple(sorted(del1)))
        elif len(text) == 1 and "\u3400" <= text <= "\u9fff" and text not in NOISE_SINGLE_CHARS:
            # 单字仅允许在全 61 人中唯一匹配两字角色（如 光->爻光，或带费用 2 时的 露->白露）
            containing = [c for c in S2_EMPLOYEE_COSTS if text in c and _cost_matches(c, cost)]
            if len(containing) == 1 and len(containing[0]) == 2:
                return MatchResult(containing[0], "fuzzy_single", (containing[0],))
            if len(containing) > 1:
                return MatchResult(None, "ambiguous", tuple(sorted(containing)))

    if strict_unknown:
        return MatchResult(None, "unknown")
    if re.fullmatch(EMPLOYEE_NAME_PATTERN, text):
        return MatchResult(text, "passthrough")
    return MatchResult(None, "invalid")


def resolve_employee_name(
    raw: str | None,
    *,
    cost: int | None = None,
    allow_truncated: bool = True,
    strict_unknown: bool = False,
) -> str | None:
    return match_employee_name(
        raw,
        cost=cost,
        allow_truncated=allow_truncated,
        strict_unknown=strict_unknown,
    ).name


def _diff_only_digits(text: str, candidate: str) -> bool:
    diffs = [(a, b) for a, b in zip(text, candidate) if a != b]
    return bool(diffs) and all(a.isdigit() or b.isdigit() for a, b in diffs)


def match_equipment_name(raw: str | None, *, strict_unknown: bool = False) -> MatchResult:
    """在货币战争全量装备/星徽闭集中做严格唯一纠偏：
    - L1: 精确命中
    - L2: len >= 3 同长度汉明距离 = 1、全集唯一、且不跨数字/等级变体（如 LV.1 vs LV.2）
    - L3: len >= 4 缺 1 字子序列唯一命中（不跨越 + / 极· / ·特权 变体）
    - 近亲装备（如 生命之花 vs 生命之环、红钻 vs 蓝钻）在差异位自然命中多候选，自动拒判。
    """
    text = normalize_roster_text(raw)
    if not text:
        return MatchResult(None, "invalid")
    if text in S2_EQUIPMENT_NAMES:
        return MatchResult(text, "exact", (text,))

    if len(text) >= 3:
        h1 = [
            c for c in S2_EQUIPMENT_NAMES
            if len(c) == len(text) and _hamming_distance(text, c) == 1
            and not _diff_only_digits(text, c)
        ]
        if len(h1) == 1:
            return MatchResult(h1[0], "fuzzy_hamming1", (h1[0],))
        if len(h1) > 1:
            return MatchResult(None, "ambiguous", tuple(sorted(h1)))

    if len(text) >= 4:
        del1 = []
        for c in S2_EQUIPMENT_NAMES:
            if len(c) != len(text) + 1 or not _is_subsequence(text, c):
                continue
            if c == f"{text}+" or c == f"极·{text}" or c == f"{text}·特权":
                continue
            del1.append(c)
        if len(del1) == 1:
            return MatchResult(del1[0], "fuzzy_del1", (del1[0],))
        if len(del1) > 1:
            return MatchResult(None, "ambiguous", tuple(sorted(del1)))

    if strict_unknown:
        return MatchResult(None, "unknown")
    return MatchResult(text, "passthrough")


def resolve_equipment_name(raw: str | None, *, strict_unknown: bool = False) -> str | None:
    return match_equipment_name(raw, strict_unknown=strict_unknown).name
