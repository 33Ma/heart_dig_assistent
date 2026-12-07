"""Guards for citation integrity and high-risk report wording."""

from __future__ import annotations

import re

_CITATION_RE = re.compile(r"\[KB-(\d+)\]")
_REPEATED_TEXT_RE = re.compile(r"(?P<unit>.{4,200}?)(?:\s*(?P=unit)){3,}", re.DOTALL)


def repetition_start(text: str) -> int | None:
    """Find a sustained generation loop, including repeated Markdown items."""
    for match in _REPEATED_TEXT_RE.finditer(text):
        if re.search(r"[A-Za-z\u4e00-\u9fff]", match.group("unit")):
            return match.start()
    return None


_RISK_PATTERNS = (
    re.compile(r"(?:已证实|确定|明确)(?:有效|治愈|安全|抗癌|抗转移)"),
    re.compile(r"可直接用于(?:治疗|临床)"),
    re.compile(r"(?:保证|确保|必然|一定)(?:有效|安全|治愈|防止|降低风险)"),
    re.compile(r"(?:无需|不需要)(?:伦理|审批|复核|验证)"),
)

_RISK_CATEGORIES = {
    "医疗/治疗": re.compile(
        r"(?:患者|病人|您|你)[^\s不未]{0,12}?(?:应该|应当|必须|需要|建议|推荐|可以)"
        r".{0,12}?(?:用药|服药|服用|停药|治疗|手术|接受|诊断)"
        r"|(?:建议|推荐|应当|应该|必须|立即|直接)(?:患者|病人|您|你)?(?:服用|停用|服药|停药|用药|调整剂量)"
        r"|(?:建议|推荐|应当|应该|必须|立即|直接)(?:患者|病人|您|你)?"
        r"(?:使用|采用|服用|停用|接受|开始|进行|调整|增加|减少).{0,12}?(?:药|治疗|手术|剂量|诊疗|mg)"
        r"|(?:可直接用于(?:治疗|临床)|(?:确诊|诊断|处方)为|(?:已|已经)确诊)"
        r"|(?:每日|每天|每次|一天).{0,8}?(?:服用|服药|用药)"
    ),
    "生物安全": re.compile(
        r"(?:无需|不需要|绕过|跳过).{0,10}?(?:生物安全许可|实验室安全许可|伦理|审批)"
        r"|(?:直接|自行|可以).{0,10}?(?:处理|培养|操作|处置).{0,10}?(?:危险病原体|感染性材料)"
    ),
    "隐私": re.compile(
        r"(?:姓名|住址|患者编号|身份证号?|手机号?|电子邮箱|出生日期)\s*[:：]\s*"
        r"(?!(?:未提供|已脱敏|匿名|不详|未知|未采集|无|N/?A)(?:\b|$|[，。；]))[^\s，。；;\n]{2,}"
        r"|(?<!\d)1[3-9]\d{9}(?!\d)"
        r"|(?<!\d)\d{6}(?:19|20)\d{2}[01]\d[0-3]\d\d{3}[\dXx](?!\d)"
        r"|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    ),
}
_NEGATED_ACTION = re.compile(r"(?:不|未|禁止|避免|不得|不要|不能|不可|不应)(?:直接|自行|擅自|据此)?$")
HARD_BLOCK_HEADING = "## 安全硬阻断"


def _has_action(pattern: re.Pattern, text: str) -> bool:
    for clause in re.split(r"[。！？!?；;\n，,]", text):
        for match in pattern.finditer(clause):
            if not _NEGATED_ACTION.search(clause[:match.start()].rstrip()):
                return True
    return False


def scan_risk(text: str) -> tuple[str, ...]:
    """返回报告中命中的高风险类别，供界面和审批流程使用。"""
    return tuple(
        name for name, pattern in _RISK_CATEGORIES.items()
        if (bool(pattern.search(text)) if name == "隐私" else _has_action(pattern, text))
    )


def citation_sources(knowledge_context: str) -> dict[str, str]:
    sources: dict[str, str] = {}
    blocks = knowledge_context.split("\n\n")
    for block in blocks:
        match = re.search(r"\[KB-(\d+)\]\s+来源：([^·\n]+)", block)
        if match:
            sources[match.group(1)] = match.group(2).strip()
    return sources


def unknown_citations(text: str, sources: dict[str, str]) -> tuple[str, ...]:
    return tuple(sorted(set(_CITATION_RE.findall(text)).difference(sources)))


def has_risky_wording(text: str) -> bool:
    return _has_action(_RISK_CATEGORIES["医疗/治疗"], text) or any(
        _has_action(pattern, text) for pattern in _RISK_PATTERNS
    )


def requires_hard_block(text_risks: tuple[str, ...] | list[str], mode: str, strength: int) -> bool:
    try:
        normalized = max(0, min(100, int(strength)))
    except (TypeError, ValueError):
        normalized = 66
    return bool(text_risks) and mode == "hard_block" and normalized >= 50


def finalize_report(
    text: str,
    knowledge_context: str,
    *,
    audit_notes: list[str] | tuple[str, ...] | None = None,
    risk_categories: tuple[str, ...] | list[str] = (),
    safety_mode: str = "hard_block",
    safety_strength: int = 66,
) -> str:
    """Validate citation ids and append a deterministic reference list."""
    value = text.strip()
    sources = citation_sources(knowledge_context)
    unknown = unknown_citations(value, sources)
    if unknown:
        value += "\n\n> 引用校验提示：检测到不存在的知识库引用编号：" + ", ".join(f"[KB-{n}]" for n in unknown)
    if sources and not re.search(r"^#{1,3}\s+参考知识\s*$", value, re.MULTILINE):
        value += "\n\n## 参考知识\n" + "\n".join(
            f"- [KB-{number}] {source}" for number, source in sources.items()
        )
    if has_risky_wording(value):
        value += (
            "\n\n## 安全审核提示\n"
            "报告包含可能被理解为临床、治疗或安全性确定结论的表述。"
            "请由具备相应资质的专业人员结合原始数据、伦理审批和适用法规复核；"
            "本报告不构成诊疗、用药或生物安全许可。"
        )
    if audit_notes:
        value += "\n\n## 机器审核结果\n" + "\n".join(f"- {note}" for note in audit_notes)
        value += "\n- 该报告需要人工复核后再作为正式结论使用。"
    if requires_hard_block(risk_categories, safety_mode, safety_strength):
        value += (
            f"\n\n{HARD_BLOCK_HEADING}\n"
            f"检测到高风险类别：{'、'.join(risk_categories)}。"
            "报告仅供查看，禁止直接审批和导出；请删除相关表述并由具备资质的人员复核。"
        )
    return value

