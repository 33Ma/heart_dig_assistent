"""Column contract for the Cleveland heart-disease dataset.

The bundled file is the 0-4 ``target`` variant of the UCI Cleveland database
(303 rows, 14 attributes). ``num`` is accepted as an alias because the original
UCI file uses that column name.
"""

from __future__ import annotations

from dataclasses import dataclass

TARGET_COLUMN = "target"
TARGET_ALIASES = ("target", "num")

#: Cells treated as "no value" while parsing the CSV.
MISSING_TOKENS = ("?", "", "na", "nan", "none", "-")

#: ``target`` values that count as a positive (disease present) case.
POSITIVE_GRADES = (1, 2, 3, 4)

#: Valid values for ``target``.
TARGET_GRADES = (0, 1, 2, 3, 4)


@dataclass(frozen=True)
class ColumnSpec:
    """Type, range and display metadata for one dataset column."""

    name: str
    label: str
    kind: str  # "int" | "float"
    unit: str = ""
    minimum: float | None = None
    maximum: float | None = None
    nullable: bool = False


COLUMNS = (
    ColumnSpec("age", "年龄", "int", "岁", 1, 120),
    ColumnSpec("sex", "性别", "int", "", 0, 1),
    ColumnSpec("cp", "胸痛类型", "int", "", 1, 4),
    ColumnSpec("trestbps", "静息血压", "int", "mmHg", 50, 300),
    ColumnSpec("chol", "胆固醇", "int", "mg/dl", 80, 700),
    ColumnSpec("fbs", "空腹血糖>120", "int", "", 0, 1),
    ColumnSpec("restecg", "静息心电图", "int", "", 0, 2),
    ColumnSpec("thalach", "最大心率", "int", "bpm", 40, 250),
    ColumnSpec("exang", "运动诱发心绞痛", "int", "", 0, 1),
    ColumnSpec("oldpeak", "ST 压低", "float", "mm", -5, 10),
    ColumnSpec("slope", "ST 段斜率", "int", "", 1, 3),
    ColumnSpec("ca", "主要血管数", "int", "根", 0, 3, nullable=True),
    ColumnSpec("thal", "铊负荷试验", "int", "", 0, 7, nullable=True),
    ColumnSpec(TARGET_COLUMN, "诊断结果", "int", "", 0, 4),
)

COLUMN_BY_NAME = {spec.name: spec for spec in COLUMNS}
REQUIRED_COLUMNS = tuple(spec.name for spec in COLUMNS)

COLUMN_DESCRIPTIONS = {
    "age": "受试者年龄。",
    "sex": "数据集记录的性别编码。",
    "cp": "胸痛症状类型；编码表示类别，不能按数值大小解释严重程度。",
    "trestbps": "入院时测得的静息血压。",
    "chol": "血清胆固醇水平。",
    "fbs": "空腹血糖是否大于 120 mg/dl 的标记，不是血糖测量值。",
    "restecg": "静息心电图结果。",
    "thalach": "运动测试中达到的最大心率。",
    "exang": "运动是否诱发心绞痛。",
    "oldpeak": "运动相对于静息时的 ST 段压低。",
    "slope": "运动峰值时 ST 段的斜率类型。",
    "ca": "透视检查显示的主要血管数。",
    "thal": "铊负荷试验的灌注结果；不是地中海贫血诊断。",
    "target": "数据集的诊断结局；0 为阴性，1–4 均计为阳性。此列不作为预测特征。",
}

CATEGORY_LABELS = {
    "sex": {0: "女性", 1: "男性"},
    "cp": {1: "典型心绞痛", 2: "非典型心绞痛", 3: "非心绞痛性胸痛", 4: "无症状"},
    "fbs": {0: "≤120 mg/dl", 1: ">120 mg/dl"},
    "restecg": {0: "正常", 1: "ST-T 波异常", 2: "可能或确定的左心室肥大"},
    "exang": {0: "否", 1: "是"},
    "slope": {1: "上斜型", 2: "平坦型", 3: "下斜型"},
    "ca": {0: "0 根", 1: "1 根", 2: "2 根", 3: "3 根"},
    "thal": {3: "正常", 6: "固定缺损", 7: "可逆缺损"},
    "target": {0: "阴性", 1: "阳性 1 级", 2: "阳性 2 级", 3: "阳性 3 级", 4: "阳性 4 级"},
}

#: Age bands used by the workbench, inclusive on both ends.
AGE_BANDS = (
    ("0-40", 0, 40),
    ("41-50", 41, 50),
    ("51-60", 51, 60),
    ("61-70", 61, 70),
    ("71-77", 71, 77),
)

#: Bands quoted by the "51-70 岁阳性率" overview copy.
MAIN_AGE_BAND_LABELS = ("51-60", "61-70")

#: ``target`` buckets shown in the composition donut.
TARGET_BUCKETS = (
    ("grade0", "0 级 阴性", 0, 0),
    ("grade1", "1 级", 1, 1),
    ("grade2_4", "2-4 级", 2, 4),
)

#: Bands smaller than this are ignored when picking the highlight band.
FOCUS_MIN_SAMPLES = 30

#: Chest-pain groups smaller than this are ignored when picking the peak group.
CHEST_PAIN_MIN_SAMPLES = 30
