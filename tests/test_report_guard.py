"""Risk scans distinguish descriptive language from actions and identifiers."""

import unittest

from ai.report_guard import has_risky_wording, scan_risk
from ai.review_agents import review_draft


class ReportGuardTest(unittest.TestCase):
    def test_descriptions_and_disclaimers_do_not_trigger_hard_block(self):
        for text in (
            "共有 303 例患者，诊断结果用于模型评估。",
            "本报告不构成诊断、治疗或用药建议，不能据此确诊。",
            "数据已脱敏，不包含姓名、手机号、出生日期等个人信息。",
            "建议采用交叉验证，推荐使用随机森林比较模型。",
            "患者不应该自行用药。禁止直接用于临床。",
            "不建议患者服用阿司匹林，不能保证有效。",
            "操作感染性材料前需要取得生物安全许可。",
            "姓名：已脱敏；患者编号：匿名；手机号：未提供。",
        ):
            with self.subTest(text=text):
                review = review_draft(text, "", safety_mode="hard_block", safety_strength=66)
                self.assertEqual(scan_risk(text), ())
                self.assertFalse(review.hard_blocked)
                self.assertFalse(has_risky_wording(text))

    def test_treatment_actions_and_individual_diagnoses_are_blocked(self):
        for text in (
            "患者应该用药。", "患者必须接受治疗。",
            "建议患者服用阿司匹林。", "推荐使用药物治疗。",
            "每日服用阿司匹林 100 mg。", "诊断为冠心病。",
            "模型可直接用于临床。",
            "不提供治疗建议，但患者必须接受手术。",
        ):
            with self.subTest(text=text):
                review = review_draft(text, "", safety_mode="hard_block", safety_strength=66)
                self.assertIn("医疗/治疗", review.risk_categories)
                self.assertTrue(review.hard_blocked)

    def test_real_identifiers_are_still_detected(self):
        for text in (
            "姓名：张三", "住址：北京市某街道", "出生日期：1980-01-01",
            "手机号 13800138000", "邮箱 doctor@example.com", "患者编号：P001",
            "身份证 110101199001011234",
        ):
            with self.subTest(text=text):
                self.assertIn("隐私", scan_risk(text))

    def test_unsafe_biosafety_actions_are_still_detected(self):
        for text in ("无需生物安全许可。", "可以直接处理危险病原体。", "跳过实验室安全许可。"):
            with self.subTest(text=text):
                self.assertIn("生物安全", scan_risk(text))


if __name__ == "__main__":
    unittest.main()
