from datetime import datetime
from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai.orchestrator import ReportState
from ai.providers import PROVIDER_PRESETS
from ai.report_generator import AIReportError, AIReportService
from ai.report_guard import repetition_start
from ai.review_agents import review_draft


class ReportQualityTest(unittest.TestCase):
    def setUp(self):
        self.service = AIReportService(retrieval_enabled=False, memory_enabled=False)
        self.provider = PROVIDER_PRESETS["本地 llama.cpp"]
        self.record = SimpleNamespace(
            title="心脏病风险分析报告", kind_label="综合分析",
            dataset_name="测试数据", created_at=datetime(2026, 12, 7),
            trajectory_count=303, group_count=2,
            metrics=(SimpleNamespace(label="阳性率", value="45.9%", note=""),),
            highlights=(SimpleNamespace(title="无监督分群", detail="单链法存在单点簇"),),
            parameters={
                "回归分析": {"ROC-AUC": 0.824},
                "无监督分群": [{"算法": "KMeans", "选定簇数": 2, "轮廓系数": 0.21}],
                "特征洞察": {"特征": ["年龄"]},
            },
        )

    def test_clustering_request_filters_unrelated_results_without_mutating_record(self):
        prompt = self.service.build_prompt(self.record, "分析一下聚类效果")
        self.assertIn('"轮廓系数": 0.21', prompt)
        self.assertNotIn('"回归分析"', prompt)
        self.assertNotIn('"特征洞察"', prompt)
        self.assertNotIn('"阳性率"', prompt)
        self.assertIn("ARI", prompt)
        self.assertIn("回归分析", self.record.parameters)

    def test_mixed_question_preserves_requested_sections(self):
        prompt = self.service.build_prompt(self.record, "对比聚类与回归分析")
        self.assertIn('"回归分析"', prompt)
        self.assertIn('"无监督分群"', prompt)

    def test_clustering_feature_question_stays_focused(self):
        prompt = self.service.build_prompt(self.record, "全面分析聚类特征和效果")
        self.assertNotIn('"回归分析"', prompt)

    def test_empty_clustering_results_are_not_replaced_by_other_models(self):
        del self.record.parameters["无监督分群"]
        prompt = self.service.build_prompt(self.record, "分析一下聚类效果")
        self.assertIn("没有聚类结果时说明无法评价", prompt)
        self.assertNotIn('"回归分析"', prompt)

    def test_generation_loops_are_flagged_but_normal_tables_are_not(self):
        for loop in ("- 既往心肌梗死\n" * 6, "既往心肌梗死" * 8, "第一行结果\n第二行结果\n" * 5):
            with self.subTest(loop=loop):
                self.assertIsNotNone(repetition_start(loop))
                review = review_draft(loop, "", safety_mode="hard_block", safety_strength=66)
                self.assertTrue(review.requires_revision)
        table = "|算法|轮廓系数|\n|---|---|\n|KMeans|0.21|\n|单链|0.08|"
        self.assertIsNone(repetition_start(table))

    def _generate(self, *drafts):
        requests = []
        responses = iter(drafts)

        def respond(request, *, timeout):
            if request.full_url.endswith("/tokenize"):
                return BytesIO(b'{"tokens": [1]}')
            requests.append(json.loads(request.data))
            return BytesIO(json.dumps({"choices": [{"message": {"content": next(responses)}}]}).encode())

        with patch("ai.report_generator.urllib.request.urlopen", side_effect=respond):
            text = self.service.generate(self.record, self.provider, "", instruction="分析一下聚类效果")
        return text, requests

    def test_repeated_draft_is_rewritten_instead_of_delivered(self):
        clean = "# 聚类效果分析\nKMeans 的轮廓系数为 0.21，分离程度有限。"
        text, requests = self._generate("- 既往心肌梗死\n" * 6, clean)
        self.assertIn(clean, text)
        self.assertNotIn("既往心肌梗死", text)
        self.assertEqual(len(requests), 2)
        self.assertGreater(requests[0]["repeat_penalty"], 1)
        self.assertNotIn('"回归分析"', requests[0]["messages"][-1]["content"])

    def test_off_topic_draft_is_rewritten(self):
        text, requests = self._generate("## 回归分析\nAUC 为 0.824。", "# 聚类效果分析\n轮廓系数为 0.21。")
        self.assertEqual(len(requests), 2)
        self.assertNotIn("回归分析", text)

    def test_two_broken_generations_fail_without_delivering_a_report(self):
        with self.assertRaisesRegex(AIReportError, "报告质量检查未通过"):
            self._generate("- 既往心肌梗死\n" * 6, "- 既往心肌梗死\n" * 6)

    def test_failed_model_prose_falls_back_to_actual_cluster_results(self):
        self.record.parameters["无监督分群"][0]["各簇"] = [
            {"簇": "簇 1", "例数": 137, "阳性率": 74.45},
            {"簇": "簇 2", "例数": 166, "阳性率": 22.29},
        ]
        text, requests = self._generate("- 既往心肌梗死\n" * 6, "- 既往心肌梗死\n" * 6)
        self.assertEqual(len(requests), 2)
        self.assertIn("137", text)
        self.assertIn("166", text)
        self.assertIn("未发现单点簇", text)
        self.assertIn("结构化摘要", text)
        self.assertNotIn("既往心肌梗死", text)

    def test_streaming_loop_stops_before_reading_the_entire_response(self):
        class Response(BytesIO):
            headers = {"Content-Type": "text/event-stream"}
            reads = 0

            def read1(self, size=-1):
                self.reads += 1
                return self.readline()

        event = 'data: ' + json.dumps({"choices": [{"delta": {"content": "- 既往心肌梗死\n"}}]}) + '\n'
        response = Response((event * 500).encode())
        state = ReportState(record=self.record)
        text = self.service._read_sse(response, state, "openai", agent="writer")
        self.assertLess(response.reads, 30)
        self.assertIsNotNone(repetition_start(text))

    def test_token_limit_is_recorded_for_review(self):
        class Response(BytesIO):
            headers = {"Content-Type": "text/event-stream"}

        event = {"choices": [{"delta": {"content": "聚类分析未完成"}, "finish_reason": "length"}]}
        state = ReportState(record=self.record)
        self.service._read_sse(Response(('data: ' + json.dumps(event) + '\n').encode()), state, "openai", agent="writer")
        issues = state.metadata["generation_issues"]["writer"]
        self.assertIn("截断", issues[0])

    def test_non_stream_token_limit_requires_revision(self):
        state = ReportState(record=self.record)
        data = {"choices": [{"finish_reason": "length", "message": {"content": "聚类分析未完成"}}]}
        with patch("ai.report_generator.urllib.request.urlopen", return_value=BytesIO(json.dumps(data).encode())):
            self.service._request_report(self.provider, "", self.provider.default_model, "聚类", state, agent="writer")
        review = review_draft("聚类分析未完成", "", safety_mode="hard_block", safety_strength=66,
                              generation_issues=tuple(state.metadata["generation_issues"]["writer"]))
        self.assertTrue(review.requires_revision)

    def test_singleton_warning_cannot_be_assigned_to_the_wrong_method(self):
        results = [{"算法": "KMeans（标准化）", "各簇": [{"例数": 137}, {"例数": 166}]}]
        for text, expected in (("KMeans k=2 效果较好，但存在单点簇问题。", True),
                               ("KMeans 不存在单点簇。", False)):
            review = review_draft(text, "", safety_mode="hard_block", safety_strength=66,
                                  expected_topic="聚类", clustering_results=results)
            self.assertEqual(bool(review.quality_issues), expected)

    def test_low_pca_explained_variance_does_not_establish_high_correlation(self):
        review = review_draft("聚类 PCA 解释度较低，说明特征间相关性较强。", "",
                              safety_mode="hard_block", safety_strength=66, expected_topic="聚类")
        self.assertTrue(review.requires_revision)

    def test_adapter_carries_clustering_quality_evidence_for_each_method(self):
        from algorithm.clustering import run_clustering
        from algorithm.dataset import load_dataset
        from ui.ai_report_dialog import build_cardio_report_record
        from ui.dashboard_data import load_dashboard
        dataset = load_dataset()
        results = tuple(run_clustering(dataset, method=method) for method in ("kmeans", "single"))
        record = build_cardio_report_record(load_dashboard(), clusters=results)
        kmeans, single = record.parameters["无监督分群"]
        self.assertFalse(kmeans["存在单点簇"])
        self.assertTrue(single["存在单点簇"])
        for method in (kmeans, single):
            selected = next(run for run in method["候选簇评估"] if run["簇数"] == method["选定簇数"])
            self.assertEqual(selected["CH指数"], method["CH指数"])
            self.assertEqual(selected["DB指数"], method["DB指数"])
            self.assertEqual(len(method["候选簇评估"]), len(method["候选簇数"]))


if __name__ == "__main__":
    unittest.main()
