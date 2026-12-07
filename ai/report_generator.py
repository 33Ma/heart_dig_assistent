"""API-compatible AI report generation from completed analysis records."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Mapping
from datetime import datetime
from http.client import HTTPException
from types import SimpleNamespace
from typing import Any, Callable
from uuid import uuid4

from .artifacts import AgentArtifact
from .memory import LongTermMemory, get_shared_memory
from .providers import ProviderConfig, chat_endpoint
from .reasoning import apply_reasoning
from .report_settings import env_api_key
from .knowledge_base import ChineseKnowledgeBase, get_shared_knowledge_base
from .report_guard import finalize_report, repetition_start
from .review_agents import (
    citation_safety_review,
    has_statistical_sections,
    needs_statistical_review,
    review_draft,
    statistical_review,
)
from .security_settings import load_security_settings
from .structured import StructuredModelClient, StructuredOutputCancelled
from .tools import ToolRegistry
from .task_queue import DistributedTaskQueue, QueueOwnershipError, get_shared_task_queue
from .entities import expand_query
from .orchestrator import (
    GraphNode,
    OrchestrationCancelled,
    ReportOrchestrator,
    ReportState,
)

_READ_CHUNK = 4096
_MAX_PROMPT_LIST_ITEMS = 20
_MAX_PROMPT_TEXT_CHARS = 1600
_LOCAL_CONTEXT_TOKENS = 6144
_LOCAL_OUTPUT_TOKENS = 3072
_LOCAL_PROMPT_BUDGET = _LOCAL_CONTEXT_TOKENS - _LOCAL_OUTPUT_TOKENS


class AIReportError(RuntimeError):
    """Raised when a provider request cannot produce a report."""


class AIReportCancelled(AIReportError):
    """Raised when the caller interrupts a report request."""


class AIReportService:
    def __init__(
        self,
        timeout: float = 90,
        *,
        connect_timeout: float | None = None,
        read_timeout: float | None = None,
        knowledge_base: ChineseKnowledgeBase | None = None,
        retrieval_enabled: bool = True,
        retrieval_top_k: int = 4,
        tool_registry: ToolRegistry | None = None,
        memory_enabled: bool = True,
        memory_store: LongTermMemory | None = None,
        task_queue: DistributedTaskQueue | None = None,
    ):
        self.timeout = timeout
        self.connect_timeout = (
            min(timeout, 15.0) if connect_timeout is None else connect_timeout
        )
        self.read_timeout = timeout if read_timeout is None else read_timeout
        if self.connect_timeout <= 0 or self.read_timeout <= 0:
            raise ValueError("连接和读取超时必须大于 0")
        # 知识库（尤其是向量模型）可能触发较慢的本地加载或模型下载。
        # 不要在打开 AI 报告对话框的 UI 线程中初始化，首次生成时再由
        # AIReportWorker 所在线程懒加载。
        self.knowledge_base = knowledge_base
        self.retrieval_enabled = retrieval_enabled
        self.retrieval_top_k = retrieval_top_k
        self.tool_registry = tool_registry or ToolRegistry()
        self.memory_enabled = memory_enabled
        self.memory_store = memory_store
        self.task_queue = task_queue

    def generate_structured(
        self,
        provider: ProviderConfig,
        api_key: str,
        *,
        system_prompt: str,
        user_prompt: str,
        output_schema: type = AgentArtifact,
        model: str | None = None,
        tool_names: list[str] | tuple[str, ...] | None = None,
        json_mode: bool = True,
        cancel_requested: Callable[[], bool] | None = None,
    ):
        """Generate a validated JSON artifact for a specialist agent."""

        tools = self.tool_registry.schemas(tool_names)
        client = StructuredModelClient(timeout=self.timeout)
        try:
            return client.generate(
                provider=provider,
                api_key=api_key,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                output_schema=output_schema,
                model=model,
                tools=tools,
                json_mode=json_mode,
                tool_registry=self.tool_registry,
                cancel_requested=cancel_requested,
            )
        except StructuredOutputCancelled as exc:
            raise AIReportCancelled(str(exc)) from exc

    def build_prompt(
        self,
        record,
        instruction: str = "",
        *,
        knowledge_context_override: str | None = None,
        compact_level: int = 0,
    ) -> str:
        record = self._focus_record(record, instruction)
        compact_level = max(0, min(2, int(compact_level)))
        list_limit = (20, 8, 4)[compact_level]
        text_limit = (1600, 800, 400)[compact_level]
        metrics = [{"label": m.label, "value": m.value, "note": m.note} for m in record.metrics]
        highlights = [{"title": h.title, "detail": h.detail} for h in record.highlights]
        payload = {
            "title": record.title,
            "kind": record.kind_label,
            "dataset": record.dataset_name,
            "created_at": record.created_at.isoformat(),
            "trajectory_count": record.trajectory_count,
            "group_count": record.group_count,
            "metrics": metrics,
            "highlights": highlights,
            "parameters": self._compact_prompt_value(
                record.parameters,
                max_list_items=list_limit,
                max_text_chars=text_limit,
            ),
        }
        extra = instruction.strip() or (
            "请生成一份中文心脏风险数据分析报告，包含摘要、方法、关键结果、解释、局限性和后续建议。"
            "若结构化结果中包含回归或随机森林分析，请对比模型表现；包含风险分档或聚类时，"
            "说明分档/分群依据并指出分群质量警示；包含分类评估时对比各模型在同一阈值下的表现；"
            "包含神经网络分析时说明 BP 网络的判别力、校准表现与置换重要性；"
            "包含特征洞察时解释特征贡献、方向与共线性。不要虚构诊疗结论。"
        )
        if record.kind_label == "无监督分群":
            extra += (
                "\n本次仅回答聚类效果，标题使用‘聚类效果分析’。先给出质量判断，再比较各算法的簇数、"
                "轮廓系数、CH（越高越好）和 DB（越低越好）、簇规模与画像，最后说明局限和改进。"
                "轮廓系数接近 0 表示分离较弱；单点簇需定位到具体算法，不得泛化到所有方法。"
                "ARI 是聚类与阳性标签的一致性，不能当作分类准确率；PCA 二维图不能单独证明分群质量。"
                "用一张表逐项列出所选方案的指标（包括 ARI）和簇规模，再用数值表展示各簇特征均值。"
                "比较高低时必须同时引用双方的数值，不得凭阳性率推断特征方向；"
                "没有临床阈值不能断言某特征值异常，单点簇也不能证明算法普遍不适用。"
                "PCA 二维解释度低只说明二维投影保留的信息有限，不能据此判断特征相关性强。"
                "缺失指标明确写未提供，不得估算或编造。没有聚类结果时说明无法评价。"
                "不要展开回归、分类、神经网络或特征重要性，不要重复句子或列表项。"
            )
        format_instruction = (
            "\n\n输出格式要求：只输出 Markdown 正文，不要包裹 ```markdown 代码围栏。"
            "使用清晰的标题层级（#、##）、列表、表格和加粗强调来组织内容；"
            "数据和结论必须严格来自给定结果，无法确定的内容请明确标注。"
            "涉及参考知识时，在对应句末使用 [KB-1] 这类引用编号，并在文末增加‘参考知识’小节。"
        )
        knowledge_context = knowledge_context_override or ""
        if self.retrieval_enabled and knowledge_context_override is None:
            self.knowledge_base = self._get_knowledge_base()
            query = self._build_retrieval_query(record, instruction)
            try:
                knowledge_context = self.knowledge_base.format_context(
                    query, top_k=self.retrieval_top_k
                )
            except Exception:
                # 检索是增强能力，不能阻断原有报告生成链路。
                knowledge_context = ""
        knowledge_limit = (6000, 2400, 1200)[compact_level]
        knowledge_context = self._truncate_prompt_text(knowledge_context, knowledge_limit)
        knowledge_block = (
            "\n\n参考知识（仅用于概念解释，不是当前实验数据）：\n"
            f"{knowledge_context}"
            if knowledge_context
            else ""
        )
        return (
            f"{extra}{format_instruction}{knowledge_block}"
            "\n\n以下是结构化分析结果（当前实验的唯一数据来源）：\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}"
        )

    @staticmethod
    def _focus_record(record, instruction: str):
        """Keep a clustering question from inheriting the entire dashboard."""
        question = instruction.strip()
        if not re.search(r"聚类|分群|cluster|k-?means", question, re.IGNORECASE):
            return record
        if re.search(r"回归|分类|森林|神经网络|特征(?:洞察|重要性|贡献)|风险分[层档]|(?:全部|所有|整体)(?:模型|结果|分析|报告)", question):
            return record
        if not isinstance(record.parameters, Mapping):
            return record
        return SimpleNamespace(
            title="聚类效果分析", kind_label="无监督分群",
            dataset_name=record.dataset_name, created_at=record.created_at,
            trajectory_count=record.trajectory_count, group_count=record.group_count,
            metrics=(),
            highlights=tuple(h for h in record.highlights if re.search(r"聚类|分群", h.title)),
            parameters={key: value for key, value in record.parameters.items() if key == "无监督分群"},
        )

    @staticmethod
    def _clustering_summary(record) -> str:
        """Render computed results when model prose fails quality review."""
        clusters = record.parameters.get("无监督分群")
        if not isinstance(clusters, list) or not clusters:
            return ""
        for item in clusters:
            if not isinstance(item, Mapping) or not all(
                key in item for key in ("算法", "选定簇数", "轮廓系数", "各簇")
            ):
                return ""
            if not item["各簇"] or any(
                not isinstance(group, Mapping) or "例数" not in group
                for group in item["各簇"]
            ):
                return ""

        def table(rows, columns):
            def cell(value):
                return str(value if value is not None else "未提供").replace("|", r"\|").replace("\n", " ")
            return [
                "| " + " | ".join(columns) + " |",
                "| " + " | ".join("---" for _ in columns) + " |",
                *("| " + " | ".join(cell(row.get(key)) for key in columns) + " |" for row in rows),
            ]

        lines = ["# 聚类效果分析", "", f"数据集：{record.dataset_name}；样本量：{record.trajectory_count}。",
                 "", "## 所选方案对比", ""]
        lines.extend(table(clusters, ("算法", "选定簇数", "轮廓系数", "CH指数", "DB指数", "ARI（与阳性标签）")))
        for item in clusters:
            groups = item["各簇"]
            lines.extend(("", f"## {item['算法']}", ""))
            columns = tuple(key for key in (
                "簇", "例数", "占比（%）", "阳性率", "年龄", "最大心率", "ST 压低", "主要血管数", "静息血压"
            ) if any(key in group for group in groups))
            lines.extend(table(groups, columns))
            sizes = "、".join(str(group["例数"]) for group in groups)
            if any(group["例数"] == 1 for group in groups):
                lines.extend(("", f"各簇例数为 {sizes}，存在单点簇。即使轮廓系数较高，也不能忽略簇规模失衡；不宜直接据此分型。"))
            else:
                lines.extend(("", f"各簇例数为 {sizes}，未发现单点簇。是否形成稳定分群仍需结合内部指标与重采样验证。"))
            if item.get("候选簇评估"):
                lines.extend(("", "候选簇数的实际评估：", ""))
                lines.extend(table(item["候选簇评估"], ("簇数", "轮廓系数", "CH指数", "DB指数")))
        lines.extend(("", "## 指标解释与后续建议", "",
                      "- 轮廓系数越接近 1 表示分离越清晰，接近 0 表示簇间重叠；CH 越高、DB 越低通常越好，须结合簇规模比较。",
                      "- ARI 衡量聚类与阳性标签的一致性，不是分类准确率；簇间阳性率差异不能直接证明存在自然疾病分型。",
                      "- PCA 二维图只展示部分信息，不能单独证明分群质量或特征相关性。",
                      "- 建议重复采样检查稳定性，比较不同连接方式、距离度量和候选簇数；单点簇应先检查原始样本及异常值。"))
        return "\n".join(lines)

    def _get_knowledge_base(self) -> ChineseKnowledgeBase:
        if self.knowledge_base is None:
            self.knowledge_base = get_shared_knowledge_base()
        return self.knowledge_base

    def _get_memory_store(self) -> LongTermMemory | None:
        if not self.memory_enabled:
            return None
        if self.memory_store is None:
            self.memory_store = get_shared_memory()
        return self.memory_store

    @classmethod
    def _compact_prompt_value(
        cls,
        value: Any,
        *,
        depth: int = 0,
        max_list_items: int = _MAX_PROMPT_LIST_ITEMS,
        max_text_chars: int = _MAX_PROMPT_TEXT_CHARS,
    ) -> Any:
        if depth >= 8:
            return "[嵌套内容已省略]"
        if isinstance(value, Mapping):
            return {
                str(key): cls._compact_prompt_value(
                    item,
                    depth=depth + 1,
                    max_list_items=max_list_items,
                    max_text_chars=max_text_chars,
                )
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            items = [
                cls._compact_prompt_value(
                    item,
                    depth=depth + 1,
                    max_list_items=max_list_items,
                    max_text_chars=max_text_chars,
                )
                for item in value[:max_list_items]
            ]
            if len(value) > max_list_items:
                items.append({"_truncated_items": len(value) - max_list_items})
            return items
        if isinstance(value, str) and len(value) > max_text_chars:
            return value[:max_text_chars] + "…[文本已截断]"
        return value

    @staticmethod
    def _truncate_prompt_text(value: str, max_chars: int) -> str:
        text = str(value or "")
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        marker = "\n...[提示词内容已压缩]...\n"
        if max_chars <= len(marker) + 2:
            return text[:max_chars]
        remaining = max_chars - len(marker)
        head = max(1, int(remaining * 0.72))
        tail = max(1, remaining - head)
        return text[:head] + marker + text[-tail:]

    @classmethod
    def _build_retrieval_query(cls, record, instruction: str) -> str:
        if record.kind_label == "无监督分群":
            return expand_query("聚类效果 分群 轮廓系数 CH DB ARI 单点簇 KMeans 层次聚类 " + instruction)
        parts = [record.title, record.kind_label, instruction]
        for metric in record.metrics:
            parts.extend((metric.label, metric.value, metric.note))
        for highlight in record.highlights:
            parts.extend((highlight.title, highlight.detail))
        for key, value in record.parameters.items():
            compact = cls._compact_prompt_value(value)
            parts.extend((str(key), str(compact)))
        # Group summaries and comparisons contain useful terms, but cap their
        # contribution to avoid turning a retrieval query into the full report.
        for frame_name in ("group_summary", "comparisons"):
            frame = getattr(record, frame_name, None)
            if frame is not None and not getattr(frame, "empty", True):
                parts.extend(str(value) for value in frame.head(6).to_numpy().ravel())
        return expand_query(" ".join(part for part in parts if part))

    def generate(
        self,
        record,
        provider: ProviderConfig,
        api_key: str,
        model: str | None = None,
        instruction: str = "",
        *,
        cancel_requested: Callable[[], bool] | None = None,
        progress_callback: Callable[[dict], None] | None = None,
        safety_mode: str | None = None,
        safety_strength: int | None = None,
        task_id: str | None = None,
    ) -> str:
        self._raise_if_cancelled(cancel_requested)
        security = load_security_settings()
        safety_mode = safety_mode or str(security["mode"])
        safety_strength = security["strength"] if safety_strength is None else safety_strength
        key = (api_key or "").strip()
        if provider.requires_api_key and not key:
            raise AIReportError("请先填写 API Key，或在环境变量中配置对应密钥。")
        if not (provider.base_url or "").strip():
            raise AIReportError("请先在系统设置中填写 API 地址。")
        if not provider.report_model(model, advanced=True).strip():
            raise AIReportError("请先在系统设置中选择或填写模型名称。")
        state = None
        try:
            state = self._run_orchestration(
                record,
                instruction,
                provider=provider,
                api_key=key,
                selected_model=model,
                safety_mode=safety_mode,
                safety_strength=safety_strength,
                task_id=task_id,
                cancel_requested=cancel_requested,
                progress_callback=progress_callback,
            )
        except OrchestrationCancelled as exc:
            if state is not None:
                self._persist_memory(state, provider=provider, success=False, error=str(exc))
            raise AIReportCancelled(str(exc)) from exc
        except RuntimeError as exc:
            if state is not None:
                self._persist_memory(state, provider=provider, success=False, error=str(exc))
            raise AIReportError(str(exc)) from exc
        self._persist_memory(state, provider=provider, success=True)
        return state.report_text

    def _writer_prompt(self, state: ReportState, *, compact_level: int = 0) -> str:
        compact_level = max(0, min(2, int(compact_level)))
        prompt = self.build_prompt(
            state.record,
            state.instruction,
            knowledge_context_override=state.knowledge_context,
            compact_level=compact_level,
        )
        if state.evidence:
            evidence_limit = (20, 10, 6)[compact_level]
            evidence_text_limit = (6000, 3000, 1500)[compact_level]
            prompt += (
                "\n\n多 Agent 证据汇总（仅可用于组织表达，不能替代结构化结果）：\n"
                + self._truncate_prompt_text(
                    json.dumps(
                        self._compact_evidence(state.evidence[:evidence_limit]),
                        ensure_ascii=False,
                        indent=2,
                    ),
                    evidence_text_limit,
                )
            )
        if state.memory_context:
            memory_limit = (4000, 1600, 800)[compact_level]
            prompt += "\n\n" + self._truncate_prompt_text(
                state.memory_context, memory_limit
            )
        review_outputs = self._review_outputs(state)
        if review_outputs:
            review_limit = (6000, 3000, 1500)[compact_level]
            prompt += (
                "\n\n审查 Agent 结果（必须遵守其中的警告和后续动作）：\n"
                + self._truncate_prompt_text(
                    json.dumps(review_outputs, ensure_ascii=False, indent=2),
                    review_limit,
                )
            )
        return prompt

    @staticmethod
    def _is_local_provider(provider: ProviderConfig) -> bool:
        base_url = provider.base_url.lower()
        return (
            not provider.requires_api_key
            and provider.protocol == "openai"
            and ("127.0.0.1" in base_url or "localhost" in base_url)
        )

    def _local_token_count(
        self,
        provider: ProviderConfig,
        prompt: str,
        state: ReportState,
    ) -> int | None:
        """Ask llama.cpp for the exact token count before generation."""

        state.check_cancelled()
        base_url = provider.base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        url = base_url + "/tokenize"
        request = urllib.request.Request(
            url,
            data=json.dumps({"content": prompt}, ensure_ascii=False).encode("utf-8"),
            headers={"content-type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                request, timeout=min(self.connect_timeout, 5.0)
            ) as response:
                data = json.loads(response.read().decode("utf-8"))
            tokens = data.get("tokens")
            return len(tokens) if isinstance(tokens, list) else None
        except Exception:  # noqa: BLE001 - preflight must not block fallback providers
            return None

    def _fit_local_prompt(
        self,
        provider: ProviderConfig,
        prompt: str,
        state: ReportState,
    ) -> tuple[str, int | None]:
        """Keep local prompts below the context budget without enlarging VRAM use."""

        token_count = self._local_token_count(provider, prompt, state)
        if token_count is None or token_count <= _LOCAL_PROMPT_BUDGET:
            return prompt, token_count

        candidate = prompt
        candidate_tokens = token_count
        # The head/tail trim preserves the system instructions and final safety
        # notes while the structured payload has already been compacted above.
        for _ in range(7):
            state.check_cancelled()
            ratio = max(0.35, _LOCAL_PROMPT_BUDGET / max(candidate_tokens, 1) * 0.92)
            char_limit = max(5000, int(len(candidate) * ratio))
            candidate = self._truncate_prompt_text(candidate, char_limit)
            candidate_tokens = self._local_token_count(provider, candidate, state)
            if candidate_tokens is None or candidate_tokens <= _LOCAL_PROMPT_BUDGET:
                return candidate, candidate_tokens
        return candidate, candidate_tokens

    @staticmethod
    def _compact_evidence(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
        fields = ("agent", "claim", "value", "note", "warnings")
        compact = []
        for item in evidence:
            if not isinstance(item, Mapping):
                continue
            compact.append({key: item[key] for key in fields if key in item})
        return compact

    def _request_report(
        self,
        provider: ProviderConfig,
        key: str,
        model: str,
        prompt: str,
        state: ReportState,
        *,
        agent: str | None = None,
    ) -> str:
        state.check_cancelled()
        if provider.protocol == "anthropic":
            payload = {
                "model": model,
                "max_tokens": self._max_output_tokens(provider, model),
                "temperature": 0.2,
                "stream": True,
                "messages": [{"role": "user", "content": prompt}],
            }
            headers = {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "accept": "text/event-stream",
            }
            url = chat_endpoint(provider.base_url, "anthropic")
        else:
            payload = {
                "model": model,
                "temperature": 0.2,
                "max_tokens": self._max_output_tokens(provider, model),
                "stream": True,
                "messages": [
                    {
                        "role": "system",
                        "content": "你是严谨的心脏风险数据分析助手，只能根据提供的统计结果进行解释，不得编造诊疗结论。",
                    },
                    {"role": "user", "content": prompt},
                ],
            }
            headers = {
                "content-type": "application/json",
                "accept": "text/event-stream",
            }
            if key:
                headers["Authorization"] = f"Bearer {key}"
            url = chat_endpoint(provider.base_url, "openai")
        apply_reasoning(payload, provider, model)
        if self._is_local_provider(provider):
            payload.update(repeat_penalty=1.1, repeat_last_n=256)
        request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.connect_timeout) as response:
                self._set_read_timeout(response, self.read_timeout)
                streamed, body = self._read_response(
                    response,
                    state,
                    provider.protocol,
                    agent=agent,
                )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise AIReportError(f"{provider.name} API 请求失败（HTTP {exc.code}）：{detail}") from exc
        except TimeoutError as exc:
            raise AIReportError(f"{provider.name} API 请求超时：{exc}") from exc
        except (urllib.error.URLError, OSError, HTTPException) as exc:
            raise AIReportError(f"无法连接 {provider.name} API：{exc}") from exc
        state.check_cancelled()
        if streamed:
            return self._normalize_markdown(body)
        try:
            data = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise AIReportError("API 返回内容不是有效 JSON。") from exc
        self._check_finish_reason(data, state, agent)
        return self._normalize_markdown(self._extract_text(data, provider.protocol))

    @classmethod
    def _max_output_tokens(cls, provider: ProviderConfig, model: str) -> int:
        if cls._is_local_provider(provider):
            return _LOCAL_OUTPUT_TOKENS
        # Reasoning models may spend the output budget on hidden reasoning and
        # leave no final answer for the report parser.
        if "reasoner" in (model or "").lower() or "reasoning" in (model or "").lower():
            return 8192
        return 4096 if provider.protocol == "anthropic" else 3072

    def _run_orchestration(
        self,
        record,
        instruction: str,
        *,
        provider: ProviderConfig,
        api_key: str,
        selected_model: str | None,
        safety_mode: str,
        safety_strength: int,
        task_id: str | None = None,
        cancel_requested=None,
        progress_callback=None,
    ):
        record = self._focus_record(record, instruction)
        state = ReportState(
            record=record,
            instruction=instruction,
            cancel_requested=cancel_requested,
            progress_callback=progress_callback,
        )
        if task_id:
            state.metadata["task_id"] = task_id

        def validate(current):
            if not isinstance(record.parameters, Mapping):
                raise ValueError("报告参数必须是对象")
            current.payload = {
                "title": record.title,
                "kind": record.kind_label,
                "metrics": [m.label for m in record.metrics],
                "highlights": [h.title for h in record.highlights],
            }
            if not record.title:
                raise ValueError("报告标题为空")
            current.metadata["task_fingerprint"] = LongTermMemory.fingerprint(record)
            current.metadata["task_type"] = LongTermMemory.task_type(record)

        def retrieve(current):
            self.knowledge_base = self._get_knowledge_base()
            query = self._build_retrieval_query(record, instruction)
            current.knowledge_context = self.knowledge_base.format_context(
                query, top_k=self.retrieval_top_k
            )
            status = self.knowledge_base.retrieval_status
            degradation = []
            if status.get("vector_backend") == "hash_fallback":
                degradation.append("BGE 向量不可用，当前使用哈希向量回退")
            if status.get("reranker_backend") == "LocalReranker_fallback":
                degradation.append("BGE 重排器不可用，当前使用本地规则重排")
            if degradation:
                current.knowledge_context = (
                    "[检索降级提示] " + "；".join(degradation) + "；"
                    "请降低对语义召回结果的信任。\n\n" + current.knowledge_context
                )

        def recall_experience(current):
            store = self._get_memory_store()
            if store is None or not getattr(store, "enabled", True):
                return ""
            try:
                current.memory_context = store.format_context(
                    task_fingerprint=current.metadata["task_fingerprint"],
                    task_type=current.metadata["task_type"],
                )
            except Exception as exc:  # noqa: BLE001 - memory must not block reports
                current.metadata["memory_error"] = str(exc)
                current.memory_context = ""
            return current.memory_context

        def metric_worker(current, metric_name):
            current.check_cancelled()
            matches = [m for m in record.metrics if metric_name in m.label]
            if not matches:
                return
            return AgentArtifact(
                agent=f"{metric_name}分析 Agent",
                claims=[
                    {
                        "claim": matches[0].label,
                        "value": matches[0].value,
                        "note": matches[0].note,
                    }
                ],
                evidence_refs=[f"metrics[{record.metrics.index(matches[0])}]"],
            )

        def aggregate(current):
            evidence = []
            for node in metric_nodes:
                artifact = current.get_artifact(node.name)
                if isinstance(artifact, AgentArtifact):
                    item = artifact.to_dict()
                    if len(artifact.claims) == 1:
                        item.update(artifact.claims[0])
                    evidence.append(item)
                elif isinstance(artifact, dict):
                    evidence.append(artifact)
            current.evidence = sorted(evidence, key=lambda item: item["agent"])

        def statistical_review_worker(current):
            return statistical_review(current.record)

        def citation_safety_review_worker(current):
            return citation_safety_review(
                instruction=instruction,
                knowledge_context=current.knowledge_context,
                evidence=current.evidence,
            )

        advanced = (
            isinstance(record.parameters, Mapping)
            and has_statistical_sections(record.parameters)
        )
        metric_names = tuple(
            name
            for name in ("阳性率", "年龄", "血压", "心率", "胆固醇", "比较")
            if any(name in metric.label for metric in record.metrics)
        )
        metric_nodes = [
            GraphNode(
                f"{name}分析 Agent",
                lambda current, metric_name=name: metric_worker(current, metric_name),
                depends_on=("数据校验 Agent",),
            )
            for name in metric_names
        ]
        graph = ReportOrchestrator(
            [
                GraphNode("数据校验 Agent", validate, max_retries=0),
                GraphNode(
                    "知识检索 Agent",
                    retrieve,
                    depends_on=("数据校验 Agent",),
                    optional=True,
                    condition=lambda _state: self.retrieval_enabled,
                ),
                GraphNode(
                    "经验检索 Agent",
                    recall_experience,
                    depends_on=("数据校验 Agent",),
                    optional=True,
                    condition=lambda _state: self.memory_enabled,
                ),
                GraphNode(
                    "证据汇聚 Agent",
                    aggregate,
                    depends_on=("知识检索 Agent",) + tuple(node.name for node in metric_nodes),
                ),
                GraphNode(
                    "统计审查 Agent",
                    statistical_review_worker,
                    depends_on=("证据汇聚 Agent",),
                    condition=lambda current: needs_statistical_review(current.record.parameters),
                ),
                GraphNode(
                    "引用与安全审查 Agent",
                    citation_safety_review_worker,
                    depends_on=("证据汇聚 Agent", "知识检索 Agent"),
                ),
                *metric_nodes,
                *self._writing_nodes(
                    provider, api_key, selected_model, advanced, safety_mode, safety_strength
                ),
            ]
        )
        return graph.run(state)

    def _writing_nodes(
        self,
        provider: ProviderConfig,
        api_key: str,
        selected_model: str | None,
        advanced: bool,
        safety_mode: str,
        safety_strength: int,
    ) -> list[GraphNode]:
        draft = "报告写作 Agent"
        draft_review = "初稿审查 Agent"
        plan = "修订规划 Agent"
        rewrite = "报告修订 Agent"
        rewrite_review = "修订复审 Agent"

        def write(current, *, revision=False):
            name = rewrite if revision else draft
            model = provider.report_model(selected_model, advanced=advanced and not revision)
            current.metadata.setdefault("models_used", []).append(model)
            current.report_progress(
                kind="model_selected", agent=name, model=model,
                completed=current.metadata["completed_agents"],
                total=current.metadata["total_agents"],
            )

            def compose_prompt(compact_level: int) -> str:
                prompt = self._writer_prompt(current, compact_level=compact_level)
                if not revision:
                    return prompt
                actions = "\n".join(f"- {action}" for action in current.get_artifact(plan))
                draft_limit = (12000, 5000, 2500)[compact_level]
                prompt += (
                    "\n\n请根据以下审查意见重写完整报告，保持结构化数据原值。"
                    f"\n{self._truncate_prompt_text(actions, (3000, 1500, 800)[compact_level])}"
                    "\n\n待修订草稿\n"
                    f"{self._truncate_prompt_text(str(current.get_artifact(draft)), draft_limit)}"
                )
                return prompt

            prompt = compose_prompt(0)
            prompt_tokens = None
            if self._is_local_provider(provider):
                for compact_level in (0, 1, 2):
                    prompt = compose_prompt(compact_level)
                    prompt, prompt_tokens = self._fit_local_prompt(
                        provider, prompt, current
                    )
                    if prompt_tokens is None or prompt_tokens <= _LOCAL_PROMPT_BUDGET:
                        break
            current.report_progress(
                kind="prompt_built",
                agent=name,
                prompt_chars=len(prompt),
                prompt_tokens=prompt_tokens,
            )
            return self._request_report(
                provider,
                api_key,
                model,
                prompt,
                current,
                agent=name,
            )

        def audit(current, name):
            return review_draft(
                current.get_artifact(name),
                current.knowledge_context,
                safety_mode=safety_mode,
                safety_strength=safety_strength,
                expected_topic="聚类" if current.record.kind_label == "无监督分群" else "",
                generation_issues=tuple(current.metadata.get("generation_issues", {}).get(name, ())),
                clustering_results=current.record.parameters.get("无监督分群"),
            )

        def finalize(current):
            name = draft
            review = current.get_artifact(draft_review)
            revised_review = current.get_artifact(rewrite_review)
            notes = self._audit_notes(current)
            if revised_review is not None and revised_review.severity < review.severity:
                name, review = rewrite, revised_review
            if current.results[rewrite].status == "degraded":
                notes.append("自动修订请求失败，已保留初稿的审查结果。")
            text = current.get_artifact(name)
            if review.quality_issues:
                fallback = self._clustering_summary(current.record) if current.record.kind_label == "无监督分群" else ""
                if not fallback:
                    raise AIReportError("报告质量检查未通过：" + "；".join(review.quality_issues) + " 请重新生成或切换模型后重试。")
                text = fallback
                notes.append("模型解释未通过生成质量审查，已使用当前计算结果生成结构化摘要；未采用模型中的错误或重复内容。")
                review = review_draft(text, current.knowledge_context, safety_mode=safety_mode, safety_strength=safety_strength)
            if any(review.severity):
                notes.append("最终稿仍有引用或安全审查问题，需要人工复核。")
            current.report_text = finalize_report(
                text,
                current.knowledge_context,
                audit_notes=notes,
                risk_categories=review.risk_categories,
                safety_mode=safety_mode,
                safety_strength=safety_strength,
            )

        return [
            GraphNode(
                draft,
                write,
                depends_on=(
                    "统计审查 Agent",
                    "引用与安全审查 Agent",
                    "经验检索 Agent",
                ),
            ),
            GraphNode(draft_review, lambda state: audit(state, draft), depends_on=(draft,)),
            GraphNode(
                plan,
                lambda state: state.get_artifact(draft_review).revision_actions(),
                depends_on=(draft_review,),
                condition=lambda state: state.get_artifact(draft_review).requires_revision,
            ),
            GraphNode(
                rewrite,
                lambda state: write(state, revision=True),
                depends_on=(plan,),
                condition=lambda state: state.get_artifact(plan) is not None,
                optional=True,
            ),
            GraphNode(
                rewrite_review,
                lambda state: audit(state, rewrite),
                depends_on=(rewrite,),
                condition=lambda state: state.results[rewrite].status == "completed",
            ),
            GraphNode("报告定稿", finalize, depends_on=(rewrite_review,)),
        ]

    @staticmethod
    def _review_outputs(state: ReportState) -> list[dict]:
        outputs = []
        for name in ("统计审查 Agent", "引用与安全审查 Agent"):
            artifact = state.get_artifact(name)
            if isinstance(artifact, AgentArtifact):
                outputs.append(
                    {
                        "agent": artifact.agent,
                        "claims": artifact.claims[:8],
                        "warnings": artifact.warnings[:8],
                        "next_actions": artifact.next_actions[:8],
                    }
                )
        return outputs

    @staticmethod
    def _audit_notes(state: ReportState) -> list[str]:
        notes = []
        for name in ("统计审查 Agent", "引用与安全审查 Agent"):
            artifact = state.get_artifact(name)
            if isinstance(artifact, AgentArtifact):
                notes.extend(f"{name}：{warning}" for warning in artifact.warnings)
        return notes

    def _persist_memory(
        self,
        state: ReportState | None,
        *,
        provider: ProviderConfig,
        success: bool,
        error: str | None = None,
    ) -> None:
        """Persist a bounded task summary without storing report contents or keys."""

        if state is None:
            return
        store = self._get_memory_store()
        if store is None or not getattr(store, "enabled", True):
            return
        record = state.record
        lessons: list[str] = []
        for name in ("统计审查 Agent", "引用与安全审查 Agent"):
            artifact = state.get_artifact(name)
            if not isinstance(artifact, AgentArtifact):
                continue
            lessons.extend(str(item) for item in artifact.warnings[:4])
            lessons.extend(str(item) for item in artifact.next_actions[:4])
        if error:
            lessons.append(f"本次任务未完成：{error[:300]}")
        if success and not lessons:
            lessons.append("报告生成与审查流程完成，未记录新增审查警告。")
        summary = self._task_summary(record)
        metadata = {
            "provider": provider.name,
            "models": list(dict.fromkeys(state.metadata.get("models_used", []))),
            "elapsed_ms": round(float(state.metadata.get("elapsed_ms", 0.0)), 2),
            "wave_count": len(state.metadata.get("waves", [])),
            "agent_statuses": {
                name: result.status for name, result in state.results.items()
            },
        }
        if state.metadata.get("task_id"):
            metadata["task_id"] = state.metadata["task_id"]
        if state.metadata.get("memory_error"):
            metadata["memory_error"] = str(state.metadata["memory_error"])
        try:
            store.remember_task(
                task_fingerprint=state.metadata.get(
                    "task_fingerprint", LongTermMemory.fingerprint(record)
                ),
                task_type=state.metadata.get("task_type", LongTermMemory.task_type(record)),
                summary=summary,
                lessons=tuple(dict.fromkeys(lessons))[:12],
                metadata=metadata,
                success=success,
            )
            for lesson in tuple(dict.fromkeys(lessons))[:6]:
                store.record_experience(
                    task_type=state.metadata.get(
                        "task_type", LongTermMemory.task_type(record)
                    ),
                    signal="历史任务审查反馈",
                    recommendation=lesson,
                    evidence={"provider": provider.name, "success": success},
                    confidence=0.75 if success else 0.55,
                )
        except Exception as exc:  # noqa: BLE001 - memory is an optional side effect
            state.metadata["memory_error"] = str(exc)

    @staticmethod
    def _task_summary(record: Any) -> str:
        metrics = [str(getattr(item, "label", "")) for item in getattr(record, "metrics", ())]
        sections = list(getattr(record, "parameters", {}) or {})
        summary = (
            f"{getattr(record, 'title', '')}；任务类型：{getattr(record, 'kind_label', '')}；"
            f"数据集：{getattr(record, 'dataset_name', '')}；"
            f"样本量：{getattr(record, 'trajectory_count', '')}；"
            f"分析节：{', '.join(str(item) for item in sections[:12])}"
        )
        if metrics:
            summary += f"；关键指标：{', '.join(metrics[:8])}"
        return summary[:2000]

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat()
        if isinstance(value, Mapping):
            return {str(key): AIReportService._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [AIReportService._json_safe(item) for item in value]
        if isinstance(value, (str, int, float, bool)) or value is None:
            return value
        return str(value)

    @classmethod
    def _serialize_record(cls, record: Any) -> dict[str, Any]:
        return {
            "title": str(getattr(record, "title", "")),
            "kind_label": str(getattr(record, "kind_label", "")),
            "dataset_name": str(getattr(record, "dataset_name", "")),
            "created_at": cls._json_safe(getattr(record, "created_at", "")),
            "trajectory_count": int(getattr(record, "trajectory_count", 0) or 0),
            "group_count": int(getattr(record, "group_count", 0) or 0),
            "metrics": [
                {
                    "label": str(getattr(item, "label", "")),
                    "value": str(getattr(item, "value", "")),
                    "note": str(getattr(item, "note", "")),
                }
                for item in getattr(record, "metrics", ())
            ],
            "highlights": [
                {
                    "title": str(getattr(item, "title", "")),
                    "detail": str(getattr(item, "detail", "")),
                }
                for item in getattr(record, "highlights", ())
            ],
            "parameters": cls._json_safe(getattr(record, "parameters", {})),
        }

    @staticmethod
    def _deserialize_record(payload: Mapping[str, Any]) -> Any:
        created_at = payload.get("created_at", "")
        if isinstance(created_at, str):
            try:
                created_at = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
            except ValueError:
                pass
        return SimpleNamespace(
            title=str(payload.get("title", "")),
            kind_label=str(payload.get("kind_label", "")),
            dataset_name=str(payload.get("dataset_name", "")),
            created_at=created_at,
            trajectory_count=int(payload.get("trajectory_count", 0) or 0),
            group_count=int(payload.get("group_count", 0) or 0),
            metrics=tuple(SimpleNamespace(**item) for item in payload.get("metrics", [])),
            highlights=tuple(SimpleNamespace(**item) for item in payload.get("highlights", [])),
            parameters=dict(payload.get("parameters", {})),
        )

    @staticmethod
    def _serialize_provider(provider: ProviderConfig) -> dict[str, Any]:
        return {
            "name": provider.name,
            "protocol": provider.protocol,
            "base_url": provider.base_url,
            "default_model": provider.default_model,
            "models": list(provider.models),
            "analysis_model": provider.analysis_model,
            "requires_api_key": provider.requires_api_key,
            "reasoning_effort": provider.reasoning_effort,
        }

    @staticmethod
    def _deserialize_provider(payload: Mapping[str, Any]) -> ProviderConfig:
        return ProviderConfig(
            str(payload.get("name", "")),
            str(payload.get("protocol", "openai")),
            str(payload.get("base_url", "")),
            str(payload.get("default_model", "")),
            tuple(str(item) for item in payload.get("models", [])),
            payload.get("analysis_model"),
            bool(payload.get("requires_api_key", True)),
            str(payload.get("reasoning_effort", "auto")),
        )

    def enqueue_report(
        self,
        record: Any,
        provider: ProviderConfig,
        *,
        model: str | None = None,
        instruction: str = "",
        safety_mode: str | None = None,
        safety_strength: int | None = None,
        priority: int = 0,
        delay_s: float = 0.0,
        task_id: str | None = None,
    ) -> str:
        """Enqueue a report request; the API key is deliberately excluded."""

        queue = self.task_queue or get_shared_task_queue()
        security = load_security_settings()
        payload = {
            "record": self._serialize_record(record),
            "provider": self._serialize_provider(provider),
            "model": model,
            "instruction": instruction,
            "safety_mode": safety_mode or str(security["mode"]),
            "safety_strength": security["strength"] if safety_strength is None else safety_strength,
        }
        return queue.enqueue(
            "ai_report",
            payload,
            priority=priority,
            delay_s=delay_s,
            task_id=task_id,
        )

    def process_next_queued_report(
        self,
        api_key_resolver: Callable[[str], str] | None = None,
        *,
        worker_id: str | None = None,
        progress_callback: Callable[[dict], None] | None = None,
        cancel_requested: Callable[[], bool] | None = None,
        lease_s: float = 300.0,
        max_attempts: int = 3,
    ) -> str | None:
        """Claim and execute one queued report, returning its generated text."""

        queue = self.task_queue or get_shared_task_queue()
        owner = worker_id or f"report-worker-{os.getpid()}-{uuid4().hex}"
        task = queue.claim(owner, lease_s=lease_s, max_attempts=max_attempts)
        if task is None:
            return None
        try:
            if task.kind != "ai_report":
                raise AIReportError(f"未知的报告队列任务类型：{task.kind}")
            payload = task.payload
            provider = self._deserialize_provider(payload["provider"])
            resolver = api_key_resolver or self.api_key_from_env
            api_key = resolver(provider.name)
            with queue.keep_lease(task.id, owner, lease_s=lease_s) as check_lease:
                def cancelled() -> bool:
                    check_lease()
                    return bool(cancel_requested and cancel_requested())

                report = self.generate(
                    self._deserialize_record(payload["record"]),
                    provider,
                    api_key,
                    payload.get("model"),
                    payload.get("instruction", ""),
                    cancel_requested=cancelled,
                    progress_callback=progress_callback,
                    safety_mode=payload.get("safety_mode"),
                    safety_strength=payload.get("safety_strength"),
                    task_id=task.id,
                )
                check_lease()
                queue.ack(task.id, owner, result={"report": report, "provider": provider.name})
            return report
        except QueueOwnershipError as exc:
            raise AIReportError(f"队列报告任务租约失效：{exc}") from exc
        except Exception as exc:  # noqa: BLE001 - queue boundary records failures
            try:
                queue.fail(task.id, owner, str(exc))
            except QueueOwnershipError as lease_error:
                raise AIReportError(f"队列报告任务租约失效：{lease_error}；原错误：{exc}") from exc
            if isinstance(exc, AIReportError):
                raise
            raise AIReportError(f"队列报告任务执行失败：{exc}") from exc

    @staticmethod
    def _normalize_markdown(text: str) -> str:
        """Remove accidental outer Markdown code fences from provider output."""
        value = text.strip()
        if value.startswith("```") and value.endswith("```"):
            lines = value.splitlines()
            if len(lines) >= 2:
                value = "\n".join(lines[1:-1]).strip()
        return value

    @staticmethod
    def _set_read_timeout(response, timeout: float) -> None:
        try:
            socket = response.fp.raw._sock
        except AttributeError:
            return
        if socket is None:
            return
        try:
            socket.settimeout(timeout)
        except OSError:
            return

    @staticmethod
    def _check_finish_reason(data: dict, state: ReportState, agent: str | None) -> None:
        choices = data.get("choices") or []
        reason = choices[0].get("finish_reason") if choices else None
        stop_reason = data.get("stop_reason") or (data.get("delta") or {}).get("stop_reason")
        if reason == "length" or stop_reason == "max_tokens":
            state.metadata.setdefault("generation_issues", {}).setdefault(agent, []).append(
                "报告达到输出长度上限而被截断。请缩短内容，完整回答用户问题。"
            )

    @staticmethod
    def _read_response(
        response,
        state: ReportState,
        protocol: str,
        *,
        agent: str | None,
    ) -> tuple[bool, bytes | str]:
        headers = getattr(response, "headers", None)
        content_type = str(headers.get("Content-Type", "")) if headers else ""
        if "text/event-stream" not in content_type.lower():
            return False, AIReportService._read_body(response, state)
        return True, AIReportService._read_sse(response, state, protocol, agent=agent)

    @staticmethod
    def _read_sse(
        response,
        state: ReportState,
        protocol: str,
        *,
        agent: str | None,
    ) -> str:
        read = getattr(response, "read1", None) or response.read
        buffer = bytearray()
        parts: list[str] = []
        reasoning_parts: list[str] = []
        error_messages: list[str] = []
        received_chars = 0
        next_repeat_check = 128
        repeated = False

        def consume_line(line: bytes) -> None:
            nonlocal received_chars, next_repeat_check, repeated
            line = line.lstrip(b"\xef\xbb\xbf")
            if not line.startswith(b"data:"):
                return
            payload = line[5:].strip()
            if not payload or payload == b"[DONE]":
                return
            try:
                event = json.loads(payload.decode("utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError):
                return
            error = event.get("error")
            if isinstance(error, Mapping):
                message = error.get("message") or error.get("detail") or error
                error_messages.append(str(message))
                return
            if event.get("type") == "error":
                error_messages.append(
                    str(event.get("message") or event.get("detail") or event)
                )
                return
            AIReportService._check_finish_reason(event, state, agent)
            reasoning = AIReportService._stream_reasoning_fragment(event, protocol)
            if reasoning:
                reasoning_parts.append(reasoning)
            fragment = AIReportService._stream_fragment(event, protocol)
            if not fragment:
                return
            parts.append(fragment)
            received_chars += len(fragment)
            if received_chars >= next_repeat_check:
                repeated = repetition_start("".join(parts)[-4096:]) is not None
                next_repeat_check = received_chars + 128
            state.report_progress(
                kind="model_chunk",
                agent=agent,
                chars=received_chars,
            )

        while True:
            state.check_cancelled()
            chunk = read(_READ_CHUNK)
            if not chunk:
                break
            buffer.extend(chunk)
            while b"\n" in buffer:
                line, _, remainder = buffer.partition(b"\n")
                buffer = bytearray(remainder)
                consume_line(line.rstrip(b"\r"))
                if repeated:
                    break
            if repeated:
                break
        if buffer:
            consume_line(bytes(buffer).rstrip(b"\r"))
        text = "".join(parts).strip()
        if error_messages:
            detail = "；".join(dict.fromkeys(error_messages))[:500]
            raise AIReportError(f"云端 API 流式响应错误：{detail}")
        if not text:
            if reasoning_parts:
                raise AIReportError(
                    "云端模型只返回了推理过程，没有最终报告文本；"
                    "请提高模型输出上限或切换非推理模型。"
                )
            raise AIReportError("API 流式响应未包含报告文本。")
        return text

    @staticmethod
    def _stream_fragment(data: dict[str, Any], protocol: str) -> str:
        if protocol == "anthropic":
            if data.get("type") != "content_block_delta":
                return ""
            delta = data.get("delta") or {}
            return str(delta.get("text") or "")
        choices = data.get("choices") or []
        if not choices:
            return ""
        choice = choices[0] or {}
        delta = choice.get("delta") or {}
        content = delta.get("content", choice.get("text", ""))
        if content is None:
            message = choice.get("message") or {}
            content = message.get("content", "")
        if isinstance(content, list):
            return "".join(
                str(item.get("text") or item.get("content") or "")
                for item in content
                if isinstance(item, Mapping)
            )
        return str(content or "")

    @staticmethod
    def _stream_reasoning_fragment(data: dict[str, Any], protocol: str) -> str:
        if protocol == "anthropic":
            delta = data.get("delta") or {}
            return str(delta.get("thinking") or "")
        choices = data.get("choices") or []
        if not choices:
            return ""
        choice = choices[0] or {}
        delta = choice.get("delta") or {}
        return str(delta.get("reasoning_content") or delta.get("reasoning") or "")

    @staticmethod
    def _read_body(response, state: ReportState) -> bytes:
        """Read the response body, checking for cancellation between chunks."""
        if state.cancel_requested is None:
            return response.read()
        read = getattr(response, "read1", None) or response.read
        buffer = bytearray()
        while True:
            state.check_cancelled()
            chunk = read(_READ_CHUNK)
            if not chunk:
                return bytes(buffer)
            buffer.extend(chunk)

    @staticmethod
    def _raise_if_cancelled(cancel_requested: Callable[[], bool] | None):
        if cancel_requested is not None and cancel_requested():
            raise AIReportCancelled("AI 报告生成已取消。")

    @staticmethod
    def _extract_text(data: dict, protocol: str) -> str:
        if protocol == "anthropic":
            blocks = data.get("content") or []
            text = "\n".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        else:
            choices = data.get("choices") or [{}]
            message = choices[0].get("message") or {}
            text = message.get("content", "")
            if isinstance(text, list):
                text = "".join(
                    str(item.get("text") or item.get("content") or "")
                    for item in text
                    if isinstance(item, Mapping)
                )
            if not text:
                text = data.get("output_text") or data.get("text") or ""
        if not isinstance(text, str):
            text = str(text or "")
        if not text.strip():
            raise AIReportError("API 已返回，但未找到报告文本。")
        return text.strip()

    @staticmethod
    def api_key_from_env(provider_name: str) -> str:
        return env_api_key(provider_name)
