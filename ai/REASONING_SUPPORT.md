# 报告模型的推理档位

核对日期：2026-11-30。设置页的「推理档位」与「报告安全 / 安全对齐强度」分别保存。
默认使用「模型默认」，不覆盖服务端的思考开关或 effort。

## 协议与模型能力

| 模型 | 可选控制 | 实际请求 |
| --- | --- | --- |
| GPT-4o、GPT-4.1 等普通模型 | 模型默认 | 不添加推理字段 |
| GPT-5 / mini / nano | minimal / low / medium / high | `reasoning_effort` |
| GPT-5.1 | none / low / medium / high | `reasoning_effort` |
| GPT-5.2、GPT-5.4、GPT-5.5 | none / low / medium / high / xhigh | `reasoning_effort` |
| GPT-6 Astra、GPT-6.1 Sol、GPT-6.2 Astra/Sol | low / medium / high / xhigh / max | `reasoning_effort` |
| o1 / o3 / o3-mini / o4-mini | low / medium / high | `reasoning_effort` |
| Claude 3.7 Sonnet、Claude 4 / 4.1 / 4.5 系列 | 关闭，或 1,024 / 4,096 / 8,192 token 预算 | `thinking.type` + `thinking.budget_tokens` |
| Claude Sonnet/Opus 4.6 | 关闭 / low / medium / high / max | `thinking.type=adaptive` + `output_config.effort` |
| Claude Opus 4.7 / 4.8 | 关闭 / low / medium / high / xhigh / max | 同上，不发送旧版 budget_tokens |
| DeepSeek V4.1-Flash（API ID `deepseek-flash`）/ V4-Pro（`deepseek-v4-pro`） | 关闭 / low / high / max | `thinking.type` + `reasoning_effort` |
| Kimi K3 | low / high / max | 仅 `reasoning_effort`，不发送 thinking |
| Kimi K2.5 / K2.6、GLM 4.5–5.1 | 关闭 / 开启 | 仅 `thinking.type` |
| GLM 5.2 | 关闭 / high / max | `thinking.type` + `reasoning_effort` |
| GLM 5.3 | low / high / max | 同上，不允许关闭 |
| 豆包 Seed 1.6-251015、已核验的 Seed 2.0 / 2.1 | 关闭 / low / medium / high | `thinking.type` + `reasoning_effort` |
| 豆包 Seed 1.6-250615 | 关闭 / 开启 | 不发送 effort |
| 本地 Qwen2.5、旧版 Moonshot/GLM/豆包、未知模型和 ep- 接入点别名 | 模型默认 | 无已核验的调档协议，不猜测参数 |

能力以 `reasoning.py` 中的明确模型 ID 与日期快照匹配为准。仅兼容 OpenAI 协议不等于支持 OpenAI 的推理档位。Claude 使用 Anthropic 协议；其他模型的本次适配使用 OpenAI Chat Completions 协议。模型服务是否仍然在账号中可用，应使用「获取模型」确认。

## 预算和兼容处理

- Claude 手动预算的低/中/高是本应用的预算预设，不是 Anthropic 官方 effort 档位；界面直接显示 token 数。总输出上限至少为思考预算 + 4,096，留出报告正文空间。
- 显式开启其他推理档位时，低/中/开启的总输出上限至少 16,384，高/极高/最高至少 32,768。预算是上限，实际消费由模型决定；档位本身不承诺固定 token 数。
- 已知默认可能思考的 Chat 模型也预留 16,384 总输出额度；Claude 的「模型默认」不额外开启思考。
- OpenAI 推理模型使用 `max_completion_tokens`；豆包可调档模型使用该字段统一限制思考与回答。
- 去掉 OpenAI 推理模型、Claude 思考模型和 DeepSeek/Kimi 相关的固定低温设置，避免不支持的采样参数。Kimi K2.x 显式切换时使用官方规定的温度：思考 1.0、非思考 0.6。
- 报告生成、结构化请求、设置页测试连接共用适配逻辑；测试连接因此也会验证当前档位。队列任务会保留档位，旧任务默认 auto。
- 切换到不支持当前档位的模型/协议时，界面恢复「模型默认」。自动选择模型时，按实际写作/修订模型分别适配，不给不支持的模型发送额外字段。
- 服务网关可能限制模型参数；本地测试只模拟 HTTP 请求，不代表对各供应商进行了付费在线验证。

## 官方来源

- [OpenAI 推理模型](https://developers.openai.com/api/docs/guides/reasoning)
- [OpenAI Chat Completions 参数](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [GPT-5](https://developers.openai.com/api/docs/models/gpt-5)、[GPT-5.1](https://developers.openai.com/api/docs/models/gpt-5.1)、[GPT-5.2](https://developers.openai.com/api/docs/models/gpt-5.2)、[GPT-6.1 Sol](https://developers.openai.com/api/docs/models/gpt-6.1-sol)
- [Claude 思考模式](https://platform.claude.com/docs/en/build-with-claude/thinking)、[手动思考预算](https://platform.claude.com/docs/en/build-with-claude/extended-thinking)、[Effort](https://platform.claude.com/docs/en/build-with-claude/effort)
- [DeepSeek 思考模式](https://api-docs.deepseek.com/guides/thinking_mode/)
- [DeepSeek API 模型列表](https://api-docs.deepseek.com/api/list-models/)、[V4.1-Flash 发布说明](https://api-docs.deepseek.com/news/news260910/)
- [Kimi 推理强度](https://platform.kimi.com/docs/guide/use-reasoning-effort)、[参数约束](https://platform.kimi.com/docs/api/models-overview)、[Kimi K2.5 官方模型说明](https://huggingface.co/moonshotai/Kimi-K2.5)
- [智谱深度思考](https://docs.bigmodel.cn/cn/guide/capabilities/thinking)
- [火山方舟深度思考](https://docs.volcengine.com/docs/ark/deep-thinking?lang=zh)、[历史模型迁移](https://docs.volcengine.com/docs/ark/model-deprecation-migration-guide?lang=zh)
