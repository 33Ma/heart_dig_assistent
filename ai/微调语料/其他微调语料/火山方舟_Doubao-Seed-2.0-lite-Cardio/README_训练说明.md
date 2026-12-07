# Doubao-Seed-2.0-lite-Cardio：火山方舟 LoRA 微调方案

目标：用火山引擎建议的"小参数量模型 + LoRA"路线，以 `doubao-seed-2-0-lite`（版本 `260428`）为基座，
按 `FinetuneLoRA`（SFT-LoRA）训练心脏风险报告解释模型，产物展示名定为
`Doubao-Seed-2.0-lite-Cardio`。

## 当前状态（2026-11-29 23:1x）

**已提交训练任务 3 次，全部被平台拒绝，卡在同一处账号级前置条件：账号未开通 KMS 服务。**

| 时间 | 任务 ID | 任务名 | 结果 |
|---|---|---|---|
| 22:49 | `mcj-20261129224943-zkvxw` | CardioLoRA2026 | Failed / `InvalidKmsTrn` |
| 22:59 | `mcj-20261129225916-t5txj` | CardioLoRA2026R2 | Failed / `InvalidKmsTrn` |
| 23:07 | `mcj-20261129230720-lrgzx` | Doubao-Seed-2-0-lite-Cardio | Failed / `InvalidKmsTrn` |

平台返回原文：`The KMS service not open yet, please open the service and try again later.`

已用账号 STS 直接调用 KMS `DescribeKeyrings` 复核，返回 `403 KMS_ServiceNotOpen`，
因此不是数据、格式或权限问题，而是**账号在 cn-beijing 区域尚未开通密钥管理服务（KMS）**。
火山方舟的精调产物与训练数据默认用 KMS 托管密钥加密，开通前无法创建精调任务。

### 需要人工完成的一步（一次性、免费）

正确入口是**方舟控制台的"云产品"开通页**，不是 KMS 控制台：

1. 方舟控制台 → 系统管理 → **开通管理**
2. 顶部切到 **云产品** 标签（模型 / 应用组件库 / 云产品 / 订阅套餐）
3. 右上角点 **"一键开通所有云产品"**
4. 弹窗"一键授权开通"里勾选《MCP 云产品一键授权开通相关协议》，点 **"确定开通与授权"**

官方截图见同目录 `官方截图_一键开通云产品.webp`（来源：方舟《精调 SDK 使用指南》前提条件）。
这一步会一并完成 TOS / KMS / TLS / veFaaS 等 11 个云产品的开通和 13 项跨服务授权；
此前查 IAM 时 `ServiceRoleForKMS`、`ServiceRoleForTOSAgent`、`ServiceRoleForVeFaaS`、`ServiceRoleForTLS`
这些服务关联角色都不存在，正是缺了这一步。

直链：<https://console.volcengine.com/ark/region:ark+cn-beijing/openManagement?advancedActiveKey=cloudProduct&OpenCloudProductVisible=true>

> **不要买 KMS 控制台的"开通实例"资源包。**
> 那是**用户密钥管理服务**（原 CustomKeyring 的替代品，2026-08-13 起改为包年包月），
> 卖的是自己建密钥的配额：50 把软件密钥 149 元/月 + 标准性能资源包 650 元/月，**最低约 799 元/月**。
> 方舟精调走的是 ManagedKeyring，不需要这份资源包。KMS 控制台的"开通申请/立即开通"按钮也会把人引到这条付费路径，
> 所以别从 KMS 控制台进。

开通动作本身不产生费用。方舟用的是**平台托管密钥环（ManagedKeyring）**：密钥由方舟创建，
密钥托管费由方舟承担（KMS 计费说明原文"ManagedKeyring 无需用户支付密钥托管费"），
方舟精调安全文档也写明"平台默认密钥…当前不收费"。

需要注意的边界（不是全免费）：

- API 调用按"每地域每月 25,000 次免费"计量，超出约 0.54 元/万次；一次精调任务的 KMS 调用量远低于该额度。
- 只有自己建**用户密钥环（CustomKeyring）**才产生托管费（旧按量价：软件密钥 0.0126 元/个/天，HSM 0.2133 元/个/天），
  方舟里选"私有 KMS 密钥/自定义密钥"才会走这条，别手动建密钥就不会产生。
- KMS 是后付费月结，开通当月的账单可在费用中心按 KMS 产品核对，正常应为 0 元。

开通后重新执行下面"提交命令"即可；三次失败都在创建阶段被拒绝，通常不计训练费，可在账单页复核。

参考：<https://docs.volcengine.com/docs/key-management-system/key-management-billing-description?lang=zh>

### 已经完成的部分

- ArkCLI `1.0.71` 已安装，SSO 登录有效（profile `platform_cn-beijing_default`，区域 `cn-beijing`，项目 `default`）。
- 能力检查通过：`doubao-seed-2-0-lite` / `260428` 支持 `lora`（线协议 `FinetuneLoRA`）。
- 语料已上传到 TOS：桶 `ark-auto-2132148410-cn-beijing-default`，前缀 `mcj-ds/<uuid>/`。
- 在线 Token/价格试算完成：**815,095 tokens，3 epoch，0.04 元/千tokens，合计 97.81 元**。
- 账号可用余额 100 元（`arkcli doctor account`）。训练会占用几乎全部余额，需留意后续推理/部署费用。

## 命名规则（实测）

- Ark 精调**任务名**只接受字母、数字、连字符，**不接受点号**：
  `Doubao-Seed-2.0-lite-Cardio` 会被拒绝（`The specified parameter Name is invalid.`），
  故任务名用 `Doubao-Seed-2-0-lite-Cardio`，完整展示名写进任务 `--description`。
- 训练完成后，用 `models custommodel update <模型ID> --name ...` 把自定义模型名改为
  `Doubao-Seed-2.0-lite-Cardio`；若平台仍拒绝点号，则退回 `Doubao-Seed-2-0-lite-Cardio` 并在模型登记表注明。
- 在线推理时 `model` 字段填**接入点 Endpoint ID**，不要填展示名。

## 已选配置

| 项目 | 值 | 说明 |
|---|---|---|
| 基座模型 | `doubao-seed-2-0-lite` / `260428` | 小参数量 + LoRA |
| 训练方式 | `FinetuneLoRA`（CLI 写作 `--type lora`） | SFT-LoRA |
| epoch | 3 | 平台取值 1–20 |
| learning rate | `3e-5` | 公开最佳实践 1e-5～5e-5 |
| LoRA rank | **32** | 传 8 被平台拒绝（`lora_rank` invalid），32 通过 |
| batch_size | 48 | 平台默认 |
| seq_len | 32768 | 平台默认 |
| warmup_step_rate | 0.05 | 平台默认 |
| save_model_per_epoch | 1 | 平台默认 |
| save_model_limit | 2 | 保留 2 个产物 |
| shuffle seed | 20261129 | 固定可复现 |
| 自动量化导出 | 空 | 训练后再按需 `W4A8C16` 量化 |

## 数据文件

最终 SFT 只用以下三份（PE/Few-shot 提示是扩充任务，不混入训练）：

- `../PE_FewShots_1600条/train_1280条.jsonl`（1280 条）
- `../PE_FewShots_1600条/validation_160条.jsonl`（160 条）
- `../PE_FewShots_1600条/test_160条.jsonl`（160 条，只做内部评价，不上传训练）

格式为 UTF-8 JSONL，每行一个 `messages` 数组（system/user/assistant）。本地校验见
`火山方舟_本地数据校验.json`（PASS，三份共 1600 条，分区互不重叠，重复 0）。
语料为合成候选、`expert_reviewed=false`，不可包装成医学专家审核或临床可用模型。

## 提交命令（KMS 开通后执行）

```text
arkcli train finetune capability get --model doubao-seed-2-0-lite --version 260428

arkcli train finetune create `
  --name "Doubao-Seed-2-0-lite-Cardio" `
  --description "Requested custom model name: Doubao-Seed-2.0-lite-Cardio; corpus PE_FewShots_1600 train1280/val160; LoRA SFT for heart-risk report explanation" `
  --type lora `
  --model doubao-seed-2-0-lite `
  --model-version 260428 `
  --train-file "../PE_FewShots_1600条/train_1280条.jsonl" `
  --validation-file "../PE_FewShots_1600条/validation_160条.jsonl" `
  --epochs 3 --lr 0.00003 --lora-rank 32 `
  --save-model-limit 2 --shuffle-random-seed 20261129 `
  --yes
```

`--yes` 会跳过"上传到 TOS"和"正式提交"两个交互确认，仅用于确认过费用后的无人值守执行。
如需先看费用而不创建任务，把末尾 `--yes` 换成 `--estimate --yes`。

创建后跟踪与取数：

```text
arkcli train finetune watch <job-id>
arkcli train finetune metrics <job-id> --output 训练指标_<job-id>.json
arkcli train finetune logs <job-id> --tail 200
arkcli train finetune list
```

失败/作废任务可在终态后清理（不可恢复）：

```text
arkcli train finetune delete <job-id> --yes
```

## 自动化流水线

`自动化训练流水线.py` 把"KMS 开通之后"的所有步骤串成一条命令：轮询 KMS → 提交精调 →
轮询到终态 → 拉取指标 → 重命名自定义模型 → 写 `训练结果.json` 与日志。
网页上的开通/付款属于账号与支付边界，脚本不会代做。

```powershell
python 自动化训练流水线.py            # 默认 2 epoch（约 65 元）
python 自动化训练流水线.py --epochs 3 # 3 epoch（约 98 元，余额 100）
python 自动化训练流水线.py --dry-run  # 只检查数据与 KMS，不提交
```

日志落在 `训练运行日志/运行日志.log`；任务详情、指标分别存为 `任务详情_<job-id>.json`、
`训练指标_<job-id>.json`。

## 训练完成后的演示链路

1. 看 `train/loss`、`eval/loss` 是否收敛，并确认两个产物中验证集更优者。
2. 用固定 `test_160条.jsonl` 做业务评价：数值一致性、分母/单位、缺失处理、引用支持、
   多轮纠错上下文一致性、严格 JSON 格式、UI 状态解释。
3. `arkcli models custommodel list` 找到产物，`custommodel update <id> --name "Doubao-Seed-2-0-lite-Cardio"`。
4. 量化（`W4A8C16`）只在需要专用模型单元/批量推理时才必须；本项目的产物 `deploy_types=["Shared"]`、
   `inference_types=["token"]`，直接按 token 建接入点即可，无需量化、无需模型单元。
5. 创建在线推理接入点，记录 `Endpoint ID`；在 HeartDig Assistent 的"豆包"配置中填方舟兼容地址、
   API Key 与实际 Endpoint ID。

## 接入 HeartDig Assistent（2026-11-30 完成）

- 接入点：`ep-20261130203249-gdvvt`（Running，按 token 计费，共享推理）
- 自定义模型：`cm-20261130154752-z9v8m`，名称 `Doubao-Seed-2-0-lite-Cardio`（平台拒绝点号）
- 代码改动：
  - `ai/providers.py`：豆包预设置的 `default_model` 与 `analysis_model` 指向该接入点，模型列表首位也是它；
  - `ai/reasoning.py`：该接入点复用豆包推理档位，可发送 `thinking: {"type": "disabled"}`；
  - `ui/settings_page.py`：未保存过模型时直接选中该提供商的默认模型，不再显示"自动选择"。
- 本地 QSettings 已切到：`provider=豆包`、`model=`（空=自动用默认接入点）、`reasoning_effort=none`。
  仍需要在设置页填一次 API Key，或设置环境变量 `DOUBAO_API_KEY`。
- 性能：开启思考单次约 250s；关闭思考冷启动约 32s、热请求约 2s。App 默认读超时 90s，关闭思考即可安全使用。
- 故障处置：接入点曾出现"状态 Running 但请求 90–320s 全部超时"，`infer endpoint stop` + `start` 后恢复；
  期间会返回 `InvalidEndpoint.ClosedEndpoint`，评测中 5/40 条命中该错误。

## 质量与安全边界

- 模型只解释算法输出；概率、分档、特征统计仍由本地算法模块计算。
- 语料中的数值是合成教学条件，不是当前患者真实测量值。
- 不替代诊断、治疗或用药建议；Demo 保留"仅供分析演示，不能作为临床结论"提示。
- 上传前已确认语料为合成内容、无真实个人识别信息；如需对外发布仍需专家抽查。

## 官方参考

- <https://docs.volcengine.com/docs/ark/supervised-fine-tuning-best-practices?lang=zh>
- <https://docs.volcengine.com/docs/ark/multimodal-fine-tuning-data-format?lang=zh>
- 精调安全防护（KMS 依赖）：<https://ark.volcengine.com/region:cn-beijing/docs/fine-tuning-security-protection-overview>
