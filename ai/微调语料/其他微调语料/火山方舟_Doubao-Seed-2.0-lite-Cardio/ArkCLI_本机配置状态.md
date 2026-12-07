# ArkCLI 本机配置状态

更新时间：2026-11-29 23:1x

- ArkCLI：`1.0.71`（npm 全局 `@volcengine/ark-cli`，原生二进制 `arkcli-windows-amd64.exe`）
- 登录方式：火山 SSO 浏览器登录，状态有效
- 当前 Profile：`platform_cn-beijing_default`（控制台按量）
- 区域：`cn-beijing`；项目：`default`；账号：`2132148410`（root，实名已认证）
- API Key：`ark-****0914`，状态 active
- 余额：100 元

## 目标模型能力

```text
arkcli train finetune capability get --model doubao-seed-2-0-lite --version 260428
→ supported_types: dpo, dpo-lora, grpo, grpo-lora, lora, sft
→ wire: FinetuneLoRA / FinetuneSft
```

## 云产品开通状态

| 云产品 | 状态 | 来源 |
|---|---|---|
| TOS | 已开通（Activated） | `arkcli doctor account` |
| VMP | 未开通 | `arkcli doctor account` |
| KMS | **未开通** | KMS `DescribeKeyrings` 返回 `403 KMS_ServiceNotOpen` |

KMS 未开通是精调任务的硬阻塞：火山方舟用 KMS 托管密钥加密训练数据与精调产物，
未开通时创建任务直接返回 `InvalidKmsTrn`。开通入口：

- <https://console.volcengine.com/kms/region:kms+cn-beijing>
- <https://console.volcengine.com/ark/region:ark+cn-beijing/openManagement?advancedActiveKey=cloudProduct&OpenCloudProductVisible=true>

## 已验证的 CLI 行为

- `--estimate` 可完成上传 + 在线 Token/价格试算，不创建任务、不产生训练费用。
- 任务名含点号会被拒绝；`lora_rank=8` 会被拒绝，`32` 可用。
- `--yes` 跳过上传与提交确认（无人值守），但不会绕过 KMS 校验。
- 该状态下未保存任何 API Key、SSO Token 或其他凭证到本文件。
