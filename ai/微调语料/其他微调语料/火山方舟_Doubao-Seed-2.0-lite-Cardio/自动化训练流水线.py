"""Doubao-Seed-2.0-lite-Cardio 自动化训练流水线。

流程：等待 KMS 开通 -> 提交 LoRA 精调 -> 轮询到终态 -> 拉取指标 -> 重命名自定义模型
     -> 写训练结果与日志。网页上的"开通/付款"无法代做（涉及账号与支付），
     但只要 KMS 一开通，本脚本会把余下全部步骤自动跑完。

用法：
    python 自动化训练流水线.py            # 默认 2 epoch（约 65 元，余额 100）
    python 自动化训练流水线.py --epochs 3 # 3 epoch（约 98 元）
    python 自动化训练流水线.py --dry-run  # 只检查环境与 KMS，不提交训练
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import requests

# ---------------------------------------------------------------- 常量配置
HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "PE_FewShots_1600条"
TRAIN_FILE = CORPUS / "train_1280条.jsonl"
VALID_FILE = CORPUS / "validation_160条.jsonl"
LOG_DIR = HERE / "训练运行日志"

ARKCLI = Path(
    os.path.expanduser(
        r"~\AppData\Roaming\npm\node_modules\@volcengine\ark-cli\node_modules"
        r"\@volcengine\ark-cli-win32-x64\bin\arkcli-windows-amd64.exe"
    )
)
STS_PATH = Path(os.path.expanduser(r"~\.arkcli\identities\volc-2132148410\sts.json"))

MODEL_NAME = "doubao-seed-2-0-lite"
MODEL_VERSION = "260428"
JOB_NAME = "Doubao-Seed-2-0-lite-Cardio"
DISPLAY_NAME = "Doubao-Seed-2.0-lite-Cardio"
DESCRIPTION = (
    "Requested custom model name: Doubao-Seed-2.0-lite-Cardio "
    "(dots not allowed in Ark job names); corpus PE_FewShots_1600 train1280/val160; "
    "LoRA SFT for heart-risk report explanation"
)
LR = "0.00003"
LORA_RANK = 32
SEED = "20261129"
SAVE_LIMIT = 2
TERMINAL = {"Completed", "Failed", "Terminated"}
KMS_REGION, KMS_SERVICE, KMS_HOST = "cn-beijing", "kms", "kms.cn-beijing.volcengineapi.com"

LOG_LINES: list[str] = []


def log(msg: str) -> None:
    line = f"[{dt.datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_LINES.append(line)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "运行日志.log").write_text("\n".join(LOG_LINES) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- KMS 探测
def _signed_kms(action: str) -> dict:
    sts = json.loads(STS_PATH.read_text(encoding="utf-8"))
    ak, sk, token = sts["ak"], sts["sk"], sts.get("session_token", "")
    now = dt.datetime.now(dt.timezone.utc)
    x_date = now.strftime("%Y%m%dT%H%M%SZ")
    payload_hash = hashlib.sha256(b"").hexdigest()
    query = f"Action={quote(action)}&Version=2021-02-18"
    headers = {
        "content-type": "application/json",
        "host": KMS_HOST,
        "x-content-sha256": payload_hash,
        "x-date": x_date,
    }
    if token:
        headers["x-security-token"] = token
    signed = ";".join(sorted(headers))
    canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in sorted(headers))
    canonical_request = "\n".join(["GET", "/", query, canonical_headers, signed, payload_hash])
    scope = f"{x_date[:8]}/{KMS_REGION}/{KMS_SERVICE}/request"
    string_to_sign = "\n".join(
        ["HMAC-SHA256", x_date, scope, hashlib.sha256(canonical_request.encode()).hexdigest()]
    )

    def hm(key: bytes, msg: str) -> bytes:
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    signing_key = hm(hm(hm(hm(sk.encode(), x_date[:8]), KMS_REGION), KMS_SERVICE), "request")
    signature = hmac.new(signing_key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    headers["Authorization"] = (
        f"HMAC-SHA256 Credential={ak}/{scope}, SignedHeaders={signed}, Signature={signature}"
    )
    resp = requests.get(f"https://{KMS_HOST}/?{query}", headers=headers, timeout=20)
    body = resp.json()
    return {"http": resp.status_code, "error": (body.get("ResponseMetadata") or {}).get("Error") or {}}


def kms_status() -> tuple[bool, str]:
    try:
        info = _signed_kms("DescribeKeyrings")
    except Exception as exc:  # noqa: BLE001
        return False, f"探测失败：{exc}"
    err = info["error"]
    if err:
        return False, f"{info['http']} {err.get('Code')} {err.get('Message')}"
    return True, f"{info['http']} OK"


# ---------------------------------------------------------------- arkcli 封装
def ark(*args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    cmd = [str(ARKCLI), *args]
    return subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", timeout=timeout)


def ark_json(*args: str) -> dict:
    proc = ark(*args)
    out = (proc.stdout or "").strip()
    start = out.find("{")
    if start < 0:
        raise RuntimeError(f"arkcli 未返回 JSON：{args}\nstdout={out[:500]}\nstderr={proc.stderr[:500]}")
    return json.loads(out[start:])


def wait_kms(minutes: int, poll_seconds: int = 30) -> bool:
    log(f"等待 KMS 开通（最多 {minutes} 分钟，每 {poll_seconds}s 复检）……")
    deadline = time.time() + minutes * 60
    while time.time() < deadline:
        ok, detail = kms_status()
        if ok:
            log(f"KMS 已开通：{detail}")
            return True
        log(f"KMS 未开通（{detail}），继续等待")
        time.sleep(poll_seconds)
    return False


# ---------------------------------------------------------------- 主体
def submit(epochs: int) -> str:
    log(f"提交训练：epochs={epochs} lr={LR} lora_rank={LORA_RANK} seed={SEED}")
    payload = ark_json(
        "train", "finetune", "create",
        "--name", JOB_NAME,
        "--description", DESCRIPTION,
        "--type", "lora",
        "--model", MODEL_NAME,
        "--model-version", MODEL_VERSION,
        "--train-file", str(TRAIN_FILE),
        "--validation-file", str(VALID_FILE),
        "--epochs", str(epochs),
        "--lr", LR,
        "--lora-rank", str(LORA_RANK),
        "--save-model-limit", str(SAVE_LIMIT),
        "--shuffle-random-seed", SEED,
        "--yes",
    )
    job_id = payload.get("id")
    if not job_id:
        raise RuntimeError(f"创建任务未返回 job id：{payload}")
    log(f"任务已创建：{job_id}  {payload.get('url', '')}")
    return job_id


def wait_job(job_id: str, poll_seconds: int = 60) -> dict:
    log("等待训练到终态……")
    last = ""
    while True:
        info = ark_json("train", "finetune", "get", job_id)
        phase = (info.get("Status") or {}).get("Phase", "?")
        if phase != last:
            log(f"phase={phase} msg={(info.get('Status') or {}).get('Message', '')}")
            last = phase
        if phase in TERMINAL:
            return info
        time.sleep(poll_seconds)


def fetch_metrics(job_id: str) -> None:
    out = HERE / f"训练指标_{job_id}.json"
    proc = ark("train", "finetune", "metrics", job_id, "--output", str(out), timeout=300)
    if out.exists():
        log(f"指标已保存：{out.name}")
    else:
        log(f"指标拉取未产出文件：{proc.stderr[:200]}")


def rename_model(job_id: str, before_ids: set[str]) -> None:
    try:
        data = ark_json("models", "custommodel", "list", "--format", "json")
    except Exception as exc:  # noqa: BLE001
        log(f"查询自定义模型失败，跳过改名：{exc}")
        return
    items = ((data.get("result") or {}).get("items")) or []
    new = [it for it in items if str(it.get("id") or it.get("Id")) not in before_ids]
    if len(new) != 1:
        log(f"新增自定义模型数量为 {len(new)}，无法唯一确定产物，跳过自动改名")
        return
    model_id = str(new[0].get("id") or new[0].get("Id"))
    log(f"重命名自定义模型 {model_id} -> {DISPLAY_NAME}")
    for name in (DISPLAY_NAME, "Doubao-Seed-2-0-lite-Cardio"):
        proc = ark("models", "custommodel", "update", model_id, "--name", name)
        if proc.returncode == 0:
            log(f"改名成功：{name}")
            return
        log(f"改名失败（{name}）：{(proc.stderr or proc.stdout)[:300]}")
    log("两种命名都被拒绝，请稍后在控制台手动改名")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2, choices=(1, 2, 3, 4, 5))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--wait-minutes", type=int, default=240)
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log(f"启动流水线：epochs={args.epochs} dry_run={args.dry_run}")
    for f in (TRAIN_FILE, VALID_FILE):
        if not f.exists():
            log(f"缺少数据文件：{f}")
            return 2
    log(f"数据文件就绪：train={TRAIN_FILE.name}（{TRAIN_FILE.stat().st_size} B），"
        f"val={VALID_FILE.name}（{VALID_FILE.stat().st_size} B）")

    ok, detail = kms_status()
    log(f"当前 KMS 状态：{'已开通' if ok else '未开通'}（{detail}）")
    if args.dry_run:
        return 0 if ok else 3
    if not ok and not wait_kms(args.wait_minutes):
        log("等待超时，KMS 仍未开通，流水线结束（未产生任何训练费用）")
        return 3

    before_ids = set()
    try:
        data = ark_json("models", "custommodel", "list", "--format", "json")
        for it in ((data.get("result") or {}).get("items")) or []:
            before_ids.add(str(it.get("id") or it.get("Id")))
    except Exception as exc:  # noqa: BLE001
        log(f"记录现有自定义模型失败（不影响训练）：{exc}")

    job_id = submit(args.epochs)
    info = wait_job(job_id)
    phase = (info.get("Status") or {}).get("Phase")
    (HERE / f"任务详情_{job_id}.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if phase == "Completed":
        fetch_metrics(job_id)
        rename_model(job_id, before_ids)
    log(f"流水线结束：job={job_id} phase={phase}")
    result = {
        "job_id": job_id,
        "phase": phase,
        "epochs": args.epochs,
        "finished_at": dt.datetime.now().isoformat(timespec="seconds"),
    }
    (HERE / "训练结果.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if phase == "Completed" else 1


if __name__ == "__main__":
    sys.exit(main())
