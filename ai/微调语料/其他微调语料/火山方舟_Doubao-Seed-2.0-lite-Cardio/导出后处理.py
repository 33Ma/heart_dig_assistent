"""等产物导出完成 -> 改名为 Doubao-Seed-2.0-lite-Cardio -> 发起 W4A8C16 量化。

只做这两步，不创建接入点（接入点按小时/按 token 计费，需要人工确认）。
"""
import json
import os
import subprocess
import time

EXE = os.path.expanduser(
    r"~\AppData\Roaming\npm\node_modules\@volcengine\ark-cli\node_modules"
    r"\@volcengine\ark-cli-win32-x64\bin\arkcli-windows-amd64.exe"
)
MODEL_ID = "cm-20261130154752-z9v8m"
TARGET_NAME = "Doubao-Seed-2.0-lite-Cardio"
FALLBACK_NAME = "Doubao-Seed-2-0-lite-Cardio"
DONE_STATUSES = {"Available", "Ready", "Exported", "Succeeded", "Success"}
FAIL_STATUSES = {"Failed", "ExportFailed", "Error"}


def run(args, timeout=240):
    return subprocess.run([EXE, *args], capture_output=True, text=True, encoding="utf-8", timeout=timeout)


def status():
    p = run(["models", "custommodel", "get", MODEL_ID])
    try:
        data = json.loads(p.stdout)
        return data["result"]["custom_model"]["status"]
    except Exception:  # noqa: BLE001
        return "?"


print(f"[{time.strftime('%H:%M:%S')}] 开始等待导出，当前状态={status()}", flush=True)
deadline = time.time() + 2 * 3600
last = None
while time.time() < deadline:
    st = status()
    if st != last:
        print(f"[{time.strftime('%H:%M:%S')}] status={st}", flush=True)
        last = st
    if st in DONE_STATUSES:
        break
    if st in FAIL_STATUSES:
        print("导出失败，停止", flush=True)
        raise SystemExit(2)
    time.sleep(120)

print(f"[{time.strftime('%H:%M:%S')}] 导出结束，状态={last}", flush=True)
if last not in DONE_STATUSES:
    print("等待超时或被终止，未做改名/量化", flush=True)
    raise SystemExit(3)

for name in (TARGET_NAME, FALLBACK_NAME):
    p = run(["models", "custommodel", "update", MODEL_ID, "--name", name])
    print(f"rename -> {name}: rc={p.returncode} {(p.stdout or p.stderr)[:200]}", flush=True)
    if p.returncode == 0:
        break

p = run(["models", "custommodel", "quantize", MODEL_ID, "--quantization", "W4A8C16"])
print("quantize:", p.returncode, (p.stdout or p.stderr)[:500], flush=True)

for _ in range(30):
    time.sleep(60)
    p = run(["models", "custommodel", "available-quantizations", MODEL_ID])
    print(f"[{time.strftime('%H:%M:%S')}] quantizations: {(p.stdout or '')[:300]}", flush=True)
    break

print("后台后处理完成：改名 + 已提交量化。接入点需人工确认计费方式后再建。", flush=True)
