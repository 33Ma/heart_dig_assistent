"""用固定测试集评估（基础模型 / 微调产物）输出质量。

用法：
    python 微调效果评估.py --model doubao-seed-2-0-lite-260428 --limit 20
    python 微调效果评估.py --model ep-xxxx --limit 160 --out 评测_微调.json

读取 ../PE_FewShots_1600条/test_160条.jsonl（训练/验证未参与），
逐条调用 Ark 的 OpenAI 兼容接口，落盘回答并计算：
精确匹配率、字符相似度、长度比、空回答数、JSON 结构样例的合法率。
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
CORPUS = HERE.parent / "PE_FewShots_1600条" / "test_160条.jsonl"
KEY_FILE = Path(os.path.expanduser(r"~\.arkcli\identities\volc-2132148410\apikey.json"))
BASE_URL = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"


def load_key() -> str:
    env = os.environ.get("ARK_API_KEY")
    if env:
        return env
    return json.loads(KEY_FILE.read_text(encoding="utf-8"))["api_key"]


def ask(session: requests.Session, key: str, model: str, messages: list[dict], retries: int = 3, no_think: bool = False) -> str:
    payload = {"model": model, "messages": messages, "temperature": 0.0, "max_tokens": 800}
    if no_think:
        payload["thinking"] = {"type": "disabled"}
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    for attempt in range(retries):
        try:
            resp = session.post(BASE_URL, json=payload, headers=headers, timeout=300)
            if resp.status_code == 200:
                data = resp.json()
                return (data.get("choices") or [{}])[0].get("message", {}).get("content", "") or ""
            if resp.status_code in (429, 500, 502, 503):
                time.sleep(2 * (attempt + 1))
                continue
            return f"<ERROR {resp.status_code}: {resp.text[:200]}>"
        except requests.RequestException as exc:
            time.sleep(2 * (attempt + 1))
            if attempt == retries - 1:
                return f"<ERROR {exc}>"
    return "<ERROR retries exhausted>"


def similarity(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=160)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(line) for line in CORPUS.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit]
    key = load_key()

    def work(item):
        idx, row = item
        msgs = [m for m in row["messages"] if m["role"] in ("system", "user", "assistant")]
        prompt = [m for m in msgs if m["role"] != "assistant"]
        ref = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        session = requests.Session()
        out = ask(session, key, args.model, prompt, no_think=args.no_think)
        return idx, prompt, ref, out

    records, sims, ratios = [], [], []
    empties = json_checked = json_ok = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for done, (idx, prompt, ref, out) in enumerate(pool.map(work, enumerate(rows, 1)), 1):
            sim = similarity(out.strip(), ref.strip())
            ratio = (len(out) / len(ref)) if ref else 0.0
            sims.append(sim)
            ratios.append(ratio)
            if not out.strip() or out.startswith("<ERROR"):
                empties += 1
            if ref.strip().startswith("{"):
                json_checked += 1
                try:
                    json.loads(out.strip())
                    json_ok += 1
                except Exception:  # noqa: BLE001
                    pass
            records.append(
                {"idx": idx, "prompt": prompt, "reference": ref, "output": out, "similarity": round(sim, 4)}
            )
            if done % 10 == 0 or done == len(rows):
                print(f"[{done}/{len(rows)}] 平均相似度={statistics.mean(sims):.3f}", flush=True)

    records.sort(key=lambda r: r["idx"])

    summary = {
        "model": args.model,
        "samples": len(records),
        "elapsed_sec": round(time.time() - t0, 1),
        "exact_match": round(sum(1 for r in records if r["output"].strip() == r["reference"].strip()) / len(records), 4),
        "mean_similarity": round(statistics.mean(sims), 4),
        "median_similarity": round(statistics.median(sims), 4),
        "mean_length_ratio": round(statistics.mean([r for r in ratios if r]), 4),
        "empty_or_error": empties,
        "json_samples": json_checked,
        "json_valid": json_ok,
    }
    out_path = Path(args.out) if args.out else HERE / f"评测_{args.model.replace('/', '_')}.json"
    out_path.write_text(json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("saved:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())

