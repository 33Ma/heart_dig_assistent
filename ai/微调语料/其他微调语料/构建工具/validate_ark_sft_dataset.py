"""校验火山方舟语言模型 SFT/LoRA JSONL 数据集。

只读检查，不上传、不修改输入文件。适用于本项目的 messages JSONL 训练、
验证和测试集；校验结果可作为提交前的本地检查记录。
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ALLOWED_ROLES = {"system", "user", "assistant"}


def canonical_messages(messages: list[dict[str, Any]]) -> str:
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    errors: list[str] = []
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows, [f"文件不存在: {path}"]
    raw = path.read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        errors.append("文件含 UTF-8 BOM")
    for line_number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            errors.append(f"第 {line_number} 行为空行")
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"第 {line_number} 行 JSON 无效: {exc.msg}")
            continue
        if not isinstance(item, dict):
            errors.append(f"第 {line_number} 行顶层不是对象")
            continue
        rows.append(item)
    return rows, errors


def validate_rows(rows: list[dict[str, Any]], label: str) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    fingerprints: list[str] = []
    for index, item in enumerate(rows, 1):
        messages = item.get("messages")
        if not isinstance(messages, list) or not messages:
            errors.append(f"{label}第 {index} 条缺少非空 messages")
            continue
        roles: list[str] = []
        for message_index, message in enumerate(messages, 1):
            if not isinstance(message, dict):
                errors.append(f"{label}第 {index} 条第 {message_index} 个消息不是对象")
                continue
            role = message.get("role")
            content = message.get("content")
            if role not in ALLOWED_ROLES:
                errors.append(f"{label}第 {index} 条含不支持角色: {role!r}")
            else:
                roles.append(role)
            if not isinstance(content, str) or not content.strip():
                errors.append(f"{label}第 {index} 条第 {message_index} 个消息 content 不是非空字符串")
        if "user" not in roles or "assistant" not in roles:
            errors.append(f"{label}第 {index} 条必须同时含 user 和 assistant")
        if roles and roles[-1] != "assistant":
            errors.append(f"{label}第 {index} 条最后一个消息不是 assistant")
        fingerprints.append(hashlib.sha256(canonical_messages(messages).encode("utf-8")).hexdigest())
    return errors, fingerprints


def inspect(path: Path, label: str) -> dict[str, Any]:
    rows, read_errors = read_jsonl(path)
    row_errors, fingerprints = validate_rows(rows, label)
    return {
        "path": str(path.resolve()),
        "label": label,
        "count": len(rows),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None,
        "duplicate_records": len(fingerprints) - len(set(fingerprints)),
        "errors": read_errors + row_errors,
        "fingerprints": fingerprints,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, type=Path)
    parser.add_argument("--validation", required=True, type=Path)
    parser.add_argument("--test", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reports = {
        "train": inspect(args.train, "训练集"),
        "validation": inspect(args.validation, "验证集"),
        "test": inspect(args.test, "测试集"),
    }
    all_fingerprints: dict[str, set[str]] = {
        key: set(report["fingerprints"]) for key, report in reports.items()
    }
    splits = list(all_fingerprints)
    overlaps: dict[str, int] = {}
    for left_index, left in enumerate(splits):
        for right in splits[left_index + 1 :]:
            overlaps[f"{left}∩{right}"] = len(all_fingerprints[left] & all_fingerprints[right])

    errors = [error for report in reports.values() for error in report["errors"]]
    errors.extend(
        f"分区重复: {name}={count} 条" for name, count in overlaps.items() if count
    )
    result = {
        "status": "PASS" if not errors else "FAIL",
        "total": sum(report["count"] for report in reports.values()),
        "expected": {"train": 1280, "validation": 160, "test": 160, "total": 1600},
        "reports": {
            key: {k: v for k, v in report.items() if k != "fingerprints"}
            for key, report in reports.items()
        },
        "split_overlaps": overlaps,
        "errors": errors,
    }
    result["count_check"] = {
        key: reports[key]["count"] == value
        for key, value in result["expected"].items()
        if key in reports
    }
    result["count_check"]["total"] = result["total"] == 1600
    if not all(result["count_check"].values()):
        result["status"] = "FAIL"
        result["errors"].append("分区数量不符合 1280/160/160，总计1600 的目标")

    encoded = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8", newline="\n")
    print(encoded, end="")
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
