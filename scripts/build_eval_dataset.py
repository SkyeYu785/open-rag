"""Build an evaluation dataset from the test-case table inside the corpus.

The corpus (chapter 13) contains rows shaped like::

    编号: T27；测试问题: ...；难度: ...；期望答案要点: ...；依据章节: ...

This script extracts them, derives keywords from the expected answer, and links
reference chunks when a keyword can be found outside the test-case tables.

Usage::

    python scripts/build_eval_dataset.py --kb 员工手册 --name "第13章自动评测集"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openrag import db  # noqa: E402

ROW_RE = re.compile(
    r"编号:\s*(T\d+)[；;]\s*测试问题:\s*(.+?)[；;]\s*难度:\s*.*?[；;]\s*"
    r"期望答案要点:\s*(.+?)(?:[；;]\s*依据章节:.*)?$"
)
NUMBER_RE = re.compile(
    r"\d[\d,]*(?:\.\d+)?\s*(?:%|亿元|万元|元|天|小时|分钟|次|年|个月|人|套|件|晚|个工作日)?"
)
GENERIC = {"可以", "需要", "进行", "相关", "以上", "公司", "员工", "规定", "标准"}


def keywords_from(answer: str) -> list[str]:
    found: list[str] = []
    for match in NUMBER_RE.finditer(answer):
        value = match.group(0).strip()
        if len(value) >= 2 and value not in found:
            found.append(value)
    if len(found) < 2:
        for part in re.split(r"[；;，,。、（）()\s]", answer):
            part = part.strip()
            if 2 <= len(part) <= 12 and part not in GENERIC and part not in found:
                found.append(part)
    return found[:3]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", required=True, help="knowledge base id or name")
    parser.add_argument("--name", default="第13章自动评测集")
    parser.add_argument("--replace", action="store_true", help="delete an existing dataset with the same name")
    args = parser.parse_args()

    db.init_db()
    kb = db.query_one(
        "SELECT * FROM knowledge_bases WHERE id = ? OR name = ?", (args.kb, args.kb)
    )
    if kb is None:
        print("knowledge base not found:", args.kb)
        return

    existing = db.query_one(
        "SELECT id FROM eval_datasets WHERE kb_id = ? AND name = ?", (kb["id"], args.name)
    )
    if existing:
        if not args.replace:
            print("dataset already exists:", existing["id"], "(use --replace)")
            return
        db.execute("DELETE FROM eval_datasets WHERE id = ?", (existing["id"],))

    chunks = db.query_all(
        "SELECT text FROM chunks WHERE kb_id = ? AND text LIKE '%测试问题%'"
        " AND text LIKE '%期望答案要点%'",
        (kb["id"],),
    )

    cases: list[dict] = []
    seen: set[str] = set()
    for chunk in chunks:
        for line in chunk["text"].split("\n"):
            match = ROW_RE.search(line.strip())
            if not match:
                continue
            case_id, question, answer = match.group(1), match.group(2).strip(), match.group(3).strip()
            if case_id in seen:
                continue
            seen.add(case_id)

            keywords = keywords_from(answer)
            references: list[str] = []
            for keyword in keywords:
                rows = db.query_all(
                    "SELECT id FROM chunks WHERE kb_id = ? AND level = 'child'"
                    " AND excluded = 0 AND text LIKE ? LIMIT 2",
                    (kb["id"], f"%{keyword}%"),
                )
                for row in rows:
                    if row["id"] not in references:
                        references.append(row["id"])
                if len(references) >= 3:
                    break

            cases.append(
                {
                    "id": case_id,
                    "question": question,
                    "answer": answer,
                    "keywords": keywords,
                    "references": references[:3],
                }
            )

    if not cases:
        print("no test-case rows found; is chapter 13 in this knowledge base?")
        return

    dataset_id = uuid.uuid4().hex
    timestamp = db.now()
    db.execute(
        "INSERT INTO eval_datasets (id, kb_id, name, description, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (
            dataset_id,
            kb["id"],
            args.name,
            f"自动从语料测试用例表提取，共 {len(cases)} 条；关键词为启发式生成，建议人工复核",
            timestamp,
            timestamp,
        ),
    )

    for case in cases:
        db.execute(
            "INSERT INTO eval_cases (id, dataset_id, question, reference_docs, reference_chunks,"
            " keywords, created_at) VALUES (?, ?, ?, '[]', ?, ?, ?)",
            (
                uuid.uuid4().hex,
                dataset_id,
                case["question"],
                json.dumps(case["references"]),
                json.dumps(case["keywords"], ensure_ascii=False),
                timestamp,
            ),
        )

    weak = sum(1 for case in cases if not case["references"])
    print(f"dataset {dataset_id}: {len(cases)} cases ({weak} without chunk references)")
    for case in cases[:5]:
        print(f"  {case['id']} {case['question'][:50]}")
        print(f"     keywords={case['keywords']} refs={len(case['references'])}")


if __name__ == "__main__":
    main()
