"""Import evaluation cases from a CSV file.

CSV columns: ``question,keywords,expected_answer`` (keywords separated by ``|``).
Reference chunks are resolved by searching the knowledge base for each keyword,
so the labels are chunk-level where possible.

Usage::

    python scripts/import_eval_cases.py --kb 员工手册 \
        --csv examples/eval_financial_report.csv --name "财务报告 · 30 题"
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openrag import db  # noqa: E402


def resolve_chunks(kb_id: str, keywords: list[str], limit: int = 3) -> list[str]:
    found: list[str] = []
    for keyword in keywords:
        rows = db.query_all(
            "SELECT id FROM chunks WHERE kb_id = ? AND level = 'child' AND excluded = 0"
            " AND text LIKE ? LIMIT 2",
            (kb_id, f"%{keyword}%"),
        )
        for row in rows:
            if row["id"] not in found:
                found.append(row["id"])
        if len(found) >= limit:
            break
    return found[:limit]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kb", required=True)
    parser.add_argument("--csv", required=True, type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--replace", action="store_true")
    parser.add_argument("--description", default="")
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
            print("dataset exists:", existing["id"], "(use --replace)")
            return
        db.execute("DELETE FROM eval_datasets WHERE id = ?", (existing["id"],))

    cases: list[dict] = []
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            question = (row.get("question") or "").strip()
            keywords = [part.strip() for part in (row.get("keywords") or "").split("|") if part.strip()]
            no_answer = (row.get("expect_no_answer") or "").strip().lower() in {"1", "true", "yes"}
            if not question:
                continue
            if not no_answer and not keywords:
                continue
            cases.append(
                {
                    "question": question,
                    "keywords": keywords,
                    "answer": (row.get("expected_answer") or "").strip(),
                    "expect_no_answer": no_answer,
                }
            )

    if not cases:
        print("no cases in", args.csv)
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
            args.description or f"从 {args.csv.name} 导入，共 {len(cases)} 条",
            timestamp,
            timestamp,
        ),
    )

    unresolved = 0
    for case in cases:
        references = [] if case["expect_no_answer"] else resolve_chunks(kb["id"], case["keywords"])
        if not references and not case["expect_no_answer"]:
            unresolved += 1
        db.execute(
            "INSERT INTO eval_cases (id, dataset_id, question, reference_docs, reference_chunks,"
            " keywords, expect_no_answer, expected_answer, created_at)"
            " VALUES (?, ?, ?, '[]', ?, ?, ?, ?, ?)",
            (
                uuid.uuid4().hex,
                dataset_id,
                case["question"],
                json.dumps(references),
                json.dumps(case["keywords"], ensure_ascii=False),
                1 if case["expect_no_answer"] else 0,
                case["answer"],
                timestamp,
            ),
        )

    print(f"dataset {dataset_id}: {len(cases)} cases ({unresolved} without chunk references)")


if __name__ == "__main__":
    main()
