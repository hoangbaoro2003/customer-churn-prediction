"""Run a DuckDB SQL file and print each result table to the terminal."""
from __future__ import annotations

import argparse
from pathlib import Path

import duckdb


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sql_file", type=Path, help="SQL script path, relative to the project root")
    args = parser.parse_args()
    if not args.sql_file.is_file():
        parser.error(f"SQL file not found: {args.sql_file}")

    connection = duckdb.connect(":memory:")
    statements = connection.extract_statements(args.sql_file.read_text(encoding="utf-8"))
    result_number = 0
    for statement in statements:
        cursor = connection.execute(statement)
        if cursor.description is None:
            continue
        frame = cursor.df()
        if list(frame.columns) == ["Count"] and frame.empty:
            continue
        result_number += 1
        print(f"\nResult {result_number}")
        print(frame.to_string(index=False))
    if result_number == 0:
        print("SQL completed; no result tables were returned.")
    connection.close()


if __name__ == "__main__":
    main()
