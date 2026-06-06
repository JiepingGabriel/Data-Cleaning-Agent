from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

from .agent import DataCleaningAgent
from .models import TaskContext

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="data-cleaning-agent",
        description="Run the data cleaning agent on a CSV or Excel file.",
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Path to input CSV or Excel file"
    )
    parser.add_argument(
        "--output-dir", "-o", default="outputs/run1", help="Directory for outputs"
    )
    parser.add_argument(
        "--instruction",
        "-m",
        default="Clean this dataset and improve data quality.",
        help="User instruction for the agent",
    )
    parser.add_argument(
        "--use-duckdb",
        choices=["auto", "on", "off"],
        default="auto",
        help="Use DuckDB engine: auto (>=100MB), on (force), off (pandas only)",
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    use_duckdb: bool | str = "auto"
    if args.use_duckdb == "on":
        use_duckdb = True
    elif args.use_duckdb == "off":
        use_duckdb = False

    task = TaskContext(
        input_path=str(input_path.absolute()),
        output_dir=args.output_dir,
        user_instruction=args.instruction,
    )

    agent = DataCleaningAgent()
    agent.run(task, use_duckdb=use_duckdb)


if __name__ == "__main__":
    main()
