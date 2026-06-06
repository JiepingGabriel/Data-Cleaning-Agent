"""
CLI entrypoint for the LLM-orchestrated data cleaning agent.

Uses the LangGraph/LangChain ReAct agent for autonomous tool selection,
re-planning, and human-in-the-loop checkpoints.

Usage:
  python -m src.data_cleaning_agent.main_agents \\
      --input examples/sample_dirty_data.csv \\
      --output-dir outputs/run_agents

Requires OPENAI_API_KEY (or compatible provider) in the environment.
Set OPENAI_BASE_URL to use a compatible endpoint (e.g. DeepSeek).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from .models import TaskContext

load_dotenv()


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="data-cleaning-agent",
        description="Run the data cleaning agent via LLM orchestration.",
    )
    parser.add_argument(
        "--input", "-i", required=True, help="Path to input CSV or Excel file"
    )
    parser.add_argument(
        "--output-dir", "-o", default="outputs/run_agents", help="Directory for outputs"
    )
    parser.add_argument(
        "--instruction",
        "-m",
        default="Clean this dataset and improve data quality.",
        help="User instruction for the agent",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("MODEL", "deepseek-chat"),
        help="Model name to use (default: deepseek-chat)",
    )
    parser.add_argument(
        "--use-duckdb",
        choices=["auto", "on", "off"],
        default="auto",
        help="Use DuckDB engine: auto (>=100MB CSV), on (force), off (pandas only)",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Disable token-level streaming output",
    )
    parser.add_argument(
        "--interactive", "-I",
        action="store_true",
        help="Enable 3-stage human-in-the-loop checkpoints: discuss findings, confirm plan, review results",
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

    if not os.environ.get("OPENAI_API_KEY"):
        print("Warning: OPENAI_API_KEY is not set.")
        print("The agent needs an LLM to orchestrate the pipeline.")
        print("Set it via:  export OPENAI_API_KEY=sk-...")
        print()
        print("You can also use a compatible provider:")
        print("  export OPENAI_API_KEY=your-key")
        print("  export OPENAI_BASE_URL=https://your-endpoint/v1")
        print()
        print("Falling back to the deterministic pipeline (no LLM required).")
        print()
        from .agent import DataCleaningAgent

        task = TaskContext(
            input_path=str(input_path.absolute()),
            output_dir=args.output_dir,
            user_instruction=args.instruction,
        )
        agent = DataCleaningAgent()
        agent.run(task, use_duckdb=use_duckdb)
        return

    task = TaskContext(
        input_path=str(input_path.absolute()),
        output_dir=args.output_dir,
        user_instruction=args.instruction,
    )

    from .agents_langchain import run_with_langchain

    streaming = not args.no_stream
    run_with_langchain(
        task,
        model_name=args.model,
        use_duckdb=use_duckdb,
        streaming=streaming,
        interactive=args.interactive,
    )


if __name__ == "__main__":
    main()
