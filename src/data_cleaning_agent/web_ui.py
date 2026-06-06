"""
Gradio web interface for the data cleaning agent.

Features a conversational chat interface, progress bar, and language toggle.
Launch with:
    python -m src.data_cleaning_agent.web_ui
"""

from __future__ import annotations

import json
import os
import queue
import re
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from .agents_langchain import (
    get_output_files,
    get_preview_dataframes,
    request_stop,
    run_web_agent,
    submit_checkpoint_response,
)
from .models import TaskContext

load_dotenv()

# ---------------------------------------------------------------------------
# UI strings (localized)
# ---------------------------------------------------------------------------

_UI_STRINGS = {
    "en": {
        "start_message": (
            "I'll start by loading and analyzing your dataset. "
            "I'll profile the data, detect issues, and build a cleaning plan for you to review."
        ),
        "done_message": "Cleaning complete! Your cleaned data and report are ready for download.",
        "working": "Agent working...",
        "awaiting": "Awaiting your response...",
        "progress_labels": {
            "loading": "Loading dataset...",
            "profiling": "Profiling data...",
            "detecting": "Detecting issues...",
            "planning": "Building cleaning plan...",
            "executing": "Executing cleaning...",
            "validating": "Validating results...",
            "saving": "Saving outputs...",
        },
        "waiting_placeholder": "Waiting to start...",
        "no_file": "No file selected.",
        "loaded": "Loaded: {}",
        "api_key_missing": "ERROR: OPENAI_API_KEY is not set. Please set it in your .env file.",
        "title": "# Data Cleaning Agent\n"
                 "Profile, clean, validate, and export CSV or Excel datasets with an auditable agent run.",
        "settings": "### Settings",
        "mode_label": "Agent Mode",
        "mode_info": "Auto: fully autonomous. Interactive: consult you at each checkpoint.",
        "language_label": "Language",
        "start_btn": "Start Run",
        "clear_btn": "Clear Chat",
        "downloads_title": "### Downloads (appear after completion)",
        "chat_placeholder": "Type your response... (e.g. 'ok', 'skip #3', 're-clean phone')",
        "send_btn": "Send",
        "preview_title": "### Before / After preview (first 10 rows)",
        "preview_before": "Before",
        "preview_after": "After (▸ marks edits)",
        "stop_btn": "Stop",
        "stopped_message": "Stopped by user. Any work in progress was discarded.",
        "approve_btn": "Approve",
        "reject_btn": "Reject",
    },
    "zh": {
        "start_message": (
            "我将开始加载并分析您的数据集。我会分析数据概况、检测问题，然后制定清洗计划供您审阅。"
        ),
        "done_message": "数据清洗完成！您可以下载清洗后的数据和报告。",
        "working": "Agent 正在工作...",
        "awaiting": "等待您的回复...",
        "progress_labels": {
            "loading": "正在加载数据...",
            "profiling": "正在分析数据...",
            "detecting": "正在检测问题...",
            "planning": "正在制定清洗计划...",
            "executing": "正在执行清洗...",
            "validating": "正在验证结果...",
            "saving": "正在保存结果...",
        },
        "waiting_placeholder": "等待开始...",
        "no_file": "未选择文件。",
        "loaded": "已加载: {}",
        "api_key_missing": "错误: OPENAI_API_KEY 未设置。请在 .env 文件中配置。",
        "title": "# 数据清洗 Agent\n"
                 "对 CSV 或 Excel 数据进行画像、清洗、验证和导出，并保留可审计的执行记录。",
        "settings": "### 设置",
        "mode_label": "Agent 模式",
        "mode_info": "Auto: 全自动。Interactive: 每个检查点与您确认。",
        "language_label": "语言",
        "start_btn": "开始运行",
        "clear_btn": "清空对话",
        "downloads_title": "### 下载 (完成后出现)",
        "chat_placeholder": "输入您的回复...（例如 'ok', '跳过 #3', '重新清理电话列'）",
        "send_btn": "发送",
        "preview_title": "### 清洗前/后对比 (前 10 行)",
        "preview_before": "清洗前",
        "preview_after": "清洗后 (▸ 标记修改)",
        "stop_btn": "停止",
        "stopped_message": "已被用户停止，正在进行的工作已丢弃。",
        "approve_btn": "同意",
        "reject_btn": "拒绝",
    },
}


def _t(key: str, lang: str) -> str:
    """Get a localized UI string."""
    return _UI_STRINGS.get(lang, _UI_STRINGS["en"]).get(key, key)


# ---------------------------------------------------------------------------
# Per-tab session state. Each browser tab gets its own UISession via gr.State,
# so two tabs can run concurrently without their chats / progress bars / etc.
# bleeding into each other.
# ---------------------------------------------------------------------------


class UISession:
    """All per-tab UI state. Lives in `_ui_sessions[session_id]`."""

    def __init__(self) -> None:
        self.queue: queue.Queue | None = None
        self.running: bool = False
        self.chat_history: list[dict] = []
        self.pending_thought: str = ""
        self.awaiting_user_response: bool = False
        self.progress_stage: str = ""
        self.progress_percent: float = 0.0
        self.progress_detail: str = ""
        self.language: str = "en"


_ui_sessions: dict[str, UISession] = {}

# Disk persistence so chat history survives both browser refresh AND server
# restart. We only persist chat + language (i.e. things the user would want
# to see again), never runtime state like the agent queue.
_SESSION_DIR = Path("outputs/sessions")


def _persist_ui_session(session_id: str, s: UISession) -> None:
    """Write chat + language to disk. Silent on I/O errors — never block run."""
    try:
        _SESSION_DIR.mkdir(parents=True, exist_ok=True)
        path = _SESSION_DIR / f"{session_id}.json"
        path.write_text(
            json.dumps(
                {"chat_history": s.chat_history, "language": s.language},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except Exception:
        pass


def _load_ui_session_from_disk(session_id: str, s: UISession) -> bool:
    """Restore chat + language from disk if a snapshot exists. Returns True if loaded."""
    path = _SESSION_DIR / f"{session_id}.json"
    if not path.exists():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if isinstance(data.get("chat_history"), list):
        s.chat_history = data["chat_history"]
    if isinstance(data.get("language"), str):
        s.language = data["language"]
    return True


def _ui(session_id: str) -> UISession:
    """Look up (or lazily create) the UI session for this tab."""
    s = _ui_sessions.get(session_id)
    if s is None:
        s = UISession()
        _ui_sessions[session_id] = s
    return s


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flush_pending_thought(s: UISession) -> None:
    """Append this session's accumulated thought text as an assistant message."""
    text = s.pending_thought.strip()
    if text:
        s.chat_history.append({"role": "assistant", "content": text})
    s.pending_thought = ""


def _build_progress_html(stage: str, percent: float, lang: str, detail: str = "") -> str:
    """Generate a CSS progress bar HTML string. Pulses while running."""
    if not stage:
        return ""
    labels = _UI_STRINGS.get(lang, _UI_STRINGS["en"])["progress_labels"]
    label = labels.get(stage, stage)
    pct = int(percent * 100)
    detail_html = f' · {detail}' if detail else ''
    # Shimmer animation while in progress; stops once we hit 100%.
    alive_cls = " alive" if pct < 100 else ""
    return (
        f'<div class="progress-container">'
        f'<div class="progress-label">{label} — {pct}%{detail_html}</div>'
        f'<div class="progress-bar-bg">'
        f'<div class="progress-bar-fill{alive_cls}" style="width:{pct}%"></div>'
        f'</div></div>'
    )


def _find_output_files() -> tuple[str | None, str | None]:
    """Find the most recent cleaned CSV and report JSON. Returns absolute paths."""
    output_dir = Path("outputs/run_agents").resolve()
    if not output_dir.exists():
        return None, None
    csv_files = sorted(output_dir.glob("*_cleaned.csv"), key=os.path.getmtime, reverse=True)
    report_files = sorted(output_dir.glob("*_report.json"), key=os.path.getmtime, reverse=True)
    csv_path = str(csv_files[0].resolve()) if csv_files else None
    report_path = str(report_files[0].resolve()) if report_files else None
    return csv_path, report_path


def _build_report_summary_message(report_path: str | None, lang: str) -> str:
    """Create a concise result summary from cleaning_report.json for chat."""
    if not report_path:
        return ""
    try:
        data = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except Exception:
        return ""

    summary = data.get("change_summary") or {}
    impacts = data.get("action_impact") or []
    unresolved = data.get("unresolved_issues") or []

    if lang == "zh":
        lines = [
            "### 清洗摘要",
            f"- 行数: {summary.get('rows_before', '?')} → {summary.get('rows_after', '?')}",
            f"- 重复行: {summary.get('duplicate_rows_before', '?')} → {summary.get('duplicate_rows_after', '?')}",
            f"- 问题数: {summary.get('issues_before', '?')} → {summary.get('issues_after', '?')}",
        ]
        if unresolved:
            types = ", ".join(sorted({i.get("issue_type", "?") for i in unresolved}))
            lines.append(f"- 未解决问题类型: {types}")
        if impacts:
            lines.append("- 关键步骤影响:")
            for item in impacts[:5]:
                row_delta = item.get("row_delta")
                missing_delta = item.get("missing_delta")
                delta_bits = []
                if row_delta not in (None, 0):
                    delta_bits.append(f"行数 {row_delta:+}")
                if missing_delta not in (None, 0):
                    delta_bits.append(f"缺失值 {missing_delta:+}")
                suffix = f" ({', '.join(delta_bits)})" if delta_bits else ""
                lines.append(f"  - {item.get('step')}. {item.get('action_type')} {item.get('column') or 'rows'}{suffix}")
        return "\n".join(lines)

    lines = [
        "### Cleaning Summary",
        f"- Rows: {summary.get('rows_before', '?')} → {summary.get('rows_after', '?')}",
        f"- Duplicate rows: {summary.get('duplicate_rows_before', '?')} → {summary.get('duplicate_rows_after', '?')}",
        f"- Issues: {summary.get('issues_before', '?')} → {summary.get('issues_after', '?')}",
    ]
    if unresolved:
        types = ", ".join(sorted({i.get("issue_type", "?") for i in unresolved}))
        lines.append(f"- Unresolved issue types: {types}")
    if impacts:
        lines.append("- Key action impact:")
        for item in impacts[:5]:
            row_delta = item.get("row_delta")
            missing_delta = item.get("missing_delta")
            delta_bits = []
            if row_delta not in (None, 0):
                delta_bits.append(f"rows {row_delta:+}")
            if missing_delta not in (None, 0):
                delta_bits.append(f"missing {missing_delta:+}")
            suffix = f" ({', '.join(delta_bits)})" if delta_bits else ""
            lines.append(f"  - {item.get('step')}. {item.get('action_type')} {item.get('column') or 'rows'}{suffix}")
    return "\n".join(lines)


def _df_for_preview(df, compare_to=None):
    """Convert a DataFrame to a form Gradio's gr.Dataframe renders reliably.

    Gradio 6.x can hang on NaN and on pandas 2.x's StringDtype. Build a fresh
    DataFrame with object dtype and empty-string-filled cells.

    If `compare_to` is given, cells whose stringified value differs get a
    leading "▸ " marker so the user can spot edits at a glance. When a stable
    key such as `id` exists, compare by key so deleted duplicate rows do not
    shift the whole preview.
    """
    import pandas as pd
    if df is None:
        return None
    safe = df.astype(object)

    if compare_to is None:
        return pd.DataFrame(
            _preview_display_rows(safe),
            columns=[str(c) for c in safe.columns],
        )

    other = compare_to.astype(object)
    raw_cells = safe.values.tolist()
    cells = _preview_display_rows(safe)
    key_col = _preview_key_column(safe, other)
    other_by_key = {}
    if key_col:
        for _, row in other.iterrows():
            key = _preview_compare_value(row[key_col])
            other_by_key.setdefault(key, row)

    other_cells = other.values.tolist()
    safe_cols = [str(c) for c in safe.columns]
    other_cols = [str(c) for c in other.columns]
    other_col_index = {col: idx for idx, col in enumerate(other_cols)}

    for i, row in enumerate(cells):
        compare_row = None
        if key_col:
            compare_row = other_by_key.get(
                _preview_compare_value(raw_cells[i][safe_cols.index(key_col)])
            )
        if compare_row is not None:
            for j, col in enumerate(safe_cols):
                if col not in other.columns:
                    continue
                a = _preview_compare_value(raw_cells[i][j])
                b = _preview_compare_value(compare_row[col])
                if a != b:
                    cells[i][j] = _preview_mark(a)
            continue
        if key_col:
            continue

        if i < len(other_cells):
            for j, col in enumerate(safe_cols):
                if col in other_col_index:
                    other_j = other_col_index[col]
                elif j < len(other_cols):
                    other_j = j
                else:
                    continue
                a = _preview_compare_value(raw_cells[i][j])
                b = _preview_compare_value(other_cells[i][other_j])
                if a != b:
                    cells[i][j] = _preview_mark(a)
    return pd.DataFrame(cells, columns=[str(c) for c in safe.columns])


def _preview_mark(value: str) -> str:
    return f"▸ {value if value else '(missing)'}"


def _preview_display_rows(df) -> list[list[str]]:
    return [
        [_preview_compare_value(value) for value in row]
        for row in df.values.tolist()
    ]


_DATEISH_RE = re.compile(
    r"^\s*(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})\s*$"
)


def _preview_compare_value(value) -> str:
    import pandas as pd

    if pd.isna(value):
        return ""
    if isinstance(value, pd.Timestamp):
        if value.hour == value.minute == value.second == value.microsecond == 0:
            return value.strftime("%Y-%m-%d")
        return value.isoformat()

    text = str(value)
    if _DATEISH_RE.match(text):
        parsed = pd.to_datetime(text, format="mixed", errors="coerce")
        if not pd.isna(parsed):
            return parsed.strftime("%Y-%m-%d")
    return text


def _preview_key_column(df, other) -> str | None:
    """Choose a stable key for before/after preview comparisons."""
    common = {str(c) for c in df.columns} & {str(c) for c in other.columns}
    if "id" in common:
        return "id"
    for col in sorted(common):
        normalized = col.lower()
        if normalized.endswith("_id") or normalized in {"uuid", "guid"}:
            return col
    return None


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------

def _on_file_upload(file, session_id):
    """Handle file upload — return the path."""
    s = _ui(session_id)
    if file is None:
        return "", _t("no_file", s.language)
    return file, _t("loaded", s.language).format(Path(file).name)


def _on_start_run(file_path, mode, language_choice, session_id):
    """Launch the agent in a background thread for this tab's session."""
    s = _ui(session_id)

    if not file_path:
        return (
            s.chat_history or [],
            _build_progress_html("", 0, s.language),
            gr.update(interactive=False),
            gr.update(value=None),
            gr.update(value=None),
            _t("no_file", s.language),
            gr.update(value=None),
            gr.update(value=None),
        )

    if not os.environ.get("OPENAI_API_KEY"):
        return (
            s.chat_history or [],
            _build_progress_html("", 0, s.language),
            gr.update(interactive=False),
            gr.update(value=None),
            gr.update(value=None),
            _t("api_key_missing", s.language),
            gr.update(value=None),
            gr.update(value=None),
        )

    interactive = (mode == "interactive")
    lang_code = "zh" if language_choice == "中文" else "en"
    s.language = lang_code

    task = TaskContext(
        input_path=file_path,
        output_dir="outputs/run_agents",
        user_instruction="Clean this dataset and improve data quality.",
    )

    # Initialize chat with a welcome message from the assistant
    s.chat_history = [
        {"role": "assistant", "content": _t("start_message", lang_code)}
    ]
    s.pending_thought = ""
    s.awaiting_user_response = False
    s.progress_stage = ""
    s.progress_percent = 0.0
    s.progress_detail = ""

    s.queue = run_web_agent(
        task,
        session_id=session_id,
        interactive=interactive,
        model_name="deepseek-v4-flash",
        language=lang_code,
    )
    s.running = True
    _persist_ui_session(session_id, s)

    return (
        s.chat_history,
        _build_progress_html("", 0, lang_code),
        gr.update(interactive=False, placeholder=_t("chat_placeholder", lang_code)),
        gr.update(value=None),
        gr.update(value=None),
        _t("working", lang_code),
        gr.update(value=None),
        gr.update(value=None),
    )


def _poll_events(session_id):
    """Timer callback: drain this tab's agent events and update its widgets."""
    s = _ui(session_id)
    lang = s.language

    if not s.running or s.queue is None:
        # No-op return — preserve current values so downloads/previews stay
        # visible after `done`. Initial hiding is handled by start / clear.
        return (
            gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), "",
            gr.update(), gr.update(),
        )

    if s.awaiting_user_response:
        return (
            gr.update(),
            _build_progress_html(s.progress_stage, s.progress_percent, lang, s.progress_detail),
            gr.update(interactive=True),
            gr.update(), gr.update(),
            _t("awaiting", lang),
            gr.update(), gr.update(),
        )

    done = False
    completed = False
    terminal_status = ""
    had_events = False

    while True:
        try:
            evt = s.queue.get_nowait()
            had_events = True
        except queue.Empty:
            break

        etype = evt.get("type", "")

        if etype == "thought_content":
            s.pending_thought += evt.get("content", "")

        elif etype == "tool_call":
            _flush_pending_thought(s)

        elif etype == "tool_result":
            pass  # LLM will summarize on next thought

        elif etype == "progress":
            s.progress_stage = evt.get("stage", s.progress_stage)
            s.progress_percent = evt.get("percent", s.progress_percent)
            s.progress_detail = evt.get("detail", "")

        elif etype in ("checkpoint", "ask_user"):
            _flush_pending_thought(s)
            content = evt.get("output") or evt.get("question", "")
            if content:
                s.chat_history.append({"role": "assistant", "content": content})
            s.awaiting_user_response = True
            break

        elif etype == "done":
            _flush_pending_thought(s)
            s.chat_history.append({"role": "assistant", "content": _t("done_message", lang)})
            s.running = False
            s.queue = None
            s.progress_stage = "saving"
            s.progress_percent = 1.0
            done = True
            completed = True
            terminal_status = _t("done_message", lang)
            break

        elif etype == "error":
            _flush_pending_thought(s)
            terminal_status = f"Error: {evt.get('content', '')}"
            s.chat_history.append({"role": "assistant", "content": terminal_status})
            s.running = False
            s.queue = None
            done = True
            break

        elif etype == "stopped":
            _flush_pending_thought(s)
            terminal_status = _t("stopped_message", lang)
            s.chat_history.append({"role": "assistant", "content": terminal_status})
            s.running = False
            s.queue = None
            done = True
            break

    if not had_events and not done:
        return (
            gr.update(), gr.update(), gr.update(),
            gr.update(), gr.update(), "",
            gr.update(), gr.update(),
        )

    # Chat was mutated this tick — persist for cross-refresh / cross-restart recovery.
    _persist_ui_session(session_id, s)

    if done and not completed:
        return (
            s.chat_history,
            _build_progress_html(s.progress_stage, s.progress_percent, lang, s.progress_detail),
            gr.update(interactive=False),
            gr.update(),
            gr.update(),
            terminal_status,
            gr.update(),
            gr.update(),
        )

    if done:
        csv_path, report_path = get_output_files(session_id=session_id)
        summary_message = _build_report_summary_message(report_path, lang)
        if summary_message:
            s.chat_history.append({"role": "assistant", "content": summary_message})
        before_df, after_df = get_preview_dataframes(session_id=session_id, n=10)
        before_safe = _df_for_preview(before_df)
        after_safe = _df_for_preview(after_df, compare_to=before_df)
        return (
            s.chat_history,
            _build_progress_html(s.progress_stage, s.progress_percent, lang, s.progress_detail),
            gr.update(interactive=False),
            gr.update(value=csv_path) if csv_path else gr.update(),
            gr.update(value=report_path) if report_path else gr.update(),
            terminal_status or _t("done_message", lang),
            gr.update(value=before_safe) if before_safe is not None else gr.update(),
            gr.update(value=after_safe) if after_safe is not None else gr.update(),
        )

    if s.awaiting_user_response:
        return (
            s.chat_history,
            _build_progress_html(s.progress_stage, s.progress_percent, lang, s.progress_detail),
            gr.update(interactive=True, placeholder=_t("chat_placeholder", lang)),
            gr.update(), gr.update(),
            _t("awaiting", lang),
            gr.update(), gr.update(),
        )

    return (
        s.chat_history,
        _build_progress_html(s.progress_stage, s.progress_percent, lang, s.progress_detail),
        gr.update(interactive=False),
        gr.update(), gr.update(),
        _t("working", lang),
        gr.update(), gr.update(),
    )


def _on_send_message(message: str, chat_history: list[dict], session_id):
    """User sent a message in the chat — relay to the agent if it's waiting."""
    s = _ui(session_id)

    if not message or not message.strip():
        return chat_history, ""

    msg = message.strip()
    chat_history.append({"role": "user", "content": msg})
    # Keep s.chat_history in sync (chat_history is the widget value passed in)
    s.chat_history = chat_history

    if s.awaiting_user_response and s.running:
        submit_checkpoint_response(session_id, msg)
        s.awaiting_user_response = False

    _persist_ui_session(session_id, s)
    return chat_history, ""


def _on_quick_reply(reply: str, session_id):
    """Send a canned response on behalf of the user (Approve / Reject buttons)."""
    s = _ui(session_id)
    if not (s.awaiting_user_response and s.running):
        return s.chat_history
    s.chat_history.append({"role": "user", "content": reply})
    submit_checkpoint_response(session_id, reply)
    s.awaiting_user_response = False
    _persist_ui_session(session_id, s)
    return s.chat_history


def _on_stop_run(session_id):
    """User pressed Stop — request cooperative cancel for this tab."""
    s = _ui(session_id)
    if s.running:
        request_stop(session_id)
    return _t("stopped_message", s.language)


def _on_clear_chat(session_id):
    """Reset this tab's chat and progress state — also wipe the disk snapshot."""
    s = _ui(session_id)
    s.chat_history = []
    s.pending_thought = ""
    s.awaiting_user_response = False
    s.progress_stage = ""
    s.progress_percent = 0.0
    s.progress_detail = ""

    # Delete the persisted snapshot so a refresh starts clean.
    try:
        (_SESSION_DIR / f"{session_id}.json").unlink(missing_ok=True)
    except Exception:
        pass

    return (
        s.chat_history,
        _build_progress_html("", 0, s.language),
        gr.update(interactive=False, value="", placeholder=_t("chat_placeholder", s.language)),
        gr.update(value=None),
        gr.update(value=None),
        _t("waiting_placeholder", s.language),
        gr.update(value=None),
        gr.update(value=None),
    )


# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------

_CSS_EXTRA = """
/* ============================================================
   Premium dark theme — glass-morphism + ambient light + Inter
   ============================================================ */

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Instrument+Serif&display=swap');

:root {
    --dca-bg:           #08080a;
    --dca-surface:      rgba(22, 22, 26, 0.72);
    --dca-surface-2:    rgba(28, 28, 32, 0.85);
    --dca-border:       rgba(255, 255, 255, 0.06);
    --dca-border-2:     rgba(255, 255, 255, 0.12);
    --dca-text:         #fafafa;
    --dca-text-2:       #a1a1aa;
    --dca-text-3:       #71717a;
    --dca-accent:       #a78bfa;
    --dca-accent-2:     #c4b5fd;
    --dca-accent-soft:  rgba(167, 139, 250, 0.12);
    --dca-accent-glow:  rgba(167, 139, 250, 0.35);
    --dca-indigo:       #6366f1;
    --dca-pink:         #ec4899;
    --dca-success:      #34d399;
    --dca-danger:       #f87171;
}

/* ---------- Ambient backdrop: subtle aurora + grid texture ---------- */
body, gradio-app {
    background:
        radial-gradient(ellipse 1200px 600px at 50% -10%, rgba(167, 139, 250, 0.18), transparent 60%),
        radial-gradient(ellipse 800px 500px at 90% 20%, rgba(99, 102, 241, 0.12), transparent 50%),
        radial-gradient(ellipse 800px 500px at 10% 30%, rgba(236, 72, 153, 0.08), transparent 50%),
        var(--dca-bg) !important;
    background-attachment: fixed !important;
    min-height: 100vh;
}

/* Subtle dotted grid overlay — adds tactile texture without busyness */
gradio-app::before {
    content: "";
    position: fixed;
    inset: 0;
    background-image: radial-gradient(circle at 1px 1px, rgba(255, 255, 255, 0.025) 1px, transparent 0);
    background-size: 28px 28px;
    pointer-events: none;
    z-index: 0;
}

.gradio-container { position: relative; z-index: 1; }

/* ---------- Typography ---------- */
*, .gradio-container * {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont,
                 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei',
                 'Noto Sans SC', sans-serif !important;
    letter-spacing: -0.005em;
}

.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
    padding: 40px 32px !important;
    color: var(--dca-text) !important;
}

h1, h2, h3 {
    font-weight: 700 !important;
    letter-spacing: -0.03em !important;
    color: var(--dca-text) !important;
}

/* Hero title — gradient text + soft glow */
.gradio-container > .markdown:first-of-type h1,
.gradio-container > .markdown:first-of-type p:first-of-type strong {
    font-size: 44px !important;
    font-weight: 800 !important;
    letter-spacing: -0.045em !important;
    line-height: 1.05 !important;
    background: linear-gradient(135deg,
        #ffffff 0%,
        #ffffff 30%,
        #c4b5fd 60%,
        #a78bfa 100%) !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    color: transparent !important;
    text-shadow: 0 0 60px rgba(167, 139, 250, 0.3);
    margin-bottom: 8px !important;
}

/* Subtitle underneath the hero */
.gradio-container > .markdown:first-of-type p {
    color: var(--dca-text-2) !important;
    font-size: 15px !important;
    letter-spacing: 0 !important;
    line-height: 1.6 !important;
    margin-top: 4px !important;
}

/* ---------- Buttons ---------- */
button.gr-button, button.lg, button.sm, button[type='button'] {
    font-weight: 500 !important;
    border-radius: 10px !important;
    transition: all 0.22s cubic-bezier(0.4, 0, 0.2, 1) !important;
    border: 1px solid var(--dca-border) !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.04) inset,
        0 1px 2px rgba(0, 0, 0, 0.3) !important;
    position: relative;
    overflow: hidden;
}

/* Subtle inner-light shimmer on hover */
button.gr-button::before {
    content: "";
    position: absolute; inset: 0;
    background: linear-gradient(135deg, transparent 0%, rgba(255,255,255,0.08) 50%, transparent 100%);
    opacity: 0;
    transition: opacity 0.3s ease;
    pointer-events: none;
}

button.gr-button:hover {
    transform: translateY(-1px) !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.08) inset,
        0 8px 24px rgba(0, 0, 0, 0.4) !important;
    border-color: var(--dca-border-2) !important;
}

button.gr-button:hover::before { opacity: 1; }

button.gr-button:active {
    transform: translateY(0) !important;
}

/* Primary button — purple gradient with luminous border */
button.primary {
    background: linear-gradient(135deg, #7c3aed 0%, #a78bfa 100%) !important;
    border: 1px solid rgba(196, 181, 253, 0.5) !important;
    color: #fff !important;
    text-shadow: 0 1px 2px rgba(0, 0, 0, 0.2);
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.18) inset,
        0 0 0 1px rgba(167, 139, 250, 0.1),
        0 4px 14px var(--dca-accent-glow) !important;
}
button.primary:hover {
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.25) inset,
        0 0 0 1px rgba(167, 139, 250, 0.2),
        0 10px 30px var(--dca-accent-glow) !important;
}

/* Stop button — refined red with glow */
button.stop {
    background: linear-gradient(135deg, #b91c1c 0%, #ef4444 100%) !important;
    border: 1px solid rgba(252, 165, 165, 0.4) !important;
    color: #fff !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.15) inset,
        0 4px 14px rgba(239, 68, 68, 0.3) !important;
}
button.stop:hover {
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.2) inset,
        0 10px 30px rgba(239, 68, 68, 0.4) !important;
}

/* Secondary button — frosted glass */
button.secondary {
    background: rgba(255, 255, 255, 0.04) !important;
    backdrop-filter: blur(10px);
    color: var(--dca-text) !important;
}
button.secondary:hover {
    background: rgba(255, 255, 255, 0.07) !important;
    color: var(--dca-text) !important;
}

/* ---------- Panels / cards: glass morphism ---------- */
.gr-form, .gr-block, .gr-panel, .gr-box {
    background: var(--dca-surface) !important;
    backdrop-filter: blur(20px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(160%) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 14px !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.04) inset,
        0 12px 40px -8px rgba(0, 0, 0, 0.5) !important;
}

/* ---------- Inputs ---------- */
input[type='text'], textarea, .gr-textbox textarea, .gr-textbox input,
.gr-dropdown {
    background: var(--dca-surface-2) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    color: var(--dca-text) !important;
    transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
}

input:focus, textarea:focus, .gr-textbox textarea:focus {
    border-color: var(--dca-accent) !important;
    box-shadow: 0 0 0 3px var(--dca-accent-soft) !important;
    outline: none !important;
}

/* ---------- Radio / Checkbox ---------- */
.gr-radio label, .gr-checkbox label {
    background: var(--dca-surface-2) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    transition: all 0.15s ease !important;
}
.gr-radio label:has(input:checked) {
    background: var(--dca-accent-soft) !important;
    border-color: var(--dca-accent) !important;
    color: var(--dca-accent-2) !important;
}

/* ---------- Chatbot — refined glass surface ---------- */
.chatbot, .chat-bubble, [data-testid='chatbot'] {
    border-radius: 18px !important;
    border: 1px solid var(--dca-border) !important;
    background:
        radial-gradient(ellipse 80% 50% at 50% 0%, rgba(167, 139, 250, 0.04), transparent 60%),
        rgba(18, 18, 22, 0.5) !important;
    backdrop-filter: blur(20px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(160%) !important;
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.04) inset,
        0 20px 60px -16px rgba(0, 0, 0, 0.5) !important;
    overflow: hidden !important;
}

/* Chatbot internal label "Data Cleaning Agent" — becomes a chip */
.chatbot .label, [data-testid='chatbot'] .label,
.chatbot > div:first-child > span:first-child {
    background: linear-gradient(135deg, rgba(167, 139, 250, 0.2), rgba(196, 181, 253, 0.1)) !important;
    border: 1px solid rgba(167, 139, 250, 0.3) !important;
    border-radius: 999px !important;
    padding: 4px 12px !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    color: var(--dca-accent-2) !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    backdrop-filter: blur(10px);
}

/* Empty state — luminous accent text */
.chatbot:empty::before,
.chatbot[data-empty='true']::before,
.placeholder, .empty {
    background: linear-gradient(135deg, var(--dca-text-3), var(--dca-accent-2)) !important;
    -webkit-background-clip: text !important;
    background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    font-size: 15px !important;
    font-weight: 500 !important;
    letter-spacing: -0.005em !important;
}

.message {
    border-radius: 14px !important;
    padding: 14px 18px !important;
    line-height: 1.65 !important;
    font-size: 14px !important;
    transition: transform 0.2s ease;
}

/* Agent bubble — frosted surface, refined */
.message[data-testid='bot'], .message.bot, .bot-row .message {
    background: rgba(255, 255, 255, 0.035) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    box-shadow: 0 2px 8px rgba(0, 0, 0, 0.15) !important;
}

/* User bubble — luminous violet w/ richer gradient */
.message[data-testid='user'], .message.user, .user-row .message {
    background: linear-gradient(135deg,
        rgba(167, 139, 250, 0.22),
        rgba(99, 102, 241, 0.16) 60%,
        rgba(196, 181, 253, 0.12)) !important;
    border: 1px solid rgba(167, 139, 250, 0.35) !important;
    box-shadow:
        0 4px 16px rgba(167, 139, 250, 0.18),
        0 1px 0 rgba(255, 255, 255, 0.1) inset !important;
    color: #fff !important;
}

/* ---------- Chat input + send button — unified docked card ---------- */
.gradio-container .gr-textbox textarea,
.gradio-container .gr-textbox input,
.gradio-container textarea.scroll-hide {
    background: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 12px !important;
    padding: 14px 18px !important;
    font-size: 14px !important;
    color: var(--dca-text) !important;
    transition: all 0.2s ease !important;
    backdrop-filter: blur(12px);
}

.gradio-container .gr-textbox textarea::placeholder,
.gradio-container .gr-textbox input::placeholder {
    color: var(--dca-text-3) !important;
    font-weight: 400 !important;
}

.gradio-container .gr-textbox textarea:focus,
.gradio-container .gr-textbox input:focus {
    border-color: rgba(167, 139, 250, 0.5) !important;
    background: rgba(255, 255, 255, 0.06) !important;
    box-shadow:
        0 0 0 4px rgba(167, 139, 250, 0.1),
        0 8px 24px rgba(167, 139, 250, 0.08) !important;
    outline: none !important;
}

/* ---------- Dataframe ---------- */
.gr-dataframe, table.gr-table {
    border-radius: 10px !important;
    border-color: var(--dca-border) !important;
}
.gr-dataframe th {
    background: var(--dca-surface-2) !important;
    color: var(--dca-text-2) !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em !important;
    text-transform: uppercase !important;
    font-size: 11px !important;
}

/* ---------- File upload — luminous drop zone ---------- */
.gr-file, .gr-file-upload,
[data-testid='file'], [data-testid='file-upload'],
.file-upload, .file_upload {
    background:
        radial-gradient(ellipse 80% 60% at 50% 50%, rgba(167, 139, 250, 0.08), transparent 70%),
        linear-gradient(135deg, rgba(255, 255, 255, 0.02), rgba(255, 255, 255, 0.01)) !important;
    backdrop-filter: blur(20px) saturate(160%) !important;
    -webkit-backdrop-filter: blur(20px) saturate(160%) !important;
    border: 1.5px dashed rgba(167, 139, 250, 0.28) !important;
    border-radius: 16px !important;
    min-height: 180px !important;
    padding: 28px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    position: relative !important;
    overflow: hidden !important;
}

/* Hover: stronger glow + tighter dashes */
.gr-file:hover, .gr-file-upload:hover,
[data-testid='file']:hover, [data-testid='file-upload']:hover {
    border-color: rgba(167, 139, 250, 0.65) !important;
    background:
        radial-gradient(ellipse 80% 60% at 50% 50%, rgba(167, 139, 250, 0.15), transparent 70%),
        linear-gradient(135deg, rgba(167, 139, 250, 0.04), rgba(99, 102, 241, 0.03)) !important;
    box-shadow:
        0 0 0 1px rgba(167, 139, 250, 0.15),
        0 0 60px rgba(167, 139, 250, 0.18),
        inset 0 0 80px rgba(167, 139, 250, 0.05) !important;
    transform: translateY(-2px);
}

/* Upload icon — glowing accent */
.gr-file svg, .gr-file-upload svg,
[data-testid='file'] svg, [data-testid='file-upload'] svg {
    color: var(--dca-accent) !important;
    fill: var(--dca-accent) !important;
    filter: drop-shadow(0 0 12px var(--dca-accent-glow));
    transition: transform 0.3s ease !important;
}

.gr-file:hover svg, .gr-file-upload:hover svg {
    transform: translateY(-3px) scale(1.05);
}

/* "Drop file here" hint text */
.gr-file .text, .gr-file-upload .text,
[data-testid='file'] .text {
    color: var(--dca-text-2) !important;
    font-weight: 500 !important;
    font-size: 14px !important;
    letter-spacing: -0.005em !important;
}

/* "Or click to upload" subtitle */
.gr-file .or, .gr-file-upload .or,
[data-testid='file'] .or {
    color: var(--dca-text-3) !important;
    font-size: 12px !important;
    margin: 8px 0 !important;
}

/* When a file IS uploaded — show as pill chip */
.gr-file .file-preview, .gr-file-upload .file-preview,
.file-name, [data-testid='file-name'] {
    background: rgba(167, 139, 250, 0.1) !important;
    border: 1px solid rgba(167, 139, 250, 0.25) !important;
    border-radius: 8px !important;
    padding: 8px 12px !important;
    color: var(--dca-text) !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}

/* ---------- Progress bar (custom HTML) ---------- */
.progress-container {
    margin: 14px 0 18px 0;
    padding: 16px 20px;
    background: rgba(22, 22, 26, 0.6);
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border-radius: 12px;
    border: 1px solid var(--dca-border);
    box-shadow:
        0 1px 0 rgba(255, 255, 255, 0.04) inset,
        0 8px 24px -4px rgba(0, 0, 0, 0.3);
}

.progress-label {
    font-size: 13px;
    color: var(--dca-text);
    margin-bottom: 12px;
    font-weight: 500;
    letter-spacing: -0.005em;
    display: flex;
    align-items: center;
    gap: 8px;
}

.progress-label::before {
    content: "";
    display: inline-block;
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--dca-accent);
    box-shadow: 0 0 8px var(--dca-accent-glow);
    animation: pulse-dot 2s ease-in-out infinite;
}

@keyframes pulse-dot {
    0%, 100% { opacity: 0.6; transform: scale(0.85); }
    50%      { opacity: 1; transform: scale(1); }
}

.progress-bar-bg {
    background: rgba(255, 255, 255, 0.05);
    border-radius: 6px;
    height: 5px;
    overflow: hidden;
    position: relative;
}

.progress-bar-fill {
    background: linear-gradient(90deg, #7c3aed 0%, #a78bfa 50%, #c4b5fd 100%);
    height: 100%;
    border-radius: 6px;
    transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow:
        0 0 12px var(--dca-accent-glow),
        0 0 4px var(--dca-accent);
    position: relative;
}

/* Heartbeat shimmer — runs while pct < 100 */
.progress-bar-fill.alive::after {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    background: linear-gradient(90deg,
        transparent 0%,
        rgba(255, 255, 255, 0.35) 50%,
        transparent 100%);
    animation: shimmer 1.8s linear infinite;
}
@keyframes shimmer {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
}

/* ---------- Section headers (### Settings / ### Downloads) ---------- */
.markdown h3, .prose h3 {
    color: var(--dca-text-3) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    margin-top: 24px !important;
    margin-bottom: 12px !important;
    display: flex;
    align-items: center;
    gap: 10px;
}

.markdown h3::after {
    content: "";
    flex: 1;
    height: 1px;
    background: linear-gradient(90deg, var(--dca-border-2), transparent);
}

/* Code in chat */
code, pre {
    font-family: 'JetBrains Mono', ui-monospace, 'SF Mono', Menlo, monospace !important;
    background: var(--dca-surface-2) !important;
    color: var(--dca-accent-2) !important;
    border-radius: 4px !important;
    padding: 1px 6px !important;
    font-size: 0.9em !important;
}

/* ---------- Scrollbar ---------- */
*::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}
*::-webkit-scrollbar-track {
    background: transparent;
}
*::-webkit-scrollbar-thumb {
    background: var(--dca-border-2);
    border-radius: 4px;
}
*::-webkit-scrollbar-thumb:hover {
    background: var(--dca-text-3);
}

/* ---------- Misc polish ---------- */
footer { visibility: hidden !important; }

/* Soft fade-in for chat bubbles */
.message {
    animation: fadeInUp 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(4px); }
    to   { opacity: 1; transform: translateY(0); }
}

/* ============================================================
   Professional data-workbench override
   Keeps the interaction model, replaces the visual language.
   ============================================================ */

:root {
    --dca-bg: #f6f7f9;
    --dca-page: #ffffff;
    --dca-panel: #ffffff;
    --dca-panel-2: #f9fafb;
    --dca-border: #e4e7ec;
    --dca-border-2: #cfd4dc;
    --dca-text: #101828;
    --dca-text-2: #475467;
    --dca-text-3: #667085;
    --dca-muted: #98a2b3;
    --dca-accent: #2563eb;
    --dca-accent-2: #0f766e;
    --dca-accent-soft: #eff6ff;
    --dca-success: #0f766e;
    --dca-danger: #b42318;
    --dca-warning: #b54708;
    --dca-shadow: 0 1px 2px rgba(16, 24, 40, 0.06), 0 8px 24px rgba(16, 24, 40, 0.06);
}

body, gradio-app {
    background:
        linear-gradient(180deg, #f8fafc 0%, #f6f7f9 42%, #eef2f6 100%) !important;
    background-attachment: fixed !important;
    color: var(--dca-text) !important;
}

gradio-app::before {
    display: none !important;
}

*, .gradio-container * {
    letter-spacing: 0 !important;
}

.gradio-container {
    max-width: 1320px !important;
    padding: 28px 28px 36px !important;
    color: var(--dca-text) !important;
}

.gradio-container > .markdown:first-of-type {
    background: var(--dca-page) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--dca-shadow) !important;
    padding: 22px 24px !important;
    margin-bottom: 18px !important;
}

.gradio-container > .markdown:first-of-type h1,
.gradio-container > .markdown:first-of-type p:first-of-type strong {
    -webkit-text-fill-color: var(--dca-text) !important;
    background: none !important;
    color: var(--dca-text) !important;
    font-size: 30px !important;
    font-weight: 700 !important;
    line-height: 1.15 !important;
    text-shadow: none !important;
    margin: 0 0 6px !important;
}

.gradio-container > .markdown:first-of-type p {
    color: var(--dca-text-2) !important;
    font-size: 14px !important;
    line-height: 1.45 !important;
    margin: 0 !important;
}

h1, h2, h3 {
    color: var(--dca-text) !important;
    letter-spacing: 0 !important;
}

.markdown h3, .prose h3 {
    color: var(--dca-text-2) !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    margin: 18px 0 10px !important;
}

.markdown h3::after {
    background: var(--dca-border) !important;
}

.gr-form, .gr-block, .gr-panel, .gr-box {
    background: var(--dca-panel) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--dca-shadow) !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

button.gr-button, button.lg, button.sm, button[type='button'] {
    border-radius: 8px !important;
    border: 1px solid var(--dca-border-2) !important;
    background: #ffffff !important;
    color: var(--dca-text) !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05) !important;
    font-weight: 600 !important;
    min-height: 38px !important;
    transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease !important;
}

button.gr-button::before {
    display: none !important;
}

button.gr-button:hover {
    transform: none !important;
    background: var(--dca-panel-2) !important;
    border-color: #b8c0cc !important;
    box-shadow: 0 2px 4px rgba(16, 24, 40, 0.08) !important;
}

button.primary {
    background: var(--dca-accent) !important;
    border-color: var(--dca-accent) !important;
    color: #ffffff !important;
    text-shadow: none !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.08), 0 0 0 1px rgba(37, 99, 235, 0.08) !important;
}

button.primary:hover {
    background: #1d4ed8 !important;
    border-color: #1d4ed8 !important;
    box-shadow: 0 2px 6px rgba(37, 99, 235, 0.22) !important;
}

button.stop {
    background: #ffffff !important;
    border-color: #fecdca !important;
    color: var(--dca-danger) !important;
    box-shadow: none !important;
}

button.stop:hover {
    background: #fff5f3 !important;
    border-color: #fda29b !important;
    box-shadow: 0 2px 4px rgba(180, 35, 24, 0.08) !important;
}

button.secondary {
    background: #ffffff !important;
    color: var(--dca-text) !important;
    backdrop-filter: none !important;
}

input[type='text'], textarea, .gr-textbox textarea, .gr-textbox input,
.gr-dropdown, .gr-radio label, .gr-checkbox label {
    background: #ffffff !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    color: var(--dca-text) !important;
    box-shadow: none !important;
}

input:focus, textarea:focus, .gr-textbox textarea:focus,
.gr-textbox input:focus {
    border-color: var(--dca-accent) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12) !important;
}

.gr-radio label:has(input:checked) {
    background: var(--dca-accent-soft) !important;
    border-color: #93c5fd !important;
    color: #1e40af !important;
}

.gr-file, .gr-file-upload,
[data-testid='file'], [data-testid='file-upload'],
.file-upload, .file_upload {
    background: #ffffff !important;
    border: 1px dashed #b8c0cc !important;
    border-radius: 8px !important;
    min-height: 150px !important;
    padding: 22px !important;
    box-shadow: none !important;
    transform: none !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

.gr-file:hover, .gr-file-upload:hover,
[data-testid='file']:hover, [data-testid='file-upload']:hover {
    background: #f8fbff !important;
    border-color: var(--dca-accent) !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.08) !important;
    transform: none !important;
}

.gr-file svg, .gr-file-upload svg,
[data-testid='file'] svg, [data-testid='file-upload'] svg {
    color: var(--dca-accent) !important;
    fill: var(--dca-accent) !important;
    filter: none !important;
    transform: none !important;
}

.gr-file .text, .gr-file-upload .text,
[data-testid='file'] .text {
    color: var(--dca-text-2) !important;
    font-weight: 600 !important;
}

.gr-file .or, .gr-file-upload .or,
[data-testid='file'] .or {
    color: var(--dca-muted) !important;
}

.chatbot, .chat-bubble, [data-testid='chatbot'] {
    background: #ffffff !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--dca-shadow) !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

.chatbot .label, [data-testid='chatbot'] .label,
.chatbot > div:first-child > span:first-child {
    background: #f2f4f7 !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 999px !important;
    color: var(--dca-text-2) !important;
    box-shadow: none !important;
    backdrop-filter: none !important;
}

.message {
    border-radius: 8px !important;
    padding: 12px 14px !important;
    line-height: 1.55 !important;
    font-size: 14px !important;
    animation: none !important;
}

.message[data-testid='bot'], .message.bot, .bot-row .message {
    background: #f9fafb !important;
    border: 1px solid var(--dca-border) !important;
    box-shadow: none !important;
    color: var(--dca-text) !important;
}

.message[data-testid='user'], .message.user, .user-row .message {
    background: #eff6ff !important;
    border: 1px solid #bfdbfe !important;
    color: #1e3a8a !important;
    box-shadow: none !important;
}

.gradio-container .gr-textbox textarea,
.gradio-container .gr-textbox input,
.gradio-container textarea.scroll-hide {
    background: #ffffff !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    color: var(--dca-text) !important;
    padding: 12px 14px !important;
    backdrop-filter: none !important;
}

.gradio-container .gr-textbox textarea::placeholder,
.gradio-container .gr-textbox input::placeholder {
    color: var(--dca-muted) !important;
}

.progress-container {
    margin: 12px 0 16px 0 !important;
    padding: 14px 16px !important;
    background: #ffffff !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--dca-shadow) !important;
    backdrop-filter: none !important;
    -webkit-backdrop-filter: none !important;
}

.progress-label {
    color: var(--dca-text-2) !important;
    font-size: 13px !important;
    font-weight: 600 !important;
    margin-bottom: 10px !important;
}

.progress-label::before {
    background: var(--dca-success) !important;
    box-shadow: none !important;
    animation: none !important;
}

.progress-bar-bg {
    background: #edf0f3 !important;
    border-radius: 999px !important;
    height: 6px !important;
}

.progress-bar-fill {
    background: linear-gradient(90deg, var(--dca-accent), var(--dca-accent-2)) !important;
    box-shadow: none !important;
    border-radius: 999px !important;
}

.progress-bar-fill.alive::after {
    display: none !important;
}

.gr-dataframe, table.gr-table {
    background: #ffffff !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 8px !important;
    box-shadow: var(--dca-shadow) !important;
}

.gr-dataframe th {
    background: #f9fafb !important;
    color: var(--dca-text-2) !important;
    font-weight: 700 !important;
    letter-spacing: 0.03em !important;
    text-transform: uppercase !important;
    font-size: 11px !important;
}

.gr-dataframe td {
    color: var(--dca-text) !important;
    border-color: #eef0f3 !important;
}

code, pre {
    background: #f2f4f7 !important;
    color: #0f172a !important;
    border: 1px solid #e4e7ec !important;
    border-radius: 6px !important;
}

*::-webkit-scrollbar-thumb {
    background: #cfd4dc !important;
}

*::-webkit-scrollbar-thumb:hover {
    background: #98a2b3 !important;
}

/* ---------- Stable component overrides via explicit dca-* classes ---------- */
.dca-hero {
    background: #ffffff !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05) !important;
    padding: 24px 28px !important;
    margin-bottom: 20px !important;
}

.dca-hero h1 {
    color: #111827 !important;
    font-size: 30px !important;
    font-weight: 750 !important;
    line-height: 1.15 !important;
    margin: 0 0 8px !important;
    background: none !important;
    -webkit-text-fill-color: #111827 !important;
    text-shadow: none !important;
}

.dca-hero p {
    color: #4b5563 !important;
    font-size: 14px !important;
    line-height: 1.5 !important;
    margin: 0 !important;
}

.dca-shell {
    align-items: flex-start !important;
    gap: 16px !important;
}

.dca-sidebar,
.dca-main {
    background: transparent !important;
}

.dca-section-title h3 {
    color: #374151 !important;
    font-size: 12px !important;
    font-weight: 700 !important;
    letter-spacing: 0.08em !important;
    margin: 16px 0 10px !important;
}

.dca-section-title h3::after {
    background: #e5e7eb !important;
}

.dca-upload,
.dca-upload > *,
.dca-upload [data-testid],
.dca-upload .wrap,
.dca-upload .container,
.dca-upload label {
    background: #ffffff !important;
    color: #111827 !important;
    border-color: #d1d5db !important;
}

.dca-upload {
    border: 1px dashed #cbd5e1 !important;
    border-radius: 10px !important;
    min-height: 156px !important;
    box-shadow: none !important;
}

.dca-upload:hover {
    border-color: #2563eb !important;
    background: #f8fbff !important;
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.08) !important;
}

.dca-upload svg {
    color: #2563eb !important;
    fill: #2563eb !important;
    filter: none !important;
}

.dca-file-status textarea,
.dca-file-status input {
    background: #ffffff !important;
    color: #4b5563 !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
}

.dca-control-card,
.dca-control-card > .wrap,
.dca-control-card .wrap,
.dca-control-card fieldset,
.dca-control-card .container {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.04) !important;
}

.dca-control-card label,
.dca-control-card span,
.dca-control-card p {
    color: #374151 !important;
}

.dca-control-card label:has(input:checked) {
    background: #eff6ff !important;
    border-color: #bfdbfe !important;
    color: #1d4ed8 !important;
}

.dca-action-grid {
    display: grid !important;
    grid-template-columns: 1fr !important;
    gap: 10px !important;
    margin-top: 14px !important;
}

.dca-action-grid button {
    width: 100% !important;
}

.dca-status-text {
    color: #4b5563 !important;
    min-height: 20px !important;
}

.dca-download,
.dca-download > *,
.dca-download [data-testid] {
    background: #ffffff !important;
    color: #111827 !important;
    border-color: #e5e7eb !important;
}

.dca-chat,
.dca-chat > *,
.dca-chat .wrap,
.dca-chat .container,
.dca-chat [data-testid="chatbot"] {
    background: #ffffff !important;
    color: #111827 !important;
    border-color: #e5e7eb !important;
}

.dca-chat {
    border: 1px solid #e5e7eb !important;
    border-radius: 10px !important;
    box-shadow: 0 1px 2px rgba(16, 24, 40, 0.05), 0 12px 30px rgba(16, 24, 40, 0.05) !important;
    overflow: hidden !important;
}

.dca-chat .message,
.dca-chat .bubble,
.dca-chat [data-testid*="bot"] {
    background: #f9fafb !important;
    color: #111827 !important;
    border: 1px solid #e5e7eb !important;
}

.dca-chat [data-testid*="user"] {
    background: #eff6ff !important;
    color: #1e3a8a !important;
    border: 1px solid #bfdbfe !important;
}

.dca-chat-input-row {
    gap: 12px !important;
    margin-top: 12px !important;
}

.dca-chat-input textarea,
.dca-chat-input input {
    background: #ffffff !important;
    color: #111827 !important;
    border: 1px solid #d1d5db !important;
    border-radius: 8px !important;
}

.dca-quick-actions {
    gap: 12px !important;
}

.dca-preview-grid {
    gap: 16px !important;
}

.dca-dataframe,
.dca-dataframe > *,
.dca-dataframe table,
.dca-dataframe [data-testid] {
    background: #ffffff !important;
    color: #111827 !important;
    border-color: #e5e7eb !important;
}

.dca-dataframe th {
    background: #f9fafb !important;
    color: #374151 !important;
}

.dca-dataframe td {
    background: #ffffff !important;
    color: #111827 !important;
}

@media (max-width: 900px) {
    .gradio-container {
        padding: 16px !important;
    }

    .dca-hero {
        padding: 18px !important;
    }

    .dca-hero h1 {
        font-size: 24px !important;
    }
}
"""

# Final UI skin. A single coherent dark operations-console theme.
_CSS_EXTRA = """
:root {
    --dca-bg: #070b12;
    --dca-bg-2: #0a111c;
    --dca-card: #0d1522;
    --dca-card-2: #111c2c;
    --dca-card-3: #152236;
    --dca-border: #1f3148;
    --dca-border-strong: #31506f;
    --dca-text: #e6edf6;
    --dca-muted: #93a4bb;
    --dca-subtle: #607089;
    --dca-blue: #38bdf8;
    --dca-cyan: #22d3ee;
    --dca-green: #2dd4bf;
    --dca-red: #fb7185;
    --dca-shadow: 0 18px 48px rgba(0, 0, 0, 0.34), inset 0 1px 0 rgba(255, 255, 255, 0.03);
}

html, body, gradio-app {
    background:
        linear-gradient(180deg, #07101b 0%, #070b12 42%, #05080d 100%) !important;
    color: var(--dca-text) !important;
}

body::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background-image:
        linear-gradient(rgba(56, 189, 248, 0.035) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56, 189, 248, 0.035) 1px, transparent 1px);
    background-size: 36px 36px;
    mask-image: linear-gradient(180deg, black 0%, transparent 78%);
}

*, .gradio-container * {
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif !important;
    letter-spacing: 0 !important;
}

.gradio-container {
    width: min(96vw, 1760px) !important;
    max-width: none !important;
    padding: 24px 32px 40px !important;
}

footer { display: none !important; }

.dca-hero {
    background: linear-gradient(180deg, rgba(17, 28, 44, 0.94), rgba(13, 21, 34, 0.94)) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--dca-shadow) !important;
    padding: 22px 26px !important;
    margin: 0 0 18px !important;
    position: relative !important;
    overflow: hidden !important;
}

.dca-hero::before {
    content: "AGENT CONTROL PLANE";
    display: block;
    color: var(--dca-cyan);
    font-family: "JetBrains Mono", ui-monospace, monospace !important;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.16em !important;
    margin-bottom: 10px;
}

.dca-hero h1 {
    margin: 0 0 8px !important;
    color: var(--dca-text) !important;
    font-size: 34px !important;
    font-weight: 750 !important;
    line-height: 1.12 !important;
}

.dca-hero p {
    margin: 0 !important;
    color: var(--dca-muted) !important;
    font-size: 14px !important;
}

.dca-shell {
    align-items: flex-start !important;
    display: grid !important;
    grid-template-columns: 340px minmax(760px, 1fr) !important;
    gap: 22px !important;
    width: 100% !important;
}

.dca-sidebar {
    background: linear-gradient(180deg, rgba(13, 21, 34, 0.98), rgba(10, 17, 28, 0.98)) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--dca-shadow) !important;
    padding: 16px !important;
    width: 100% !important;
}

.dca-main {
    min-width: 0 !important;
    width: 100% !important;
    display: grid !important;
    grid-template-rows: auto auto auto auto !important;
    gap: 12px !important;
}

.dca-section-title h3 {
    color: var(--dca-muted) !important;
    font-size: 12px !important;
    font-weight: 750 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    margin: 0 0 12px !important;
}

.dca-upload {
    min-height: 150px !important;
    border: 1px dashed var(--dca-border-strong) !important;
    border-radius: 12px !important;
    background: rgba(7, 11, 18, 0.48) !important;
    box-shadow: none !important;
}

.dca-upload:hover {
    border-color: var(--dca-cyan) !important;
    background: rgba(17, 28, 44, 0.72) !important;
}

.dca-upload * {
    color: var(--dca-text) !important;
}

.dca-upload svg {
    color: var(--dca-cyan) !important;
    fill: var(--dca-cyan) !important;
}

.dca-file-status textarea,
.dca-file-status input,
.dca-chat-input textarea,
.dca-chat-input input {
    background: rgba(7, 11, 18, 0.72) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 10px !important;
    color: var(--dca-text) !important;
    box-shadow: none !important;
}

.dca-control-card {
    background: rgba(17, 28, 44, 0.72) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 12px !important;
    padding: 10px 12px !important;
    box-shadow: none !important;
}

.dca-control-card label,
.dca-control-card span,
.dca-control-card p {
    color: var(--dca-text) !important;
}

.dca-control-card label:has(input:checked) {
    background: rgba(56, 189, 248, 0.14) !important;
    border-color: rgba(56, 189, 248, 0.42) !important;
    color: var(--dca-text) !important;
}

.dca-action-grid {
    display: grid !important;
    grid-template-columns: 1.4fr 0.8fr 0.8fr !important;
    gap: 10px !important;
    margin: 0 0 12px !important;
}

button.gr-button {
    border-radius: 10px !important;
    border: 1px solid var(--dca-border) !important;
    background: rgba(17, 28, 44, 0.92) !important;
    color: var(--dca-text) !important;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04) !important;
    font-weight: 650 !important;
    min-height: 39px !important;
}

button.gr-button:hover {
    background: rgba(21, 34, 54, 1) !important;
    border-color: var(--dca-border-strong) !important;
}

button.primary {
    background: linear-gradient(135deg, #0ea5e9, #2563eb) !important;
    border-color: rgba(56, 189, 248, 0.65) !important;
    color: #ffffff !important;
    box-shadow: 0 10px 26px rgba(37, 99, 235, 0.25) !important;
}

button.primary:hover {
    background: linear-gradient(135deg, #38bdf8, #2563eb) !important;
}

button.stop {
    background: rgba(251, 113, 133, 0.08) !important;
    border-color: rgba(251, 113, 133, 0.32) !important;
    color: var(--dca-red) !important;
}

button.stop:hover {
    background: rgba(251, 113, 133, 0.14) !important;
}

.dca-status-text {
    min-height: 18px !important;
    color: var(--dca-muted) !important;
}

.dca-sidebar-status {
    margin-top: 12px !important;
}

.dca-download {
    background: rgba(17, 28, 44, 0.72) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 12px !important;
}

.dca-download-grid {
    display: grid !important;
    grid-template-columns: 1fr 1fr !important;
    gap: 10px !important;
}

.dca-chat {
    background: linear-gradient(180deg, rgba(13, 21, 34, 0.98), rgba(8, 13, 22, 0.98)) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--dca-shadow) !important;
    overflow: hidden !important;
    min-height: 520px !important;
}

.dca-chat,
.dca-chat *,
.dca-chat [data-testid="chatbot"] {
    color: var(--dca-text) !important;
}

.dca-chat [data-testid="chatbot"],
.dca-chat .wrap,
.dca-chat .container {
    background: transparent !important;
}

.dca-chat .message,
.dca-chat .bubble,
.dca-chat [data-testid*="bot"] {
    background: rgba(21, 34, 54, 0.82) !important;
    color: var(--dca-text) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 10px !important;
    box-shadow: none !important;
}

.dca-chat [data-testid*="user"] {
    background: rgba(56, 189, 248, 0.14) !important;
    color: var(--dca-text) !important;
    border: 1px solid rgba(56, 189, 248, 0.35) !important;
}

.dca-chat-input-row,
.dca-quick-actions,
.dca-preview-grid {
    gap: 12px !important;
    width: 100% !important;
}

.dca-chat-input-row {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) 180px !important;
}

.dca-quick-actions {
    display: grid !important;
    grid-template-columns: 1fr 1fr !important;
}

.dca-preview-grid {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
}

.dca-lower-grid {
    display: grid !important;
    grid-template-columns: minmax(320px, 0.9fr) minmax(520px, 1.6fr) !important;
    gap: 14px !important;
    align-items: stretch !important;
}

.dca-run-panel,
.dca-preview-panel {
    background: linear-gradient(180deg, rgba(13, 21, 34, 0.98), rgba(10, 17, 28, 0.98)) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 14px !important;
    box-shadow: var(--dca-shadow) !important;
    padding: 14px !important;
    min-width: 0 !important;
}

.dca-run-panel .dca-section-title h3,
.dca-preview-panel .dca-section-title h3 {
    margin-top: 0 !important;
}

.progress-container {
    margin: 12px 0 14px !important;
    padding: 13px 15px !important;
    background: rgba(13, 21, 34, 0.94) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 12px !important;
    box-shadow: none !important;
}

.progress-label {
    color: var(--dca-muted) !important;
    font-size: 13px !important;
    font-weight: 650 !important;
    margin-bottom: 9px !important;
}

.progress-bar-bg {
    height: 7px !important;
    background: rgba(96, 112, 137, 0.24) !important;
    border-radius: 999px !important;
    overflow: hidden !important;
}

.progress-bar-fill {
    height: 100% !important;
    background: linear-gradient(90deg, var(--dca-cyan), var(--dca-green)) !important;
    border-radius: 999px !important;
}

.dca-dataframe {
    background: var(--dca-card) !important;
    border: 1px solid var(--dca-border) !important;
    border-radius: 12px !important;
    box-shadow: none !important;
    overflow: hidden !important;
}

.dca-dataframe table,
.dca-dataframe th,
.dca-dataframe td {
    background: var(--dca-card) !important;
    color: var(--dca-text) !important;
    border-color: var(--dca-border) !important;
}

.dca-dataframe th {
    background: var(--dca-card-2) !important;
    color: var(--dca-muted) !important;
    font-weight: 750 !important;
}

code, pre {
    background: rgba(7, 11, 18, 0.92) !important;
    color: var(--dca-cyan) !important;
    border-radius: 6px !important;
}

@media (max-width: 900px) {
    .gradio-container {
        padding: 16px !important;
    }
    .dca-hero h1 {
        font-size: 26px !important;
    }

    .dca-shell {
        display: flex !important;
        flex-direction: column !important;
    }

    .dca-chat-input-row,
    .dca-preview-grid,
    .dca-lower-grid,
    .dca-action-grid,
    .dca-download-grid {
        display: flex !important;
        flex-direction: column !important;
    }
}
"""


# ---------------------------------------------------------------------------
# UI builder
# ---------------------------------------------------------------------------

def build_ui():
    """Build and return the Gradio Blocks interface."""
    import uuid
    lang = "en"  # default for initial render

    with gr.Blocks(title="Data Cleaning Agent") as demo:
        # Per-tab session id, persisted in browser localStorage so chat history
        # survives page refresh. First visit gets an empty value, then we mint
        # a UUID on demo.load if missing.
        session_id_state = gr.BrowserState(default_value="", storage_key="dca_session_id")

        gr.Markdown(_t("title", lang), elem_classes=["dca-hero"])

        with gr.Row(elem_classes=["dca-shell"]):
            # ---- Left panel ----
            with gr.Column(scale=1, min_width=320, elem_classes=["dca-sidebar"]):
                gr.Markdown(_t("settings", lang), elem_classes=["dca-section-title"])
                file_input = gr.File(
                    label="Upload CSV or Excel",
                    file_types=[".csv", ".xlsx", ".xls"],
                    show_label=False,
                    elem_classes=["dca-upload"],
                )
                file_status = gr.Textbox(
                    interactive=False, container=False, show_label=False,
                    placeholder="No file selected",
                    elem_classes=["dca-file-status"],
                )

                mode_radio = gr.Radio(
                    choices=["auto", "interactive"],
                    value="auto",
                    label=_t("mode_label", lang),
                    info=_t("mode_info", lang),
                    elem_classes=["dca-control-card"],
                )

                language_radio = gr.Radio(
                    choices=["English", "中文"],
                    value="English",
                    label=_t("language_label", lang),
                    elem_classes=["dca-control-card"],
                )

                status_text = gr.Markdown("", elem_classes=["dca-status-text dca-sidebar-status"])

            # ---- Right panel ----
            with gr.Column(scale=5, min_width=720, elem_classes=["dca-main"]):
                chatbot = gr.Chatbot(
                    value=[],
                    height=560,
                    layout="bubble",
                    placeholder=_t("waiting_placeholder", lang),
                    label="Data Cleaning Agent",
                    elem_classes=["dca-chat"],
                )

                progress_html = gr.HTML(value="", elem_classes=["dca-progress"])

                with gr.Row(elem_classes=["dca-chat-input-row"]):
                    chat_input = gr.Textbox(
                        placeholder=_t("chat_placeholder", lang),
                        scale=4,
                        interactive=False,
                        show_label=False,
                        container=False,
                        elem_classes=["dca-chat-input"],
                    )
                    send_btn = gr.Button(_t("send_btn", lang), variant="secondary", scale=1)

                # Quick-reply buttons for checkpoints (avoid memorizing DSL).
                with gr.Row(elem_classes=["dca-quick-actions"]):
                    approve_btn = gr.Button(_t("approve_btn", lang), variant="primary", size="sm")
                    reject_btn = gr.Button(_t("reject_btn", lang), variant="secondary", size="sm")

                with gr.Row(elem_classes=["dca-lower-grid"]):
                    with gr.Column(scale=1, elem_classes=["dca-run-panel"]):
                        gr.Markdown("### Run Control", elem_classes=["dca-section-title"])
                        with gr.Row(elem_classes=["dca-action-grid"]):
                            start_btn = gr.Button(_t("start_btn", lang), variant="primary", scale=2)
                            stop_btn = gr.Button(_t("stop_btn", lang), variant="stop", scale=1)
                            clear_btn = gr.Button(_t("clear_btn", lang), scale=1)

                        gr.Markdown(_t("downloads_title", lang), elem_classes=["dca-section-title"])
                        with gr.Row(elem_classes=["dca-download-grid"]):
                            download_csv = gr.File(label="Cleaned CSV", interactive=False, height=72, elem_classes=["dca-download"])
                            download_report = gr.File(label="Report JSON", interactive=False, height=72, elem_classes=["dca-download"])

                    with gr.Column(scale=2, elem_classes=["dca-preview-panel"]):
                        preview_title = gr.Markdown(_t("preview_title", lang), elem_classes=["dca-section-title"])
                        with gr.Row(elem_classes=["dca-preview-grid"]):
                            preview_before = gr.Dataframe(
                                label=_t("preview_before", lang),
                                interactive=False,
                                wrap=True,
                                elem_classes=["dca-dataframe"],
                            )
                            preview_after = gr.Dataframe(
                                label=_t("preview_after", lang),
                                interactive=False,
                                wrap=True,
                                elem_classes=["dca-dataframe"],
                            )

        # Timer to poll the queue
        timer = gr.Timer(value=0.5)

        # ---- Event wiring ----

        def _on_page_load(existing_sid: str):
            """Mint a session id if this is a first visit, then restore chat
            history for returning visits.

            Restoration order: in-memory session → on-disk snapshot → empty.
            The agent run itself is not resumed (worker thread is gone after a
            restart); only chat history + language are restored.
            """
            sid = existing_sid if existing_sid else str(uuid.uuid4())
            s = _ui(sid)
            # If the in-memory session is empty, try disk (survives restarts).
            if not s.chat_history:
                _load_ui_session_from_disk(sid, s)
            chat_value = s.chat_history if s.chat_history else gr.update()
            progress_value = (
                _build_progress_html(s.progress_stage, s.progress_percent, s.language, s.progress_detail)
                if s.progress_stage else gr.update()
            )
            return sid, chat_value, progress_value

        demo.load(
            fn=_on_page_load,
            inputs=[session_id_state],
            outputs=[session_id_state, chatbot, progress_html],
        )

        file_input.change(
            fn=_on_file_upload,
            inputs=[file_input, session_id_state],
            outputs=[file_status, status_text],
        )

        start_btn.click(
            fn=_on_start_run,
            inputs=[file_input, mode_radio, language_radio, session_id_state],
            outputs=[
                chatbot, progress_html, chat_input,
                download_csv, download_report, status_text,
                preview_before, preview_after,
            ],
        )

        timer.tick(
            fn=_poll_events,
            inputs=[session_id_state],
            outputs=[
                chatbot, progress_html, chat_input,
                download_csv, download_report, status_text,
                preview_before, preview_after,
            ],
        )

        send_btn.click(
            fn=_on_send_message,
            inputs=[chat_input, chatbot, session_id_state],
            outputs=[chatbot, chat_input],
        )

        chat_input.submit(
            fn=_on_send_message,
            inputs=[chat_input, chatbot, session_id_state],
            outputs=[chatbot, chat_input],
        )

        stop_btn.click(
            fn=_on_stop_run,
            inputs=[session_id_state],
            outputs=[status_text],
        )

        approve_btn.click(
            fn=lambda sid: _on_quick_reply("approve", sid),
            inputs=[session_id_state],
            outputs=[chatbot],
        )

        reject_btn.click(
            fn=lambda sid: _on_quick_reply("reject", sid),
            inputs=[session_id_state],
            outputs=[chatbot],
        )

        clear_btn.click(
            fn=_on_clear_chat,
            inputs=[session_id_state],
            outputs=[
                chatbot, progress_html, chat_input,
                download_csv, download_report, status_text,
                preview_before, preview_after,
            ],
        )

    return demo


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def main():
    """Launch the Gradio web interface."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Warning: OPENAI_API_KEY is not set.")
        print("The agent needs an LLM to function.")
        print("Set it via environment variable or in your .env file.")
        print()

    demo = build_ui()
    # Theme: neutral base + blue primary. Most visual polish lives in _CSS_EXTRA;
    # the theme sets component defaults so we don't fight Gradio everywhere.
    # don't fight Gradio's stylesheet on every component.
    theme = gr.themes.Base(
        primary_hue="blue",
        secondary_hue="teal",
        neutral_hue="gray",
        font=(
            gr.themes.GoogleFont("Inter"),
            "ui-sans-serif",
            "system-ui",
            "sans-serif",
        ),
        font_mono=(
            gr.themes.GoogleFont("JetBrains Mono"),
            "ui-monospace",
            "Consolas",
            "monospace",
        ),
    )
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    demo.launch(
        server_name="127.0.0.1",
        server_port=server_port,
        share=False,
        css=_CSS_EXTRA,
        theme=theme,
    )


if __name__ == "__main__":
    main()
