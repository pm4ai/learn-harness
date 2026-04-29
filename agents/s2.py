#!/usr/bin/env python3
# Harness: tool dispatch -- expanding what the model can reach.
"""
s02_tool_use.py - Tools

The agent loop from s01 didn't change. We just added tools to the array
and a dispatch map to route calls.

    +----------+      +-------+      +------------------+
    |   User   | ---> |  LLM  | ---> | Tool Dispatch    |
    |  prompt  |      |       |      | {                |
    +----------+      +---+---+      |   bash: run_bash |
                          ^          |   read: run_read |
                          |          |   write: run_wr  |
                          +----------+   edit: run_edit |
                          tool_result| }                |
                                     +------------------+

Key insight: "The loop didn't change at all. I just added tools."
"""

import os
import subprocess
from pathlib import Path

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)

if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# 工作目录和 API 配置
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]
SYSTEM = f"You are a coding agent at {WORKDIR}. Use tools to solve tasks. Act, don't explain."


def safe_path(p: str) -> Path:
    """验证路径在工作目录内，防止目录遍历攻击。"""
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    """执行 shell 命令，带危险命令拦截和超时保护。"""
    dangerous = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
    if any(d in command for d in dangerous):
        return "Error: Dangerous command blocked"

    try:
        result = subprocess.run(command, shell=True, cwd=WORKDIR,
                           capture_output=True, text=True, timeout=120)
        output = (result.stdout + result.stderr).strip()
        return output[:50000] if output else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int = None) -> str:
    """读取文件，支持行数限制。"""
    try:
        content = safe_path(path).read_text()
        lines = content.splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:50000]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    """写入文件，自动创建父目录。"""
    try:
        file_path = safe_path(path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """替换文件中第一次出现的 old_text。"""
    try:
        file_path = safe_path(path)
        content = file_path.read_text()
        if old_text not in content:
            return f"Error: Text not found in {path}"
        file_path.write_text(content.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# 工具名称 -> 处理函数的映射表
TOOL_HANDLERS = {
    "bash":       lambda **kwargs: run_bash(kwargs["command"]),
    "read_file":  lambda **kwargs: run_read(kwargs["path"], kwargs.get("limit")),
    "write_file": lambda **kwargs: run_write(kwargs["path"], kwargs["content"]),
    "edit_file":  lambda **kwargs: run_edit(kwargs["path"], kwargs["old_text"], kwargs["new_text"]),
}

# 向 LLM 注册的工具定义（JSON Schema 格式）
TOOLS = [
    {"name": "bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}},
    {"name": "read_file", "description": "Read file contents.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}, "required": ["path"]}},
    {"name": "write_file", "description": "Write content to file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "edit_file", "description": "Replace exact text in file.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}},
]


def agent_loop(messages: list):
    """核心循环：调用 LLM -> 执行工具 -> 反馈结果，直到任务完成。"""
    while True:
        # ===== 步骤 1：调用 LLM =====
        # 传入当前对话历史，让 LLM 决定下一步行动
        # tools=TOOLS 告诉 LLM 可以使用哪些工具
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )

        # ===== 步骤 2：将 LLM 的响应加入历史 =====
        # 这可能是文本回复，也可能是工具调用请求
        messages.append({"role": "assistant", "content": response.content})

        # ===== 步骤 3：检查 LLM 是否需要调用工具 =====
        # stop_reason="tool_use" 表示 LLM 要调用工具
        # stop_reason="end_turn" 表示 LLM 直接回复，任务完成
        if response.stop_reason != "tool_use":
            return  # 任务完成，退出循环

        # ===== 步骤 4：执行工具调用 =====
        # response.content 是列表，可能包含多个工具调用
        tool_results = []
        for content_item in response.content:
            if content_item.type == "tool_use":
                # 从调度表查找对应工具函数并执行
                handler = TOOL_HANDLERS.get(content_item.name)
                output = handler(**content_item.input) if handler else f"Unknown tool: {content_item.name}"

                # 打印执行日志（带颜色）
                print(f"\033[36m传递给工具的参数是:\033[0m {content_item.input}")
                print(f"\033[36m我刚才调用了工具:\033[0m {content_item.name}")
                print(f"\033[36m工具执行的结果是:\n\033[0m{output[:200]}")

                # 按 API 格式封装结果
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": content_item.id,
                    "content": output
                })

        # ===== 步骤 5：将工具结果反馈给 LLM =====
        # LLM 看到结果后，决定继续调用工具或给出最终回复
        messages.append({"role": "user", "content": tool_results})
        # 继续 while 循环，进入下一轮推理


if __name__ == "__main__":
    # history 在多轮对话间保持，实现上下文记忆
    history = []

    while True:
        try:
            query = input("\033[32mAt your service >> \033[0m")
        except (EOFError, KeyboardInterrupt):
            break

        if query.strip().lower() in ("q", "exit", ""):
            break

        history.append({"role": "user", "content": query})
        agent_loop(history)

        # 提取并显示最终回复
        response_content = history[-1]["content"]
        if isinstance(response_content, list):
            for block in response_content:
                if hasattr(block, "text"):
                    print(f"\033[36m任务最终执行结果是:\n\033[0m{block.text}")

        print()
