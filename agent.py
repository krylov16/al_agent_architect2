"""
ИИ-агент архитектор 1С (al_agent_architect)

Периодически читает задачи из Яндекс Трекера, анализирует ТЗ,
получает метаданные конфигурации 1С через MCP, генерирует технический проект
и записывает его в комментарий задачи.
"""

import asyncio
import json
import logging
import os
import re
import sys
import tempfile
from contextlib import AsyncExitStack
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from mcp.client.stdio import StdioServerParameters, stdio_client

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("agent_architect")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")

TRACKER_TOKEN = os.environ["TRACKER_TOKEN"]
TRACKER_CLOUD_ORG_ID = os.environ["TRACKER_CLOUD_ORG_ID"]

MCP_1C_METADATA_URL = os.getenv(
    "MCP_1C_METADATA_URL", "http://10.210.2.153:8000/mcp"
)
MCP_1C_METADATA_CONNECTION_ID = os.getenv(
    "MCP_1C_METADATA_CONNECTION_ID", "1c_code_metadata_mcp_izbenkafin"
)

MCP_1C_HELP_URL = os.getenv("MCP_1C_HELP_URL", "http://10.210.2.153:8003/mcp")
MCP_1C_HELP_CONNECTION_ID = os.getenv(
    "MCP_1C_HELP_CONNECTION_ID", "1c_help_mcp_8_3_20_2180"
)

TRACKER_QUEUE = os.getenv("TRACKER_QUEUE", "EDIEDO")
TRACKER_STATUS = os.getenv("TRACKER_STATUS", "Backlog разработки")
AGENT_TAG = os.getenv("AGENT_TAG", "check_ai_agent_architect")
POLL_INTERVAL = int(os.getenv("POLL_INTERVAL_SECONDS", "60"))
TASK_DELAY = int(os.getenv("TASK_DELAY_SECONDS", "3"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
MAX_AGENT_STEPS = int(os.getenv("MAX_AGENT_STEPS", "25"))

BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# MCP helpers
# ---------------------------------------------------------------------------
def _extract_text(result) -> str:
    """Pull plain text out of an MCP CallToolResult."""
    parts: list[str] = []
    for block in result.content:
        if hasattr(block, "text"):
            parts.append(block.text)
    return "\n".join(parts) if parts else str(result)


def _extract_json_objects(result) -> list:
    """Parse each content block of an MCP result as a separate JSON object."""
    objects: list = []
    for block in result.content:
        if hasattr(block, "text"):
            try:
                obj = json.loads(block.text)
                objects.append(obj)
            except (json.JSONDecodeError, TypeError):
                pass
    return objects


def _parse_json(text: str):
    """Best-effort JSON parse; returns raw text on failure."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------
class AgentArchitect:
    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self._tracker: ClientSession | None = None
        self._metadata: ClientSession | None = None
        self._help: ClientSession | None = None
        self._llm: ChatOpenAI | None = None
        self._tools: list = []
        self._system_prompt: str = ""

    # -- connections --------------------------------------------------------

    async def connect(self) -> None:
        """Open connections to every MCP server and prepare the LLM."""
        await self._connect_tracker()
        await self._connect_1c_metadata()
        await self._connect_1c_help()
        self._init_llm()
        logger.info("All MCP servers connected, LLM ready")

    async def _connect_tracker(self) -> None:
        logger.info("Connecting to Yandex Tracker MCP (stdio) …")
        # yandex-tracker-mcp uses pydantic-settings with extra="forbid",
        # which reads .env from cwd automatically. We must:
        # 1) pass a clean env without our extra variables
        # 2) set cwd to a temp dir so the child doesn't find our .env
        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k.upper().startswith(("PATH", "SYSTEM", "TEMP", "TMP", "HOME",
                                     "USERPROFILE", "APPDATA", "LOCALAPPDATA",
                                     "PROGRAMFILES", "COMSPEC", "WINDIR",
                                     "UV_"))
        }
        clean_env["TRACKER_TOKEN"] = TRACKER_TOKEN
        clean_env["TRACKER_CLOUD_ORG_ID"] = TRACKER_CLOUD_ORG_ID
        params = StdioServerParameters(
            command="uvx",
            args=["yandex-tracker-mcp@latest"],
            env=clean_env,
            cwd=tempfile.gettempdir(),
        )
        read_stream, write_stream = await self._stack.enter_async_context(
            stdio_client(params)
        )
        self._tracker = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._tracker.initialize()
        logger.info("Yandex Tracker MCP connected")

    async def _connect_1c_metadata(self) -> None:
        logger.info("Connecting to 1C Metadata MCP (Streamable HTTP) …")
        url = (
            f"{MCP_1C_METADATA_URL}?connection_id={MCP_1C_METADATA_CONNECTION_ID}"
            if MCP_1C_METADATA_CONNECTION_ID
            else MCP_1C_METADATA_URL
        )
        read_stream, write_stream, _ = await self._stack.enter_async_context(
            streamablehttp_client(url=url)
        )
        self._metadata = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._metadata.initialize()
        logger.info("1C Metadata MCP connected")

    async def _connect_1c_help(self) -> None:
        logger.info("Connecting to 1C Help MCP (Streamable HTTP) …")
        url = (
            f"{MCP_1C_HELP_URL}?connection_id={MCP_1C_HELP_CONNECTION_ID}"
            if MCP_1C_HELP_CONNECTION_ID
            else MCP_1C_HELP_URL
        )
        read_stream, write_stream, _ = await self._stack.enter_async_context(
            streamablehttp_client(url=url)
        )
        self._help = await self._stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self._help.initialize()
        logger.info("1C Help MCP connected")

    def _init_llm(self) -> None:
        self._llm = ChatOpenAI(
            api_key=OPENAI_API_KEY,
            base_url=OPENAI_BASE_URL,
            model=OPENAI_MODEL,
            temperature=0.2,
        )
        self._tools = self._build_tools()
        self._system_prompt = self._load_system_prompt()

    # -- system prompt ------------------------------------------------------

    @staticmethod
    def _load_system_prompt() -> str:
        path = BASE_DIR / "system_prompt.txt"
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            logger.warning("system_prompt.txt not found, using fallback")
            return "Ты — архитектор ПО на платформе 1С."

    # -- 1C tools for the LLM agent ----------------------------------------

    def _build_tools(self) -> list:
        metadata_session = self._metadata
        help_session = self._help

        @tool
        async def search_1c_metadata(query: str, limit: int = 20) -> str:
            """Поиск объектов метаданных, реквизитов и типов в конфигурации 1С.

            Args:
                query: Имя или описание объекта метаданных.
                       Пример: 'Справочники.Контрагенты.Реквизиты'
                limit: Количество результатов (по умолчанию 20).
            """
            res = await metadata_session.call_tool(
                "metadatasearch", {"query": query, "limit": limit}
            )
            return _extract_text(res)

        @tool
        async def search_1c_code(query: str, limit: int = 5) -> str:
            """Поиск кода в модулях объектов, формах и общих модулях 1С.

            Args:
                query: Код, имя функции, комментарий или фрагмент для поиска.
                limit: Количество результатов (по умолчанию 5).
            """
            res = await metadata_session.call_tool(
                "codesearch", {"query": query, "limit": limit}
            )
            return _extract_text(res)

        @tool
        async def search_1c_help(query: str, limit: int = 5) -> str:
            """Поиск описаний и справки по объектам метаданных 1С.

            Args:
                query: Подробное описание объекта или функциональности.
                limit: Количество результатов (по умолчанию 5).
            """
            res = await metadata_session.call_tool(
                "helpsearch", {"query": query, "limit": limit}
            )
            return _extract_text(res)

        @tool
        async def search_1c_docs(query: str) -> str:
            """Поиск документации по синтаксису встроенного языка 1С.
            Не указывайте в запросе «1С» — инструмент возвращает только 1С-документацию.

            Args:
                query: Поисковый запрос на русском языке.
            """
            res = await help_session.call_tool("docsearch", {"query": query})
            return _extract_text(res)

        return [search_1c_metadata, search_1c_code, search_1c_help, search_1c_docs]

    # -- tracker helpers (with retry) ---------------------------------------

    async def _call_tracker(self, tool_name: str, arguments: dict):
        for attempt in range(MAX_RETRIES):
            try:
                return await self._tracker.call_tool(tool_name, arguments)
            except Exception as exc:
                delay = 2**attempt
                logger.warning(
                    "Tracker %s attempt %d/%d failed: %s — retry in %ds",
                    tool_name,
                    attempt + 1,
                    MAX_RETRIES,
                    exc,
                    delay,
                )
                if attempt == MAX_RETRIES - 1:
                    raise
                await asyncio.sleep(delay)

    # -- workflow steps -----------------------------------------------------

    async def find_tasks(self) -> list[dict]:
        """Return issues matching the queue / status / tag filter."""
        all_issues: list[dict] = []
        page = 1
        while True:
            logger.info("Searching tasks page %d …", page)
            result = await self._call_tracker(
                "issues_find",
                {
                    "query": (
                        f'"Queue": "{TRACKER_QUEUE}" '
                        f'"Status": "{TRACKER_STATUS}" '
                        f'Tags: !"{AGENT_TAG}"'
                    ),
                    "fields": ["key", "summary", "tags"],
                    "page": page,
                    "per_page": 50,
                },
            )

            # MCP may return each issue as a separate content block
            issues = _extract_json_objects(result)
            if not issues:
                text = _extract_text(result)
                data = _parse_json(text)
                if isinstance(data, dict) and "result" in data:
                    issues = data["result"]
                elif isinstance(data, list):
                    issues = data

            if not issues:
                break
            all_issues.extend(issues)
            page += 1

        logger.info("Found %d task(s) to process", len(all_issues))
        return all_issues

    async def get_task_description(self, issue_key: str) -> dict:
        result = await self._call_tracker(
            "issue_get",
            {"issue_id": issue_key, "include_description": True},
        )
        objects = _extract_json_objects(result)
        if objects and isinstance(objects[0], dict):
            return objects[0]
        data = _parse_json(_extract_text(result))
        return data if isinstance(data, dict) else {}

    @staticmethod
    def extract_tz(description: str) -> str:
        """Extract the 'Техническое задание' section; fall back to full text."""
        if not description:
            return ""
        pattern = (
            r"(?:^|\n)#{1,3}\s*Техническое\s+задание\s*\n"
            r"(.*?)"
            r"(?=\n#{1,3}\s|\Z)"
        )
        match = re.search(pattern, description, re.DOTALL | re.IGNORECASE)
        return match.group(1).strip() if match else description

    # -- LLM analysis (manual ReAct loop) ----------------------------------

    async def run_analysis(
        self, issue_key: str, summary: str, tz_text: str
    ) -> str:
        user_content = (
            f"Задача: {issue_key} — {summary}\n\n"
            f"Техническое задание:\n{tz_text}\n\n"
            "Проанализируй техническое задание. "
            "Используй инструменты поиска метаданных, кода и документации 1С, "
            "чтобы изучить затрагиваемые объекты конфигурации. "
            "Затем сформируй технический проект по шаблону из системного промпта."
        )

        llm_with_tools = self._llm.bind_tools(self._tools)
        tools_by_name = {t.name: t for t in self._tools}

        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=user_content),
        ]

        for step in range(MAX_AGENT_STEPS):
            logger.info("  LLM step %d/%d …", step + 1, MAX_AGENT_STEPS)
            response: AIMessage = await llm_with_tools.ainvoke(messages)
            messages.append(response)

            if not response.tool_calls:
                return response.content

            for tc in response.tool_calls:
                fn = tools_by_name.get(tc["name"])
                if fn is None:
                    tool_result = f"Unknown tool: {tc['name']}"
                else:
                    try:
                        tool_result = await fn.ainvoke(tc["args"])
                    except Exception as exc:
                        tool_result = f"Tool error: {exc}"
                        logger.warning(
                            "  Tool %s failed: %s", tc["name"], exc
                        )
                messages.append(
                    ToolMessage(
                        content=str(tool_result), tool_call_id=tc["id"]
                    )
                )

        last_ai = [m for m in messages if isinstance(m, AIMessage)]
        return last_ai[-1].content if last_ai else "Не удалось сформировать проект."

    # -- post results -------------------------------------------------------

    async def post_comment(self, issue_key: str, tech_project: str) -> None:
        text = (
            "**Технический проект (сгенерирован ИИ-агентом архитектором)**\n\n"
            + tech_project
        )
        await self._call_tracker(
            "issue_add_comment",
            {
                "issue_id": issue_key,
                "text": text,
                "is_add_to_followers": False,
            },
        )
        logger.info("Comment posted to %s", issue_key)

    async def add_tag(
        self, issue_key: str, existing_tags: list[str] | None
    ) -> None:
        tags = list(existing_tags) if existing_tags else []
        if AGENT_TAG not in tags:
            tags.append(AGENT_TAG)
        await self._call_tracker(
            "issue_update", {"issue_id": issue_key, "tags": tags}
        )
        logger.info("Tag '%s' added to %s", AGENT_TAG, issue_key)

    # -- single task processing ---------------------------------------------

    async def process_task(self, issue: dict) -> None:
        issue_key = issue.get("key", "???")
        summary = issue.get("summary", "")
        logger.info("=== Processing %s: %s ===", issue_key, summary)

        details = await self.get_task_description(issue_key)
        description = details.get("description", "")
        tags = details.get("tags") or issue.get("tags") or []

        tz = self.extract_tz(description)
        if not tz:
            logger.warning("No description / TZ for %s — skipping", issue_key)
            return

        tech_project = await self.run_analysis(issue_key, summary, tz)
        await self.post_comment(issue_key, tech_project)
        await self.add_tag(issue_key, tags)
        logger.info("=== %s done ===", issue_key)

    # -- main loop ----------------------------------------------------------

    async def run(self) -> None:
        await self.connect()

        while True:
            try:
                issues = await self.find_tasks()
                for issue in issues:
                    try:
                        await self.process_task(issue)
                        await asyncio.sleep(TASK_DELAY)
                    except Exception as exc:
                        logger.error(
                            "Error processing %s: %s",
                            issue.get("key"),
                            exc,
                            exc_info=True,
                        )
            except Exception as exc:
                logger.error(
                    "Error in main loop: %s", exc, exc_info=True
                )

            logger.info("Sleeping %ds before next poll …", POLL_INTERVAL)
            await asyncio.sleep(POLL_INTERVAL)

    async def close(self) -> None:
        await self._stack.aclose()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
async def main() -> None:
    agent = AgentArchitect()
    try:
        await agent.run()
    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down")
    finally:
        await agent.close()


if __name__ == "__main__":
    asyncio.run(main())
