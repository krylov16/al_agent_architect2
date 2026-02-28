# ИИ-агент архитектор 1С (al_agent_architect)

## Назначение

Автономный Python-агент, который выполняет роль **архитектора программного обеспечения** для платформы 1С:Предприятие.

Агент работает в бесконечном цикле:
1. Находит задачи в Яндекс Трекере (очередь `EDIEDO`, статус «Backlog разработки»).
2. Читает техническое задание из описания задачи.
3. С помощью языковой модели (LLM) анализирует ТЗ и исследует существующую конфигурацию 1С.
4. Формирует технический проект доработки.
5. Публикует результат комментарием в задачу и помечает её тегом, чтобы не обрабатывать повторно.

---

## Структура проекта

```
al_agent_architect2/
├── agent.py            ← Основной скрипт агента (единственный файл с кодом)
├── system_prompt.txt   ← Инструкция для LLM (роль, алгоритм, шаблон ответа)
├── .env                ← Секреты и настройки (не попадает в git)
├── .env.example        ← Шаблон .env для новых разработчиков
├── requirements.txt    ← Список зависимостей Python
├── .gitignore          ← Правила исключения файлов из git
└── project_discr.md    ← Этот файл — описание проекта
```

---

## Внешние сервисы (MCP-серверы)

Агент общается с тремя внешними сервисами по протоколу **MCP** (Model Context Protocol):

| Сервис | Транспорт | Для чего |
|--------|-----------|----------|
| **Yandex Tracker** | stdio (локальный процесс `uvx yandex-tracker-mcp`) | Поиск задач, чтение описаний, запись комментариев, установка тегов |
| **1C Metadata** | Streamable HTTP (`http://…:8000/mcp`) | Поиск объектов метаданных, кода и справки по конфигурации 1С |
| **1C Help** | Streamable HTTP (`http://…:8003/mcp`) | Поиск документации по синтаксису встроенного языка 1С |

### Что такое MCP?

MCP — открытый протокол, который позволяет программам вызывать «инструменты» на удалённых серверах.
Каждый MCP-сервер предоставляет набор функций (tools) с JSON-схемой входных/выходных данных.
Агент вызывает эти функции так же, как вызывает обычную функцию в коде, но под капотом идёт
сетевой запрос.

**Два типа транспорта:**
- **stdio** — агент запускает дочерний процесс (`uvx yandex-tracker-mcp`) и общается с ним
  через стандартный ввод/вывод (stdin/stdout), как через трубу (pipe).
- **Streamable HTTP** — агент отправляет HTTP POST-запросы на URL сервера.

---

## Подробный разбор кода (`agent.py`)

### Импорты (строки 9–30)

```python
import asyncio          # Асинхронное программирование (запуск нескольких задач «одновременно»)
import json             # Работа с JSON-форматом (парсинг, сериализация)
import logging          # Логирование (вывод информационных сообщений)
import os               # Доступ к переменным окружения (environment variables)
import re               # Регулярные выражения (поиск по шаблону в тексте)
import sys              # Системные функции (например, sys.stdout для вывода логов)
import tempfile         # Получение пути к временной директории ОС
from contextlib import AsyncExitStack  # Управление несколькими контекстными менеджерами
from pathlib import Path               # Удобная работа с путями к файлам
```

**Сторонние библиотеки:**

```python
from dotenv import load_dotenv         # Загрузка переменных из файла .env в окружение
from langchain_core.messages import ... # Типы сообщений для общения с LLM
from langchain_core.tools import tool  # Декоратор для создания инструментов LLM
from langchain_openai import ChatOpenAI # Клиент для OpenAI-совместимых LLM API
from mcp import ClientSession          # MCP-клиент (сессия общения с MCP-сервером)
from mcp.client.streamable_http import streamablehttp_client  # HTTP-транспорт MCP
from mcp.client.stdio import StdioServerParameters, stdio_client  # Stdio-транспорт MCP
```

> **Что такое `async`?**
> Python поддерживает «асинхронный» стиль программирования. Ключевое слово `async` перед
> функцией означает, что она может «приостановиться» (например, ожидая ответа от сервера)
> и передать управление другим задачам. Ключевое слово `await` — место, где функция ждёт
> результата. Это позволяет одному потоку обслуживать множество сетевых запросов.

---

### Загрузка конфигурации (строки 32–71)

```python
load_dotenv()  # Читает файл .env и добавляет его содержимое в переменные окружения
```

Затем идёт блок чтения переменных окружения:

```python
OPENAI_API_KEY = os.environ["OPENAI_API_KEY"]       # Обязательная — упадёт, если не задана
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "…") # Необязательная — есть значение по умолчанию
```

- `os.environ["KEY"]` — **обязательная** переменная. Если её нет — программа аварийно завершится
  с ошибкой `KeyError`. Это защита: без ключа API или токена трекера работать бессмысленно.
- `os.getenv("KEY", "default")` — **необязательная**. Если не задана, используется значение
  по умолчанию (второй аргумент).
- `int(os.getenv(...))` — преобразование строки в целое число (переменные окружения всегда строки).

```python
BASE_DIR = Path(__file__).resolve().parent
```

`__file__` — встроенная переменная Python, содержащая путь к текущему файлу скрипта.
`resolve()` — получить абсолютный путь. `.parent` — каталог, в котором лежит файл.
Это нужно, чтобы найти `system_prompt.txt` рядом с `agent.py`, независимо от того,
откуда запущен скрипт.

---

### Вспомогательные функции парсинга MCP-ответов (строки 77–104)

MCP-сервер возвращает результат в виде объекта `CallToolResult`, у которого есть
поле `content` — список «блоков» (обычно текстовых). Каждый блок содержит поле `text`
с JSON-строкой.

```python
def _extract_text(result) -> str:
```
Проходит по всем блокам, собирает текст из каждого и склеивает через перевод строки.
Используется для передачи результатов MCP-инструментов обратно в LLM (ей нужен текст).

```python
def _extract_json_objects(result) -> list:
```
Проходит по блокам, парсит **каждый** блок как отдельный JSON-объект и собирает в список.
Это ключевая функция: Yandex Tracker MCP возвращает каждую задачу отдельным блоком
(не массивом), поэтому нужно парсить их по одному.

```python
def _parse_json(text: str):
```
Пытается распарсить строку как JSON. Если не получается — возвращает исходную строку.
Используется как fallback.

---

### Класс `AgentArchitect` (строки 110–485)

Это основной класс агента. Он инкапсулирует (объединяет) всю логику.

#### `__init__` (строки 111–118)

```python
def __init__(self) -> None:
    self._stack = AsyncExitStack()
    self._tracker: ClientSession | None = None
    self._metadata: ClientSession | None = None
    self._help: ClientSession | None = None
    self._llm: ChatOpenAI | None = None
    self._tools: list = []
    self._system_prompt: str = ""
```

- `AsyncExitStack` — менеджер, который держит открытыми все MCP-соединения и
  гарантирует их корректное закрытие при завершении.
- Три `ClientSession` — сессии к трём MCP-серверам (трекер, метаданные 1С, документация 1С).
- `_llm` — клиент языковой модели.
- `_tools` — список инструментов, которые LLM может вызывать.
- `_system_prompt` — текст из `system_prompt.txt`, определяющий роль и поведение LLM.

#### Подключение к Yandex Tracker (`_connect_tracker`, строки 130–159)

```python
clean_env = {
    k: v
    for k, v in os.environ.items()
    if k.upper().startswith(("PATH", "SYSTEM", "TEMP", ...))
}
clean_env["TRACKER_TOKEN"] = TRACKER_TOKEN
clean_env["TRACKER_CLOUD_ORG_ID"] = TRACKER_CLOUD_ORG_ID
```

**Зачем «чистое» окружение?**
Yandex Tracker MCP использует библиотеку `pydantic-settings`, которая:
1. Читает **все** переменные окружения родительского процесса.
2. Читает файл `.env` из **рабочей директории** дочернего процесса.

Если передать наши переменные (`OPENAI_API_KEY`, `MCP_1C_METADATA_URL` и т.д.),
трекер упадёт с ошибкой «Extra inputs are not permitted».

Поэтому:
- Фильтруем окружение, оставляя только системные переменные (`PATH`, `TEMP`, …) и
  `UV_*` (нужны утилите `uvx`).
- Добавляем только две переменные, которые нужны трекеру.
- Устанавливаем `cwd=tempfile.gettempdir()` — рабочую директорию дочернего процесса
  во временную папку, чтобы он не нашёл наш `.env`.

```python
params = StdioServerParameters(
    command="uvx",
    args=["yandex-tracker-mcp@latest"],
    env=clean_env,
    cwd=tempfile.gettempdir(),
)
```

`StdioServerParameters` описывает, какой процесс запустить:
- `command` — исполняемый файл (`uvx` — менеджер Python-пакетов).
- `args` — аргументы командной строки.
- `env` — переменные окружения для дочернего процесса.
- `cwd` — рабочая директория дочернего процесса.

```python
read_stream, write_stream = await self._stack.enter_async_context(
    stdio_client(params)
)
```

`stdio_client(params)` — это **асинхронный контекстный менеджер** (аналог `with open(...)` в синхронном коде). Он запускает дочерний процесс и возвращает два «потока»:
- `read_stream` — для чтения ответов от MCP-сервера.
- `write_stream` — для отправки запросов к MCP-серверу.

`self._stack.enter_async_context(...)` — регистрирует контекст в `AsyncExitStack`,
чтобы при завершении агента соединение корректно закрылось.

```python
self._tracker = await self._stack.enter_async_context(
    ClientSession(read_stream, write_stream)
)
await self._tracker.initialize()
```

`ClientSession` — обёртка MCP SDK, которая позволяет вызывать инструменты через
`session.call_tool("tool_name", {args})`. Метод `initialize()` выполняет MCP-рукопожатие
(handshake) — обмен версиями протокола и списком доступных инструментов.

#### Подключение к 1C Metadata и 1C Help (строки 161–191)

Аналогично, но используется **Streamable HTTP** транспорт:

```python
read_stream, write_stream, _ = await self._stack.enter_async_context(
    streamablehttp_client(url=url)
)
```

`streamablehttp_client` возвращает **три** значения (в отличие от `stdio_client`, который
возвращает два): `read_stream`, `write_stream` и `session_id`. Третье значение нам не нужно,
поэтому используется `_` (конвенция Python для «игнорируемой переменной»).

В URL передаётся `connection_id` как параметр запроса — он указывает серверу, к какой
конфигурации 1С подключаться.

#### Инициализация LLM (`_init_llm`, строки 193–201)

```python
self._llm = ChatOpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
    model=OPENAI_MODEL,
    temperature=0.2,
)
```

`ChatOpenAI` — клиент для любого OpenAI-совместимого API (не обязательно OpenAI; может быть
любой сервер, поддерживающий тот же формат API). `temperature=0.2` — низкая «температура»
делает ответы модели более детерминированными (менее случайными).

#### Инструменты для LLM (`_build_tools`, строки 216–271)

Здесь создаются **4 функции**, которые LLM сможет вызывать во время анализа задачи.

```python
@tool
async def search_1c_metadata(query: str, limit: int = 20) -> str:
    """Поиск объектов метаданных ... """
    res = await metadata_session.call_tool(
        "metadatasearch", {"query": query, "limit": limit}
    )
    return _extract_text(res)
```

- Декоратор `@tool` (из LangChain) превращает обычную функцию в «инструмент LLM».
  LangChain автоматически генерирует JSON-схему из типов аргументов (`str`, `int`) и
  docstring (описания), которую отправляет в LLM вместе с запросом.
- Внутри функция вызывает MCP-инструмент `metadatasearch` на сервере метаданных 1С.
- Результат преобразуется в текст и возвращается LLM.

**Замыкание (closure):** обратите внимание, что `metadata_session` — переменная из
внешней функции `_build_tools`. Внутренние функции «захватывают» её — это называется
замыкание. Каждый инструмент помнит, к какой MCP-сессии обращаться.

Четыре инструмента:
| Инструмент | MCP-tool | Назначение |
|---|---|---|
| `search_1c_metadata` | `metadatasearch` | Найти объекты метаданных (справочники, документы, регистры…) |
| `search_1c_code` | `codesearch` | Найти код в модулях 1С |
| `search_1c_help` | `helpsearch` | Найти описание/справку по объекту |
| `search_1c_docs` | `docsearch` | Найти документацию по синтаксису языка 1С |

#### Вызов трекера с повторами (`_call_tracker`, строки 275–291)

```python
async def _call_tracker(self, tool_name: str, arguments: dict):
    for attempt in range(MAX_RETRIES):        # Повторяем до MAX_RETRIES раз
        try:
            return await self._tracker.call_tool(tool_name, arguments)
        except Exception as exc:
            delay = 2**attempt                 # Экспоненциальная задержка: 1с, 2с, 4с
            ...
            if attempt == MAX_RETRIES - 1:
                raise                          # Последняя попытка — пробрасываем ошибку
            await asyncio.sleep(delay)         # Ждём перед повтором
```

**Retry с экспоненциальной задержкой** — стандартный паттерн работы с сетевыми сервисами.
При первой ошибке ждём 1 секунду, при второй — 2, при третьей — 4. Это снижает нагрузку
на сервер при временных сбоях.

#### Поиск задач (`find_tasks`, строки 295–331)

```python
"query": (
    f'"Queue": "{TRACKER_QUEUE}" '
    f'"Status": "{TRACKER_STATUS}" '
    f'Tags: !"{AGENT_TAG}"'
),
```

Это **YQL** (Yandex Query Language) — язык запросов Яндекс Трекера.
Запрос переводится как: «задачи из очереди EDIEDO в статусе 'Backlog разработки',
у которых **нет** тега `check_ai_agent_architect`».

Тег — это механизм идемпотентности: обработанные задачи помечаются тегом и больше
не попадают в выборку.

**Пагинация:** цикл `while True` запрашивает задачи постранично (`page=1, 2, 3, ...`).
Когда страница возвращает 0 задач — цикл прекращается.

#### Извлечение технического задания (`extract_tz`, строки 344–355)

```python
pattern = (
    r"(?:^|\n)#{1,3}\s*Техническое\s+задание\s*\n"
    r"(.*?)"
    r"(?=\n#{1,3}\s|\Z)"
)
match = re.search(pattern, description, re.DOTALL | re.IGNORECASE)
return match.group(1).strip() if match else description
```

**Регулярное выражение** ищет в markdown-описании задачи раздел с заголовком
«Техническое задание» (уровни `#`, `##` или `###`). Захватывает весь текст до
следующего заголовка того же или более высокого уровня.

Если раздел не найден — используется полное описание задачи целиком.

#### LLM-анализ: цикл ReAct (`run_analysis`, строки 359–406)

Это **ядро агента** — здесь происходит интеллектуальная работа.

```python
llm_with_tools = self._llm.bind_tools(self._tools)
```

`bind_tools` — сообщает LLM о доступных инструментах. Теперь при каждом запросе
LLM получает JSON-схемы инструментов и может решить вызвать любой из них.

```python
messages = [
    SystemMessage(content=self._system_prompt),
    HumanMessage(content=user_content),
]
```

Формируется начальный диалог:
- `SystemMessage` — инструкция из `system_prompt.txt` (роль, правила, шаблон ответа).
- `HumanMessage` — текст задачи с ТЗ и просьба сформировать технический проект.

**Цикл ReAct (Reasoning + Acting):**

```python
for step in range(MAX_AGENT_STEPS):            # Максимум 25 шагов
    response = await llm_with_tools.ainvoke(messages)  # Запрос к LLM
    messages.append(response)                  # Сохраняем ответ в историю

    if not response.tool_calls:                # Если LLM не вызывает инструменты —
        return response.content                # значит готов финальный ответ

    for tc in response.tool_calls:             # Иначе выполняем каждый вызов
        fn = tools_by_name.get(tc["name"])     # Находим функцию по имени
        tool_result = await fn.ainvoke(tc["args"])  # Вызываем её
        messages.append(ToolMessage(...))      # Результат добавляем в историю
```

На каждом шаге:
1. LLM получает всю историю диалога (системный промпт + задача + предыдущие вызовы инструментов).
2. LLM решает: либо вызвать инструмент (например, `search_1c_metadata`), либо дать финальный ответ.
3. Если вызвал инструмент — результат добавляется в историю, и цикл повторяется.
4. Если дал ответ без вызовов — цикл завершается, ответ возвращается.

Это позволяет LLM **итеративно исследовать** конфигурацию 1С: сначала найти объекты
метаданных, потом посмотреть их код, потом уточнить синтаксис — и только потом
сформировать финальный технический проект.

#### Публикация результатов (строки 410–434)

```python
async def post_comment(self, issue_key: str, tech_project: str) -> None:
```
Записывает технический проект как комментарий к задаче в Яндекс Трекере.

```python
async def add_tag(self, issue_key: str, existing_tags: list[str] | None) -> None:
    tags = list(existing_tags) if existing_tags else []
    if AGENT_TAG not in tags:
        tags.append(AGENT_TAG)
```
Добавляет тег `check_ai_agent_architect` к задаче, **сохраняя существующие теги**.
Это важно: `issue_update` перезаписывает теги целиком, поэтому нужно сначала прочитать
текущие, добавить свой и отправить полный список.

#### Обработка одной задачи (`process_task`, строки 438–455)

```python
async def process_task(self, issue: dict) -> None:
    details = await self.get_task_description(issue_key)   # Получить описание
    tz = self.extract_tz(description)                      # Извлечь ТЗ
    tech_project = await self.run_analysis(...)            # Анализ с LLM
    await self.post_comment(issue_key, tech_project)       # Записать комментарий
    await self.add_tag(issue_key, tags)                    # Поставить тег
```

Линейная последовательность: получить → проанализировать → записать → пометить.

#### Главный цикл (`run`, строки 459–482)

```python
async def run(self) -> None:
    await self.connect()                        # Подключиться ко всем сервисам

    while True:                                 # Бесконечный цикл
        issues = await self.find_tasks()        # Найти задачи
        for issue in issues:
            await self.process_task(issue)       # Обработать каждую
            await asyncio.sleep(TASK_DELAY)      # Пауза 3 сек между задачами
        await asyncio.sleep(POLL_INTERVAL)       # Пауза 60 сек до следующего опроса
```

Ошибки при обработке **одной** задачи логируются, но **не останавливают** цикл —
агент продолжает обрабатывать остальные задачи.

#### Точка входа (строки 491–502)

```python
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
```

- `if __name__ == "__main__"` — стандартная конструкция Python. Код внутри выполняется
  только при прямом запуске файла (`python agent.py`), но не при импорте из другого модуля.
- `asyncio.run(main())` — запускает асинхронный цикл событий (event loop) и выполняет
  функцию `main()`.
- `finally: await agent.close()` — гарантирует закрытие всех MCP-соединений при
  любом завершении (нормальном, по ошибке, по Ctrl+C).

---

## Системный промпт (`system_prompt.txt`)

Этот файл задаёт **роль и поведение** языковой модели. LLM получает его в начале
каждого анализа задачи как `SystemMessage`.

Промпт определяет:
- **Роль** — ИИ-архитектор 1С.
- **Доступные инструменты** — описание 4 функций поиска.
- **Алгоритм работы** — пошаговый план анализа.
- **Шаблон ответа** — структура технического проекта из 7 разделов.
- **Правила** — использовать инструменты, не выдумывать имена, быть конкретным.

---

## Конфигурация (`.env`)

| Переменная | Обязательная | Назначение |
|---|---|---|
| `OPENAI_API_KEY` | Да | Ключ API для языковой модели |
| `OPENAI_BASE_URL` | Нет | URL API (по умолчанию OpenAI) |
| `OPENAI_MODEL` | Нет | Модель (по умолчанию `gpt-4o`) |
| `TRACKER_TOKEN` | Да | OAuth-токен Яндекс Трекера |
| `TRACKER_CLOUD_ORG_ID` | Да | ID облачной организации Яндекса |
| `MCP_1C_METADATA_URL` | Нет | URL MCP-сервера метаданных 1С |
| `MCP_1C_METADATA_CONNECTION_ID` | Нет | ID подключения к конфигурации 1С |
| `MCP_1C_HELP_URL` | Нет | URL MCP-сервера документации 1С |
| `MCP_1C_HELP_CONNECTION_ID` | Нет | ID подключения к документации |
| `TRACKER_QUEUE` | Нет | Очередь трекера (по умолчанию `EDIEDO`) |
| `TRACKER_STATUS` | Нет | Статус для выборки |
| `AGENT_TAG` | Нет | Тег-маркер обработанных задач |
| `POLL_INTERVAL_SECONDS` | Нет | Интервал опроса в секундах (60) |
| `TASK_DELAY_SECONDS` | Нет | Пауза между задачами (3) |
| `MAX_RETRIES` | Нет | Количество повторов при ошибках MCP (3) |
| `MAX_AGENT_STEPS` | Нет | Макс. шагов LLM-анализа (25) |

---

## Запуск

```bash
# 1. Установить зависимости
pip install -r requirements.txt

# 2. Создать .env из шаблона и заполнить секретами
cp .env.example .env

# 3. Запустить агента
python agent.py
```

Агент будет работать в бесконечном цикле, опрашивая трекер каждые 60 секунд.
Остановка — `Ctrl+C`.

---

## Схема работы

```
┌──────────────────────────────────────────────────────────────────┐
│                        agent.py (Python)                        │
│                                                                  │
│  ┌─────────┐    ┌─────────────┐    ┌──────────────────────────┐ │
│  │  main   │───▶│ find_tasks  │───▶│    process_task (цикл)   │ │
│  │  loop   │    │  (Tracker)  │    │                          │ │
│  └─────────┘    └──────┬──────┘    │  1. get_task_description │ │
│       ▲               │           │  2. extract_tz           │ │
│       │               │           │  3. run_analysis (LLM)   │ │
│       │               │           │  4. post_comment         │ │
│       │               │           │  5. add_tag              │ │
│       │               │           └──────────┬───────────────┘ │
│  sleep 60s            │                      │                  │
│                       │                      │                  │
│              ┌────────▼────────┐    ┌────────▼────────┐        │
│              │ Yandex Tracker  │    │  LLM (ChatGPT)  │        │
│              │   MCP (stdio)   │    │  + 4 инструмента│        │
│              └─────────────────┘    └────────┬────────┘        │
│                                              │                  │
│                                     ┌────────▼────────┐        │
│                                     │ 1C Metadata MCP │        │
│                                     │ 1C Help MCP     │        │
│                                     │ (Streamable HTTP)│        │
│                                     └─────────────────┘        │
└──────────────────────────────────────────────────────────────────┘
```
