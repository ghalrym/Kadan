"""Every tool the conversation agent has, bound with `bind_tools`."""

from langchain_core.tools import StructuredTool

from . import (
    conversation,
    group_chat,
    history,
    memory,
    persona,
    routines,
    sleep,
    time,
    updates,
    web,
    work,
    workspace,
)

SLEEP_TOOLS: list[StructuredTool] = sleep.TOOLS
SLEEP_TOOLS_BY_NAME = {tool.name: tool for tool in SLEEP_TOOLS}
TIME_TOOLS: list[StructuredTool] = time.TOOLS
TIME_TOOLS_BY_NAME = {tool.name: tool for tool in TIME_TOOLS}
WEB_TOOLS: list[StructuredTool] = web.TOOLS
WEB_TOOLS_BY_NAME = {tool.name: tool for tool in WEB_TOOLS}
CONVERSATION_TOOLS: list[StructuredTool] = [
    *conversation.CORE_TOOLS,
    *workspace.TOOLS,
    *history.TOOLS,
    *updates.TOOLS,
    *work.TOOLS,
    *routines.SHARED_TOOLS,
    *SLEEP_TOOLS,
    *TIME_TOOLS,
    *WEB_TOOLS,
]
BUILTIN_PLUGIN_TOOLS: dict[str, list[StructuredTool]] = {
    "images": list(conversation.IMAGE_PLUGIN_TOOLS),
}
ALL_BUILTIN_PLUGIN_TOOLS: list[StructuredTool] = [
    tool for tools in BUILTIN_PLUGIN_TOOLS.values() for tool in tools
]
ROUTINE_SHARED_TOOLS: list[StructuredTool] = routines.SHARED_TOOLS
ROUTINE_SHARED_TOOLS_BY_NAME = {tool.name: tool for tool in ROUTINE_SHARED_TOOLS}
ROUTINE_ONLY_TOOLS: list[StructuredTool] = routines.ROUTINE_ONLY_TOOLS
ROUTINE_ONLY_TOOLS_BY_NAME = {tool.name: tool for tool in ROUTINE_ONLY_TOOLS}
GROUP_CHAT_TOOLS: list[StructuredTool] = [*group_chat.TOOLS, *work.TOOLS]
GROUP_CHAT_TOOLS_BY_NAME = {tool.name: tool for tool in GROUP_CHAT_TOOLS}
MEMORY_TOOLS: list[StructuredTool] = memory.TOOLS
PERSONA_TOOLS: list[StructuredTool] = persona.TOOLS
ALL_TOOLS = [
    *CONVERSATION_TOOLS,
    *MEMORY_TOOLS,
    *PERSONA_TOOLS,
]
TOOLS_BY_NAME = {tool.name: tool for tool in [*ALL_TOOLS, *ALL_BUILTIN_PLUGIN_TOOLS]}
