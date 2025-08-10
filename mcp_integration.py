import asyncio
import json
import logging
from typing import Dict, Any, List, Optional

from mcp import ClientSession, types
from mcp.client.stdio import StdioServerParameters, stdio_client

logger = logging.getLogger(__name__)

class MCPManager:
    """
    Manages MCP server interactions in a stateless, just-in-time manner
    suitable for frameworks like Streamlit. It can use a cache of discovered
    tools to avoid repeated, slow discovery operations.
    """
    def __init__(self, server_configs: Dict[str, Any], tool_cache: Optional[Dict[str, List[types.Tool]]] = None):
        """
        Initializes the manager.

        Args:
            server_configs: A dictionary of server configurations.
            tool_cache: (Optional) A pre-populated cache mapping server names to their tools.
                        If provided, it will be used to find the server for a tool call,
                        avoiding on-the-fly discovery.
        """
        self._server_configs = server_configs
        self._tool_cache = tool_cache if tool_cache is not None else {}
        self._tool_to_server_map = self._build_tool_to_server_map()

    def _build_tool_to_server_map(self) -> Dict[str, str]:
        """Builds a map from tool name to server name using the provided cache."""
        mapping = {}
        if not self._tool_cache:
            return mapping

        for server_name, tools in self._tool_cache.items():
            if isinstance(tools, list):
                for tool in tools:
                    # Handle potential duplicate tool names, preferring the last one found.
                    if tool.name in mapping:
                        logger.warning(
                            f"Duplicate tool '{tool.name}' found on server '{server_name}'. "
                            f"Overwriting mapping from server '{mapping[tool.name]}'."
                        )
                    mapping[tool.name] = server_name
        return mapping

    async def discover_all_tools(self) -> Dict[str, List[types.Tool]]:
        """
        Connects to each configured server one-by-one to get a list of its tools.
        This is a slow operation and should be cached by the calling application.
        """
        all_discovered_tools = {}
        logger.info("Starting fresh tool discovery across all configured servers...")

        for name, config in self._server_configs.items():
            try:
                logger.info(f"Connecting to '{name}' to discover tools...")
                # Ensure config is a dictionary before unpacking
                if not isinstance(config, dict):
                    raise TypeError(f"Configuration for server '{name}' is not a valid dictionary.")
                
                params = StdioServerParameters(**config)
                async with stdio_client(params) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        all_discovered_tools[name] = tools_response.tools
                        logger.info(f"Discovered {len(tools_response.tools)} tools on server '{name}'.")

            except Exception as e:
                logger.error(f"Could not discover tools from server '{name}': {e}")
                # Store an error string in the cache for UI feedback
                all_discovered_tools[name] = f"Error: Could not connect ({e})"
        
        return all_discovered_tools

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Finds the correct server using the cache, establishes a short-lived
        connection, executes the tool call, and disconnects.
        If no cache is provided, it falls back to slow on-the-fly discovery.
        """
        target_server_name = self._tool_to_server_map.get(tool_name)
        
        if not target_server_name:
            logger.warning(f"Tool '{tool_name}' not in cache. Performing slow on-the-fly discovery.")
            target_server_name = await self._find_server_for_tool_slowly(tool_name)

        target_server_config = self._server_configs.get(target_server_name)
        if not target_server_config:
            raise ValueError(f"Tool '{tool_name}' is mapped to server '{target_server_name}', but no configuration was found.")

        # Establish a new connection to the target server to make the call.
        logger.info(f"Executing tool '{tool_name}' on server '{target_server_name}'...")
        async with stdio_client(StdioServerParameters(**target_server_config)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

                # Parse the result
                if result.isError:
                    error_text = next((c.text for c in result.content if hasattr(c, 'text')), 'Unknown error')
                    return f"Tool execution failed: {error_text}"

                if result.structuredContent:
                    return json.dumps(result.structuredContent)

                if result.content:
                    # Ensure content is a TextContent object before accessing .text
                    text_parts = [c.text for c in result.content if isinstance(c, types.TextContent)]
                    return " ".join(text_parts)

                return "Tool executed but returned no content."
    
    async def _find_server_for_tool_slowly(self, tool_name: str) -> Optional[str]:
        """Performs on-the-fly discovery to find which server has a tool. SLOW."""
        for name, config in self._server_configs.items():
            try:
                async with stdio_client(StdioServerParameters(**config)) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        if any(tool.name == tool_name for tool in tools_response.tools):
                            return name
            except Exception:
                continue
        return None