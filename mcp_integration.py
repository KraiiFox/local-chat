# mcp_integration.py (NEW STATELESS VERSION)

import asyncio
import json
from typing import Dict, Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class MCPManager:
    """
    Manages MCP server interactions in a stateless, just-in-time manner
    suitable for frameworks like Streamlit.
    """
    def __init__(self, server_configs: Dict[str, Any]):
        self._server_configs = server_configs
        self._tool_to_server_map = self._map_tools_to_servers()

    def _map_tools_to_servers(self) -> Dict[str, str]:
        """
        Parses the config to figure out which server a tool belongs to.
        This is a simplified approach; real discovery is now done just-in-time.
        We'll just use the server name as a key.
        """
        mapping = {}
        # This is a bit of a trick: we assume we know which tools belong to which server
        # for routing. A better way would be to cache the `listTools` result, but for now,
        # we'll find the server by iterating.
        return {} # We'll find the server on-the-fly instead.

    async def discover_all_tools(self) -> Dict[str, list]:
        """
        Connects to each configured server one-by-one to get a list of its tools.
        Returns a dictionary mapping server names to their list of tools.
        """
        all_discovered_tools = {}
        print("Starting tool discovery across all configured servers...")

        for name, config in self._server_configs.items():
            try:
                # Establish a temporary connection just to list tools
                print(f"Connecting to '{name}' to discover tools...")
                async with stdio_client(StdioServerParameters(**config)) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        # Store the raw tool objects
                        all_discovered_tools[name] = tools_response.tools
                        print(f"Discovered {len(tools_response.tools)} tools on server '{name}'.")

            except Exception as e:
                print(f"Could not discover tools from server '{name}': {e}")
                # Optionally store an error state for the UI
                all_discovered_tools[name] = f"Error: Could not connect ({e})"
        
        return all_discovered_tools

    def get_all_server_names(self):
        return list(self._server_configs.keys())

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Finds the correct server, establishes a short-lived connection,
        executes the tool call, and disconnects.
        """
        # 1. Find which server configuration has the tool.
        # This is inefficient as it connects to servers until it finds the tool,
        # but robust. A real implementation might cache listTools results.
        target_server_name = None
        target_server_config = None

        print(f"Searching for tool '{tool_name}' across all servers...")

        # Find the server that provides the requested tool
        for name, config in self._server_configs.items():
            try:
                # Establish a temporary connection just to list tools
                async with stdio_client(StdioServerParameters(**config)) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        tools_response = await session.list_tools()
                        if any(tool.name == tool_name for tool in tools_response.tools):
                            target_server_name = name
                            target_server_config = config
                            print(f"Found tool '{tool_name}' on server '{target_server_name}'.")
                            break # Found it, exit the loop
            except Exception as e:
                print(f"Could not connect to server '{name}' to check for tools: {e}")
                continue # Try the next server

        if not target_server_name:
            raise ValueError(f"Tool '{tool_name}' not found in any configured and connectable server.")

        # 2. Establish a new connection to the target server to make the call.
        print(f"Executing tool '{tool_name}' on server '{target_server_name}'...")
        async with stdio_client(StdioServerParameters(**target_server_config)) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(tool_name, arguments)

                # 3. Parse the result
                if result.isError:
                    error_text = next((c.text for c in result.content if hasattr(c, 'text')), 'Unknown error')
                    return f"Tool execution failed: {error_text}"

                if result.structuredContent:
                    return json.dumps(result.structuredContent)

                if result.content:
                    text_parts = [c.text for c in result.content if hasattr(c, 'text')]
                    return " ".join(text_parts)

                return "Tool executed but returned no content."