import asyncio
import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    # 1. Configure the official MCP Filesystem Server
    #    (restricting access to './my_folder')
    server = StdioServerParameters(
        command="npx",
        args=["-y",
              "@modelcontextprotocol/server-filesystem",
              "./my_folder"]
    )

    # 2. Connect to the MCP server and discover its
    #    available tools automatically
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            mcp_tools = await session.list_tools()

            # Convert MCP tool schemas into Ollama's format
            ollama_tools = [{
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": getattr(
                        t, "inputSchema", None) or t.input_schema
                }
            } for t in mcp_tools.tools]

            # 3. Ask the agent a question about your folder
            messages = [{"role": "user", "content":
                         "List the files inside "
                         "./my_folder."}]
            response = ollama.chat(
                model="llama3.2",
                messages=messages,
                tools=ollama_tools)
            messages.append(response["message"])

            # 4. Route any tool calls to the MCP server
            if response["message"].get("tool_calls"):
                for call in response["message"]["tool_calls"]:
                    name = call["function"]["name"]
                    args = call["function"]["arguments"]
                    print(f"Calling MCP tool: "
                          f"{name}({args})")

                    result = await session.call_tool(
                        name, arguments=args)
                    messages.append(
                        {"role": "tool",
                         "content": result.content[0].text})

                final = ollama.chat(model="llama3.2",
                                    messages=messages)
                print("\nFinal Answer:\n",
                      final["message"]["content"])

asyncio.run(main())
