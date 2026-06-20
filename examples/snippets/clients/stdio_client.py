"""cd to the `examples/snippets/clients` directory and run:
uv run client
"""

import asyncio
import os

from mcp import ClientSession, StdioServerParameters, types
from mcp.client.context import ClientRequestContext
from mcp.client.stdio import stdio_client

# Create server parameters for stdio connection
server_params = StdioServerParameters(
    command="uv",  # Using uv to run the server
    args=["run", "server", "mcpserver_quickstart", "stdio"],  # We're already in snippets dir
    env={"UV_INDEX": os.environ.get("UV_INDEX", "")},
)


def select_model(params: types.CreateMessageRequestParams) -> str:
    """Choose a model based on the server's optional preferences."""
    if params.model_preferences:
        for hint in params.model_preferences.hints or []:
            if hint.name:
                return hint.name

    return "gpt-4.1-mini"


async def call_llm(
    messages: list[types.SamplingMessage],
    *,
    model: str,
    system_prompt: str | None,
    include_context: types.IncludeContext | None,
) -> str:
    """Replace this with a call to your LLM provider or local model."""
    prompt_parts: list[str] = []
    if system_prompt:
        prompt_parts.append(f"System: {system_prompt}")

    for message in messages:
        if isinstance(message.content, types.TextContent):
            prompt_parts.append(f"{message.role}: {message.content.text}")

    if include_context:
        prompt_parts.append(f"Requested MCP context: {include_context}")

    return f"Model {model} received: {' | '.join(prompt_parts)}"


# Optional: create a sampling callback
async def handle_sampling_message(
    context: ClientRequestContext, params: types.CreateMessageRequestParams
) -> types.CreateMessageResult:
    requested_context = params.include_context or "none"
    model = select_model(params)

    print(f"Sampling request {context.request_id}: {params.messages}")
    if context.meta:
        print(f"Request metadata: {context.meta}")

    response_text = await call_llm(
        params.messages,
        model=model,
        system_prompt=params.system_prompt,
        include_context=requested_context,
    )

    return types.CreateMessageResult(
        role="assistant",
        content=types.TextContent(type="text", text=response_text),
        model=model,
        stop_reason="endTurn",
    )


async def run():
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write, sampling_callback=handle_sampling_message) as session:
            # Initialize the connection
            await session.initialize()

            # List available prompts
            prompts = await session.list_prompts()
            print(f"Available prompts: {[p.name for p in prompts.prompts]}")

            # Get a prompt (greet_user prompt from mcpserver_quickstart)
            if prompts.prompts:
                prompt = await session.get_prompt("greet_user", arguments={"name": "Alice", "style": "friendly"})
                print(f"Prompt result: {prompt.messages[0].content}")

            # List available resources
            resources = await session.list_resources()
            print(f"Available resources: {[r.uri for r in resources.resources]}")

            # List available tools
            tools = await session.list_tools()
            print(f"Available tools: {[t.name for t in tools.tools]}")

            # Read a resource (greeting resource from mcpserver_quickstart)
            resource_content = await session.read_resource("greeting://World")
            content_block = resource_content.contents[0]
            if isinstance(content_block, types.TextResourceContents):
                print(f"Resource content: {content_block.text}")

            # Call a tool (add tool from mcpserver_quickstart)
            result = await session.call_tool("add", arguments={"a": 5, "b": 3})
            result_unstructured = result.content[0]
            if isinstance(result_unstructured, types.TextContent):
                print(f"Tool result: {result_unstructured.text}")
            result_structured = result.structured_content
            print(f"Structured tool result: {result_structured}")


def main():
    """Entry point for the client script."""
    asyncio.run(run())


if __name__ == "__main__":
    main()
