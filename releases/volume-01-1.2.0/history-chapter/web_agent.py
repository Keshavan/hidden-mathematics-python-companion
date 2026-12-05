import ollama
from ddgs import DDGS


# 1. Define a live web search tool
def search_web(query: str) -> str:
    """Search the live internet for current news, facts, or events."""
    results = DDGS().text(query, max_results=3)
    return "\n\n".join(
        f"{r['title']}: {r['body']}" for r in results)


# 2. Ask a question requiring live information
messages = [{"role": "user", "content":
             "What are the biggest AI hardware announcements "
             "this week?"}]
response = ollama.chat(model="llama3.2",
                       messages=messages,
                       tools=[search_web])
messages.append(response["message"])

# 3. Execute the search if the agent requests it
if response["message"].get("tool_calls"):
    for call in response["message"]["tool_calls"]:
        args = call["function"]["arguments"]
        print(f"Searching web for: {args['query']}")
        search_results = search_web(**args)
        messages.append({"role": "tool",
                         "content": search_results})

    # 4. Synthesize the live search results into a final answer
    final = ollama.chat(model="llama3.2", messages=messages)
    print("\nFinal Answer:\n", final["message"]["content"])
