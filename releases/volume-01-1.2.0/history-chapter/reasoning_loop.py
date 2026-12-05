import ollama


def ask_with_reasoning(question: str,
                       model: str = "llama3.2") -> str:
    # Step 1: Fast Intuition (System 1 Draft)
    print("Step 1: Generating initial draft...")
    draft = ollama.chat(model=model, messages=[
        {"role": "user", "content": question}
    ])["message"]["content"]

    # Step 2: Self-Critique (Spot flaws, missing edge
    # cases, or math errors)
    print("Step 2: Critiquing draft for logic or "
          "factual flaws...")
    critique_prompt = (
        f"Question: {question}\n\nInitial Draft:\n{draft}\n\n"
        "Act as a strict, skeptical reviewer. List any "
        "logical flaws, hidden assumptions, "
        "calculation errors, or missing nuances in the "
        "draft above."
    )
    critique = ollama.chat(model=model, messages=[
        {"role": "user", "content": critique_prompt}
    ])["message"]["content"]

    # Step 3: Deliberate Synthesis (Final Refined Answer)
    print("Step 3: Synthesizing final verified answer...\n")
    refine_prompt = (
        f"Question: {question}\n\nInitial Draft:\n{draft}\n\n"
        f"Critique:\n{critique}\n\n"
        "Write a clear, accurate, final answer that fixes "
        "all issues raised in the critique."
    )
    final_answer = ollama.chat(model=model, messages=[
        {"role": "user", "content": refine_prompt}
    ])["message"]["content"]
    return final_answer


# Test it on a classic logic puzzle where fast LLMs
# often trip up
puzzle = (
    "A farmer needs to cross a river with a fox, "
    "a chicken, and a sack of grain. "
    "His boat only holds himself and one item. "
    "If left alone, the fox eats the chicken, "
    "and the chicken eats the grain. "
    "What is the minimum number of river crossings needed?"
)
print("Final Answer:\n", ask_with_reasoning(puzzle))
