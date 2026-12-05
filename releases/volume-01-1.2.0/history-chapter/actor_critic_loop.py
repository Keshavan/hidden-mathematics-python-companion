import ollama


def actor_critic_solve(question: str,
                       model: str = "llama3.2",
                       max_attempts: int = 4) -> str:
    # Step 1: Actor generates the initial attempt
    draft = ollama.chat(model=model, messages=[
        {"role": "user", "content": question}
    ])["message"]["content"]

    for attempt in range(1, max_attempts + 1):
        print(f"Critic Reviewing Attempt #{attempt}...")

        # Step 2: Critic checks every step and decides
        # whether to approve or reject
        critic_prompt = (
            f"Question: {question}\n\n"
            f"Proposed Solution:\n{draft}\n\n"
            "Verify every step of the proposed solution "
            "for mathematical, logical, or factual errors. "
            "If the solution is 100% accurate and "
            "complete, reply with the single word: "
            "APPROVED\n"
            "Otherwise, list the exact errors that must "
            "be fixed."
        )
        critique = ollama.chat(model=model, messages=[
            {"role": "user", "content": critic_prompt}
        ])["message"]["content"].strip()

        # Check stopping condition
        if "APPROVED" in critique.upper() \
                and len(critique) < 25:
            print(f"Critic APPROVED on "
                  f"Attempt #{attempt}!\n")
            return draft

        print(f"Flaws found. Actor revising...\n"
              f"   Feedback: {critique[:120]}...\n")

        # Step 3: Actor revises the draft based on
        # Critic feedback
        revision_prompt = (
            f"Question: {question}\n\n"
            f"Previous Draft:\n{draft}\n\n"
            f"Reviewer Critique:\n{critique}\n\n"
            "Write a completely corrected solution that "
            "resolves all issues noted by the reviewer."
        )
        draft = ollama.chat(model=model, messages=[
            {"role": "user", "content": revision_prompt}
        ])["message"]["content"]

    print("Reached max attempts; returning best "
          "refined version.\n")
    return draft


# Test on a classic multi-step logic trap
# (the "Bat and Ball" problem)
problem = (
    "A bat and a ball cost $1.10 in total. "
    "The bat costs $1.00 more than the ball. "
    "How much does the ball cost? "
    "Show your algebraic proof."
)
print("Final Verified Output:\n",
      actor_critic_solve(problem))
