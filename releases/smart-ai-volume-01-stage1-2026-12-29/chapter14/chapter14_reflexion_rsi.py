"""Chapter 14: a small Reflexion loop. Weights do not change.
The agent stores a verbal lesson in memory and tries again.
"""

def attempt(memory):
    # First try has no lesson, so it repeats the mistake.
    if "check units first" in memory:
        return 42, True
    return 420, False

def reflexion_loop(max_tries=3):
    memory = []
    for step in range(1, max_tries + 1):
        answer, correct = attempt(memory)
        print(f"Try {step}: answer = {answer}, correct = {correct}")
        if correct:
            print("Memory:", memory)
            return answer
        lesson = "check units first"
        memory.append(lesson)
        print("Reflection stored:", lesson)
    return None

if __name__ == "__main__":
    reflexion_loop()
