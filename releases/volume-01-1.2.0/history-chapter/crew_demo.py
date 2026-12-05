from crewai import Agent, Task, Crew, LLM

# 1. Point CrewAI to your local Ollama model
local_llm = LLM(model="ollama/llama3.2",
                base_url="http://localhost:11434")

# 2. Define two specialized agents with distinct roles
researcher = Agent(
    role="AI Hardware Researcher",
    goal="Identify the 3 most important breakthroughs "
         "in {topic}",
    backstory="You are a sharp technology analyst known "
              "for spotting key technical trends.",
    llm=local_llm,
    verbose=True
)

writer = Agent(
    role="Technical Blogger",
    goal="Turn technical research notes into a clear, "
         "engaging 1-paragraph summary",
    backstory="You translate complex engineering concepts "
              "into plain, readable English.",
    llm=local_llm,
    verbose=True
)

# 3. Assign sequential tasks (the writer automatically
#    receives the researcher's output)
task1 = Task(
    description="List 3 major milestones in {topic} and "
                "why each mattered.",
    expected_output="3 concise bullet points with "
                    "technical impact.",
    agent=researcher
)

task2 = Task(
    description="Write a punchy 1-paragraph executive "
                "summary based on the researcher's notes.",
    expected_output="A single, well-written paragraph.",
    agent=writer
)

# 4. Assemble the Crew and kick off the workflow
crew = Crew(agents=[researcher, writer],
            tasks=[task1, task2])
result = crew.kickoff(
    inputs={"topic": "NVIDIA CUDA and GPU computing"})
print("\nFinal Multi-Agent Output:\n", result)
