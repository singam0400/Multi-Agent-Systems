import asyncio
from crewai import Agent, Task, Crew, Process, LLM

# -----------------------------------------------------------------------------
# 1. LLM Setup
# -----------------------------------------------------------------------------

llm = LLM(model="gpt-4o-mini", temperature=0.5)

# -----------------------------------------------------------------------------
# 2. Agent Definitions
# -----------------------------------------------------------------------------
orchestrator_agent = Agent(
    role="Strategic Orchestrator",
    goal="Deconstruct broad requirements into granular research coordinates.",
    backstory="An elite systems architect specializing in component decomposition.",
    llm=llm,
    verbose=True
)

worker_1 = Agent(
    role="Technical Specialist Alpha",
    goal="Analyze engineering and technical infrastructure implications.",
    backstory="Senior systems engineer focused on deep-tier architecture.",
    llm=llm,
    verbose=True
)

worker_2 = Agent(
    role="Financial Specialist Beta",
    goal="Evaluate fiscal variables and cost structures.",
    backstory="Corporate financial analyst tracking unit economics.",
    llm=llm,
    verbose=True
)

worker_3 = Agent(
    role="Risk Specialist Gamma",
    goal="Isolate compliance, operational risks, and bottlenecks.",
    backstory="Risk mitigation officer tracking edge-case systemic failures.",
    llm=llm,
    verbose=True
)

aggregator_agent = Agent(
    role="Synthesizing Director",
    goal="Consolidate highly disparate reporting threads into a unified brief.",
    backstory="Principal strategist expert at distilling chaotic signals into pure signal.",
    llm=llm,
    verbose=True
)

# -----------------------------------------------------------------------------
# 3. Task Mapping (Map-Reduce Architecture)
# -----------------------------------------------------------------------------
task_input = "Evaluate migrating an enterprise infrastructure to an entirely serverless architecture."

orchestration_task = Task(
    description=f"Analyze the core objective: '{task_input}'. Outline specific, isolated parameters for Alpha (Technical), Beta (Financial), and Gamma (Risk).",
    expected_output="A structured breakdown mapping specific target directives for each worker.",
    agent=orchestrator_agent
)

# Parallel Fan-Out Layer (using async_execution=True)
worker_1_task = Task(
    description="Analyze the technical scaling and cold-start characteristics based on the orchestrator's framework.",
    expected_output="Comprehensive technical viability report.",
    agent=worker_1,
    async_execution=True,  # Executed concurrently in a background thread
    context=[orchestration_task]
)

worker_2_task = Task(
    description="Analyze the total cost of ownership (TCO) changes and compute billing efficiencies.",
    expected_output="Granular fiscal impact breakdown.",
    agent=worker_2,
    async_execution=True,  # Executed concurrently in a background thread
    context=[orchestration_task]
)

worker_3_task = Task(
    description="Analyze potential security surface changes and cloud vendor lock-in thresholds.",
    expected_output="Deep risk vectors and threat matrix.",
    agent=worker_3,
    async_execution=True,  # Executed concurrently in a background thread
    context=[orchestration_task]
)

# Fan-In Aggregator Layer
aggregation_task = Task(
    description="Review all inputs provided concurrently by the three specialized workers. Resolve conflicts and fuse them into an executive summary.",
    expected_output="A pristine, production-ready enterprise migration brief.",
    agent=aggregator_agent,
    # This context block acts as a barrier: it forces the crew to wait until
    # all listed async tasks complete before processing the aggregation.
    context=[worker_1_task, worker_2_task, worker_3_task]
)

# -----------------------------------------------------------------------------
# 4. Crew Assembly
# -----------------------------------------------------------------------------
map_reduce_crew = Crew(
    agents=[orchestrator_agent, worker_1, worker_2, worker_3, aggregator_agent],
    tasks=[orchestration_task, worker_1_task, worker_2_task, worker_3_task, aggregation_task],
    process=Process.sequential, # Individual async flags automatically handle concurrent tasks
    verbose=True
)

def run_parallel_map_reduce():
    print("=== Initiating Parallel Fan-Out Pipeline ===")
    result = map_reduce_crew.kickoff()
    print("\n==== FINAL MAP-REDUCE REPORT ====")
    print(result)

# -----------------------------------------------------------------------------
# 5. Entry Point
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    run_parallel_map_reduce()
