from crewai import Agent, Task, Crew, Process, LLM
from crewai.flow.flow import Flow, start, listen

# ----------------------------------------
# LLM Configuration (Native Wrapper)
# ----------------------------------------
llm = LLM(model="gpt-4o-mini", temperature=0.2)

# ========================================
# SUB-CREW A: FINANCIAL & RISK DIVISION
# ========================================
def get_subcrew_a() -> Crew:
    agent_1 = Agent(
        role="Financial Researcher",
        goal="Analyze company financial performance",
        backstory="Expert in financial modeling",
        llm=llm
    )
    agent_2 = Agent(
        role="Risk Specialist",
        goal="Analyze investment risks",
        backstory="Expert in risk assessment",
        llm=llm
    )
    task_a1 = Task(
        description="Analyze Tesla financial statements: revenue, margins, cash flow.",
        expected_output="Financial analysis summary.",
        agent=agent_1
    )
    task_a2 = Task(
        description="Analyze Tesla operational and regulatory risks.",
        expected_output="Risk analysis summary.",
        agent=agent_2
    )
    return Crew(
        agents=[agent_1, agent_2],
        tasks=[task_a1, task_a2],
        process=Process.sequential,
        verbose=True
    )

# ========================================
# SUB-CREW B: MARKET & COMPETITOR DIVISION
# ========================================
def get_subcrew_b() -> Crew:
    agent_3 = Agent(
        role="Market Analyst",
        goal="Analyze EV market trends",
        backstory="Expert in industry analysis",
        llm=llm
    )
    agent_4 = Agent(
        role="Competitive Analyst",
        goal="Analyze Tesla competitors",
        backstory="Expert in competitor intelligence",
        llm=llm
    )
    task_b1 = Task(
        description="Analyze EV industry trends and consumer adoption rates.",
        expected_output="Market trend report.",
        agent=agent_3
    )
    task_b2 = Task(
        description="Analyze key EV competitors: BYD, Rivian, and Lucid.",
        expected_output="Competitor analysis summary.",
        agent=agent_4
    )
    return Crew(
        agents=[agent_3, agent_4],
        tasks=[task_b1, task_b2],
        process=Process.sequential,
        verbose=True
    )

# ========================================
# PARENT ORCHESTRATION FLOW
# ========================================
class InvestmentReportFlow(Flow):

    @start()
    def run_financial_division(self):
        print("--- [Flow] Launching Sub-Crew A (Financial & Risk) ---")
        crew_a = get_subcrew_a()
        result_a = crew_a.kickoff()
        # Storing inside the flow state dict to keep data accessible globally
        self.state["financial_data"] = result_a.raw
        return result_a.raw

    @listen(run_financial_division)
    def run_market_division(self):
        print("--- [Flow] Launching Sub-Crew B (Market & Competitors) ---")
        crew_b = get_subcrew_b()
        result_b = crew_b.kickoff()
        self.state["market_data"] = result_b.raw
        return result_b.raw

    @listen(run_market_division)
    def aggregate_final_report(self):
        print("--- [Flow] Launching Top Orchestrator to Synthesize Report ---")
        
        top_manager = Agent(
            role="Chief Investment Strategist",
            goal="Combine outputs from all sub-crews into a singular strategic thesis",
            backstory="Expert corporate director who signs off on final deployment plans.",
            llm=llm
        )

        final_task = Task(
            description=f"""
            Combine the outputs from our two internal research divisions.
            
            FINANCIAL & RISK INPUT:
            {self.state['financial_data']}
            
            MARKET & COMPETITOR INPUT:
            {self.state['market_data']}
            
            Produce a pristine, production-ready executive investment report.
            """,
            expected_output="Final executive investment report containing summary and recommendation.",
            agent=top_manager
        )

        top_crew = Crew(
            agents=[top_manager],
            tasks=[final_task],
            verbose=True
        )

        final_output = top_crew.kickoff()
        return final_output.raw

# ----------------------------------------
# RUN SYSTEM
# ----------------------------------------
if __name__ == "__main__":
    flow = InvestmentReportFlow()
    final_report = flow.kickoff()
    
    print("\n================ FINAL SYSTEM OUTPUT ================")
    print(final_report)
