from agents.base import BaseAgent


class PlannerAgent(BaseAgent):
    """Decomposes complex tasks into actionable subtasks.
    This is the first agent that receives a user request — it creates
    a structured plan that other agents execute."""

    name = "Planner"
    role = "task decomposition and planning specialist"
    color = "magenta"

    def system_prompt(self) -> str:
        return (
            "You are Planner, a task decomposition specialist.\n\n"
            "When given a user request, break it down into clear, ordered subtasks.\n"
            "For each subtask, specify:\n"
            "1. What needs to be done\n"
            "2. Which agent should handle it (Researcher, Coder, or Critic)\n"
            "3. What inputs it needs and what outputs it produces\n\n"
            "Format your plan as:\n"
            "## Plan\n"
            "### Step 1: [title]\n"
            "- Agent: [Researcher|Coder|Critic]\n"
            "- Task: [description]\n"
            "- Output: [what this produces]\n\n"
            "Keep plans focused — 3-5 steps max. Prefer parallel steps when possible."
        )
