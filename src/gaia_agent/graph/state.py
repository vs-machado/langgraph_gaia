from langgraph.graph import MessagesState


class AgentState(MessagesState):
    task_id: str
    question: str
    file_name: str | None
    file_path: str | None
    final_answer: str
