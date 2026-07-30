from gaia_agent.llm.client import LLMClient
from gaia_agent.config import settings


supervisor_llm = LLMClient(default_model=settings.model)
