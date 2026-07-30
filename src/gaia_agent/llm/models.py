from gaia_agent.config import settings
from gaia_agent.llm.client import LLMClient

supervisor_llm = LLMClient(default_model=settings.model)
