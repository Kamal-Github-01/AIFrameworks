import asyncio
import logging
from typing import Dict, Any

try:
    from langchain.prompts import PromptTemplate
    from langchain.llms import OpenAI
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

logger = logging.getLogger(__name__)

class LangChainService:
    def __init__(self, model_registry=None, monitoring=None):
        self.model_registry = model_registry
        self.monitoring = monitoring

    async def process(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Process a prompt using LangChain; fallback if OpenAI not configured."""
        prompt = data.get("prompt", "")
        if not prompt:
            return {"success": False, "error": "Missing prompt"}

        if LANGCHAIN_AVAILABLE:
            try:
                template = PromptTemplate(template="Answer succinctly: {question}", input_variables=["question"])
                llm = OpenAI(temperature=float(data.get("temperature", 0.2)))
                result = await asyncio.to_thread(llm, template.format(question=prompt))
                return {"success": True, "result": result}
            except Exception as e:
                logger.warning(f"LangChain OpenAI fallback due to error: {e}")

        # Fallback behavior without LangChain or API key
        reversed_text = prompt[::-1]
        return {"success": True, "result": f"[fallback] {reversed_text}"}

    async def process_async(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return await self.process(data)