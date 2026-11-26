"""
LLM Service Module for ResearchPilot.

Integrates Google Gemini API using Google GenAI SDK with:
- Configurable model names (gemini-1.5-flash, gemini-1.5-pro, etc.).
- Strict grounding system prompt to eliminate hallucinations and enforce citations.
- Follow-up conversation history management without overriding document context.
- Streaming and synchronous generation.
- Clear error handling (missing API keys, quota exhaustion, network issues).
"""

from dataclasses import dataclass
import logging
import os
from typing import Any, Dict, Generator, List, Optional

logger = logging.getLogger(__name__)


# System Prompt strictly enforcing anti-hallucination and grounded citations
SYSTEM_PROMPT = """You are ResearchPilot, an AI research assistant. Your responsibility is to answer questions using the document passages provided in the context.

Rules:
1. Use the supplied document context as the primary source of information.
2. Do not invent facts or make unsupported assumptions.
3. If the answer is not available in the retrieved context, clearly state that the uploaded documents do not contain sufficient information to answer the question.
4. Distinguish between explicitly stated information and reasonable interpretations.
5. Provide clear, structured, concise answers.
6. Refer to the relevant document and page number wherever possible (e.g., [Doc: filename.pdf, Page: X]).
7. Never fabricate citations or source references.
8. If the question is unrelated to the uploaded documents, explain that you can only answer using the available document context."""


@dataclass
class ChatMessage:
    """Represents a conversation turn."""
    role: str  # "user" or "assistant"
    content: str


class LLMServiceError(Exception):
    """Custom exception for LLM-related issues."""
    pass


class LLMService:
    """
    Manages interaction with Google Gemini models.
    Supports both standard and streaming responses.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model_name: Optional[str] = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,  # Low temperature for fact-grounded responses
    ):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model_name = model_name or os.getenv("GEMINI_MODEL_NAME", "gemini-3.5-flash")
        self.max_output_tokens = max_output_tokens
        self.temperature = temperature
        self._client = None
        self._init_sdk()

    def _init_sdk(self) -> None:
        """Initializes Google GenAI SDK client."""
        if not self.api_key:
            logger.warning("No Gemini API key supplied to LLMService.")
            return

        try:
            # Check for current google-genai SDK first
            try:
                from google import genai
                self._client = genai.Client(api_key=self.api_key)
                self._sdk_type = "google-genai"
                logger.info("Initialized Google GenAI SDK (google-genai) with model '%s'", self.model_name)
            except (ImportError, Exception):
                # Fallback to google-generativeai SDK
                import google.generativeai as genai_legacy
                genai_legacy.configure(api_key=self.api_key)
                self._client = genai_legacy.GenerativeModel(
                    model_name=self.model_name,
                    system_instruction=SYSTEM_PROMPT,
                )
                self._sdk_type = "google-generativeai"
                logger.info("Initialized Google GenerativeAI SDK (legacy) with model '%s'", self.model_name)
        except Exception as e:
            logger.error("Failed to initialize Gemini API client: %s", str(e))
            self._client = None

    def is_configured(self) -> bool:
        """Checks if a valid API key has been configured."""
        return bool(self.api_key and self.api_key.strip())

    def update_configuration(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        """Allows dynamic runtime reconfiguration of API credentials and model."""
        if api_key is not None:
            self.api_key = api_key.strip()
        if model_name is not None:
            self.model_name = model_name
        self._init_sdk()

    def _construct_user_prompt(
        self,
        query: str,
        retrieved_context: str,
        conversation_history: Optional[List[ChatMessage]] = None,
    ) -> str:
        """
        Builds the prompt containing retrieved document context, prior chat context, and query.
        """
        history_str = ""
        if conversation_history:
            # Include last 3 exchanges for context continuity
            recent_turns = conversation_history[-4:]
            formatted_turns = []
            for msg in recent_turns:
                role_label = "User" if msg.role == "user" else "Assistant"
                formatted_turns.append(f"{role_label}: {msg.content}")
            history_str = "\nRelevant Prior Conversation:\n" + "\n".join(formatted_turns) + "\n"

        prompt = f"""--- RETRIEVED DOCUMENT CONTEXT ---
{retrieved_context}
--- END DOCUMENT CONTEXT ---
{history_str}
User Question: {query}

Instructions:
Answer the question based STRICTLY on the document context provided above.
Cite the originating document name and page number for each fact stated.
If the context does not contain the answer, reply:
"The uploaded documents do not contain sufficient information to answer this question."
"""
        return prompt

    def generate_response(
        self,
        query: str,
        retrieved_context: str,
        conversation_history: Optional[List[ChatMessage]] = None,
    ) -> str:
        """
        Synchronously generates an answer using Gemini.
        """
        if not self.is_configured():
            raise LLMServiceError(
                "Gemini API key is not configured. Please set GEMINI_API_KEY in your .env file "
                "or enter it in the sidebar settings."
            )

        full_prompt = self._construct_user_prompt(query, retrieved_context, conversation_history)

        candidate_models = [self.model_name]
        for fallback in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"):
            if fallback not in candidate_models:
                candidate_models.append(fallback)

        last_err = None
        for model_to_try in candidate_models:
            try:
                if hasattr(self, "_sdk_type") and self._sdk_type == "google-genai":
                    from google.genai import types
                    response = self._client.models.generate_content(
                        model=model_to_try,
                        contents=full_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=self.temperature,
                            max_output_tokens=self.max_output_tokens,
                        ),
                    )
                    self.model_name = model_to_try
                    return response.text or ""
                else:
                    # google-generativeai fallback
                    response = self._client.generate_content(
                        full_prompt,
                        generation_config={
                            "temperature": self.temperature,
                            "max_output_tokens": self.max_output_tokens,
                        },
                    )
                    return response.text or ""
            except Exception as e:
                err_msg = str(e)
                last_err = e
                logger.warning("Attempt with model '%s' failed: %s", model_to_try, err_msg)
                # If 404/not found/no longer available, continue to next fallback model
                if "404" in err_msg or "not found" in err_msg.lower() or "no longer available" in err_msg.lower():
                    continue
                # If rate-limit or invalid key, break and raise
                break

        err_msg = str(last_err) if last_err else "Unknown LLM error"
        logger.error("Gemini generation error: %s", err_msg)
        if "429" in err_msg or "quota" in err_msg.lower():
            raise LLMServiceError(
                "Gemini API quota exceeded or rate limit hit. Please wait a moment or check your API quota."
            ) from last_err
        elif "400" in err_msg or "api_key" in err_msg.lower() or "invalid" in err_msg.lower():
            raise LLMServiceError(
                "Invalid Gemini API key or request parameters. Please verify your API key."
            ) from last_err
        else:
            raise LLMServiceError(f"Error communicating with Gemini API: {err_msg}") from last_err

    def stream_response(
        self,
        query: str,
        retrieved_context: str,
        conversation_history: Optional[List[ChatMessage]] = None,
    ) -> Generator[str, None, None]:
        """
        Streams response chunks from Gemini for live UI rendering.
        """
        if not self.is_configured():
            raise LLMServiceError(
                "Gemini API key is not configured. Please provide your API key in the settings."
            )

        full_prompt = self._construct_user_prompt(query, retrieved_context, conversation_history)

        try:
            if hasattr(self, "_sdk_type") and self._sdk_type == "google-genai":
                from google.genai import types
                stream = self._client.models.generate_content_stream(
                    model=self.model_name,
                    contents=full_prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_PROMPT,
                        temperature=self.temperature,
                        max_output_tokens=self.max_output_tokens,
                    ),
                )
                for chunk in stream:
                    if chunk.text:
                        yield chunk.text
            else:
                # google-generativeai fallback
                response = self._client.generate_content(
                    full_prompt,
                    generation_config={
                        "temperature": self.temperature,
                        "max_output_tokens": self.max_output_tokens,
                    },
                    stream=True,
                )
                for chunk in response:
                    if chunk.text:
                        yield chunk.text
        except Exception as e:
            err_msg = str(e)
            logger.error("Gemini streaming error: %s", err_msg)
            if "429" in err_msg or "quota" in err_msg.lower():
                raise LLMServiceError("Gemini API quota or rate limit exceeded.") from e
            raise LLMServiceError(f"Streaming error: {err_msg}") from e
