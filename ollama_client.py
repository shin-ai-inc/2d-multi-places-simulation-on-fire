"""
Ollama API client for LLM agent communication
"""
import requests
import json
import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Constants
DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.2"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 200
DEFAULT_REPEAT_PENALTY = 1.1
DEFAULT_REPEAT_LAST_N = 128
DEFAULT_MIN_P = 0.05
API_TIMEOUT = 15        # Warm llama3.2:3b @ 100 tokens ≈ 1.5s warm; 15s gives ample margin
API_TIMEOUT_SMART = 20  # Warm qwen3.5:4b with /no_think: 15s warm + margin
WARMUP_TIMEOUT = 150    # Cold model load: measured 87.7s; 150s allows margin
CONNECTION_CHECK_TIMEOUT = 5


class OllamaClient:
    """Client for interacting with Ollama API"""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        model: str = DEFAULT_MODEL,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repeat_penalty: float = DEFAULT_REPEAT_PENALTY,
        repeat_last_n: int = DEFAULT_REPEAT_LAST_N,
        min_p: float = DEFAULT_MIN_P
    ):
        self.base_url = base_url.rstrip('/')
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.repeat_penalty = repeat_penalty
        self.repeat_last_n = repeat_last_n
        self.min_p = min_p
        self.api_url = f"{self.base_url}/api/generate"
        # Qwen models need longer timeout (model load + inference)
        self._timeout = API_TIMEOUT_SMART if self._is_qwen_model() else API_TIMEOUT

    def _is_qwen_model(self) -> bool:
        return self.model.lower().startswith('qwen')

    def warmup(self) -> bool:
        """Preload model into GPU memory via keep_alive request.

        Sends a minimal prompt to trigger model loading before the simulation starts,
        avoiding timeout on the first real inference call.
        Returns True if successful.
        """
        logger.info(f"Warming up model '{self.model}'...")
        try:
            payload = {
                "model": self.model,
                "prompt": "/no_think\n{}" if self._is_qwen_model() else "{}",
                "stream": False,
                "keep_alive": "10m",
                "options": {"num_predict": 1, "temperature": 0.0}
            }
            response = requests.post(
                self.api_url,
                json=payload,
                timeout=WARMUP_TIMEOUT
            )
            response.raise_for_status()
            logger.info(f"Model '{self.model}' loaded and ready.")
            return True
        except Exception as e:
            logger.warning(f"Warmup failed for '{self.model}': {e}")
            return False

    def generate(
        self,
        prompt: str,
        temperature: float = None,
        max_tokens: int = None
    ) -> str:
        """
        Generate text using Ollama API

        Args:
            prompt: Input prompt for the LLM
            temperature: Sampling temperature (uses instance default if None)
            max_tokens: Maximum tokens to generate (uses instance default if None)

        Returns:
            Generated text response
        """
        if temperature is None:
            temperature = self.temperature
        if max_tokens is None:
            max_tokens = self.max_tokens

        # Prepend /no_think for Qwen3.5 to suppress <think> blocks → pure JSON output
        if self._is_qwen_model():
            prompt = "/no_think\n" + prompt

        try:
            payload = {
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "keep_alive": "30m",  # Keep model hot for full simulation duration
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                    "repeat_penalty": self.repeat_penalty,
                    "repeat_last_n": self.repeat_last_n,
                    "min_p": self.min_p
                }
            }

            response = requests.post(
                self.api_url,
                json=payload,
                timeout=self._timeout
            )
            response.raise_for_status()

            result = response.json()
            return result.get("response", "").strip()

        except requests.exceptions.RequestException as e:
            logger.error(f"Error calling Ollama API: {e}")
            return ""
        except Exception as e:
            logger.error(f"Unexpected error in Ollama client: {e}")
            return ""

    def check_connection(self) -> bool:
        """Check if Ollama server is accessible.

        Uses /api/version (lightweight) instead of /api/tags which can return
        an empty body when the model list is large (23+ models), causing a false
        negative connection check failure.
        """
        try:
            response = requests.get(
                f"{self.base_url}/api/version",
                timeout=CONNECTION_CHECK_TIMEOUT
            )
            return response.status_code == 200 and len(response.content) > 0
        except Exception:
            return False

    def list_models(self) -> List[str]:
        """List all available models in Ollama"""
        try:
            response = requests.get(
                f"{self.base_url}/api/tags",
                timeout=API_TIMEOUT  # /api/tags is slow with 20+ models; needs full timeout
            )
            response.raise_for_status()
            data = response.json()
            models = [model['name'] for model in data.get('models', [])]
            return models
        except Exception as e:
            logger.error(f"Error listing models: {e}")
            return []

    def check_model_exists(self) -> bool:
        """Check if the specified model exists.

        Uses /api/show (model-specific) instead of /api/tags (full list) —
        /api/tags is O(N) for N deployed models and times out when N is large
        (e.g. 264 models = >60 s). /api/show returns 200/404 in <1 s.
        """
        try:
            response = requests.post(
                f"{self.base_url}/api/show",
                json={"model": self.model},
                timeout=CONNECTION_CHECK_TIMEOUT,
            )
            return response.status_code == 200
        except Exception:
            # Fall back to list_models() scan if /api/show is unavailable
            return self.model in self.list_models()
