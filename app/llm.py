"""
BuddhiVivek LLM Client - Unified interface for Groq, NVIDIA, and local transformer.

Supports:
1. Groq API (primary - fast, free tier)
2. NVIDIA NIM API (fallback)
3. Local Buddhi Transformer (optional)
4. Remote model server (optional)

Usage:
    from app.llm import call_llm, call_llm_json, call_llm_groq

    # Auto-routes to best available provider
    response = await call_llm(
        system_prompt="You are helpful.",
        user_prompt="Hello!"
    )
"""

import os
import json
import asyncio
import logging
import httpx
from typing import Dict, List, Optional
from functools import lru_cache

from app.config import settings

logger = logging.getLogger("buddhi.llm")

# Global caches
_model = None
_tokenizer = None
_semaphore = None
_http_client = None
_openai_clients = {}
_detected_mode_cache = None

# Mode selection: "auto" | "groq" | "nvidia" | "local" | "server"
LLM_MODE = os.getenv("LLM_MODE", "auto")
SERVER_URL = os.getenv("TRANSFORMER_URL", "http://localhost:8001")


def get_http_client() -> httpx.AsyncClient:
    """Get or create HTTP client for server mode."""
    global _http_client
    if _http_client is None or _http_client.is_closed:
        _http_client = httpx.AsyncClient(
            base_url=SERVER_URL,
            timeout=httpx.Timeout(60.0, connect=10.0),
            limits=httpx.Limits(max_connections=100),
        )
    return _http_client

def get_openai_client(base_url: str, api_key: str) -> "AsyncOpenAI":
    """Get or create a cached AsyncOpenAI client."""
    from openai import AsyncOpenAI
    cache_key = f"{base_url}|{api_key}"
    if cache_key not in _openai_clients:
        _openai_clients[cache_key] = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key
        )
    return _openai_clients[cache_key]


def get_local_model():
    """Get or create local model instance."""
    global _model, _tokenizer, _semaphore

    if _model is None:
        import torch
        from buddhi_transformer.model import BuddhiTransformer
        from buddhi_transformer.config import BuddhiConfig
        from transformers import AutoTokenizer

        model_path = os.getenv("MODEL_PATH", "./checkpoints/phase3/merged")

        if not os.path.exists(model_path):
            raise RuntimeError(f"Model not found at {model_path}. Set LLM_MODE=groq or LLM_MODE=nvidia.")

        config = BuddhiConfig.from_pretrained(f"{model_path}/config.json")
        _model = BuddhiTransformer(config)

        state_dict = torch.load(
            f"{model_path}/pytorch_model.bin",
            map_location="cpu",
            weights_only=True
        )
        _model.load_state_dict(state_dict)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _model = _model.to(device)
        _model.eval()

        _tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B")
        _tokenizer.pad_token = _tokenizer.eos_token
        _semaphore = asyncio.Semaphore(4)

    return _model, _tokenizer, _semaphore


def extract_persona(agent_data: Dict) -> Dict[str, "torch.Tensor"]:
    """Extract persona features from agent data."""
    import torch

    emotion_map = {
        "anxious": 0, "optimistic": 1, "skeptical": 2,
        "neutral": 3, "contrarian": 4,
    }
    culture_map = {
        "Tamil Nadu": 0, "Maharashtra": 1, "Delhi": 2, "Bengal": 3,
        "Punjab": 4, "Telangana": 5, "Kerala": 6, "Gujarat": 7,
    }

    return {
        "political_lean": torch.tensor([[float(agent_data.get("political_lean", 0.0))]]),
        "emotion_id": torch.tensor([emotion_map.get(agent_data.get("emotion_bias", "neutral"), 3)]),
        "culture_id": torch.tensor([culture_map.get(agent_data.get("culture", "Delhi"), 2)]),
        "age_norm": torch.tensor([[float(agent_data.get("age", 30)) / 70.0]]),
    }


def format_prompt(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    expect_json: bool = False,
) -> str:
    """Format prompt with special tokens."""
    if agent_data:
        persona_str = (
            f"You are {agent_data.get('name', 'an agent')}, "
            f"a {agent_data.get('profession', 'person')} from {agent_data.get('culture', 'unknown')} "
            f"with {agent_data.get('emotion_bias', 'neutral')} outlook. "
            f"Political lean: {agent_data.get('political_lean', 0.0):.2f}. "
            f"Age: {agent_data.get('age', 30)}."
        )
        full_system = f"{system_prompt}\n\n{persona_str}"
    else:
        full_system = system_prompt

    prompt = f"<|system|>{full_system}<|end|>\n"
    prompt += f"<|user|>{user_prompt}<|end|>\n"
    prompt += f"<|assistant|>"

    if expect_json:
        prompt += "Return only valid JSON. "

    return prompt


# =============================================================================
# Groq API (Primary - Fast, Free Tier)
# =============================================================================

async def call_llm_groq(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
    temperature: float = None,
    expect_json: bool = True,
) -> str:
    """Call Groq API for fast inference."""
    client = get_openai_client(
        base_url=settings.GROQ_BASE_URL,
        api_key=settings.GROQ_API_KEY,
    )

    # Inject persona if provided
    if agent_data:
        persona_str = (
            f"You are {agent_data.get('name', 'an agent')}, "
            f"a {agent_data.get('profession', 'person')} from {agent_data.get('culture', 'unknown')} "
            f"with {agent_data.get('emotion_bias', 'neutral')} outlook."
        )
        full_system = f"{system_prompt}\n\n{persona_str}"
    else:
        full_system = system_prompt

    if expect_json:
        user_prompt = user_prompt + "\n\nIMPORTANT: Return only valid JSON. No explanation, no markdown. Raw JSON only."

    for attempt in range(2):
        try:
            response = await client.chat.completions.create(
                model=settings.GROQ_MODEL,
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content.strip()

            # Strip markdown
            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            return content

        except Exception as e:
            # Handle rate limits - fail fast to fallback
            error_msg = str(e).lower()
            if "429" in error_msg or "rate limit" in error_msg:
                logger.warning(f"Groq Rate Limit exceeded (429). Failing fast to fallback.")
                raise RuntimeError(f"Groq API Rate Limit: {str(e)}")
                
            if attempt == 0:
                await asyncio.sleep(1)
                continue
            raise RuntimeError(f"Groq API call failed: {str(e)}")


async def call_llm_json_groq(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
) -> Dict:
    """Call Groq API and parse JSON response."""
    content = await call_llm_groq(
        system_prompt,
        user_prompt,
        agent_data=agent_data,
        max_tokens=max_tokens,
        expect_json=True,
    )
    return json.loads(content)


# =============================================================================
# NVIDIA NIM API (Fallback)
# =============================================================================

async def call_llm_nvidia(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
    temperature: float = None,
    expect_json: bool = True,
) -> str:
    """Call NVIDIA NIM API."""
    client = get_openai_client(
        base_url=settings.NVIDIA_BASE_URL,
        api_key=settings.NVIDIA_API_KEY,
    )

    if agent_data:
        persona_str = (
            f"You are {agent_data.get('name', 'an agent')}, "
            f"a {agent_data.get('profession', 'person')} from {agent_data.get('culture', 'unknown')} "
            f"with {agent_data.get('emotion_bias', 'neutral')} outlook."
        )
        full_system = f"{system_prompt}\n\n{persona_str}"
    else:
        full_system = system_prompt

    if expect_json:
        user_prompt = user_prompt + "\n\nIMPORTANT: Return only valid JSON. No explanation, no markdown. Raw JSON only."

    for attempt in range(2):
        try:
            response = await client.chat.completions.create(
                model=settings.NVIDIA_MODEL,
                messages=[
                    {"role": "system", "content": full_system},
                    {"role": "user", "content": user_prompt}
                ],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            content = response.choices[0].message.content.strip()

            if content.startswith("```"):
                content = content.split("```")[1]
                if content.startswith("json"):
                    content = content[4:]
                content = content.strip()

            return content

        except Exception as e:
            if attempt == 0:
                await asyncio.sleep(2)
                continue
            raise RuntimeError(f"NVIDIA API call failed: {str(e)}")


async def call_llm_json_nvidia(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
) -> Dict:
    """Call NVIDIA API and parse JSON response."""
    content = await call_llm_nvidia(
        system_prompt,
        user_prompt,
        agent_data=agent_data,
        max_tokens=max_tokens,
        expect_json=True,
    )
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        content = await call_llm_nvidia(
            system_prompt,
            user_prompt + "\n\nYou MUST return ONLY a JSON object.",
            agent_data=agent_data,
            max_tokens=max_tokens,
            expect_json=False,
        )
        return json.loads(content)


# =============================================================================
# Local Model (Optional)
# =============================================================================

async def call_llm_local(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    expect_json: bool = True,
) -> str:
    """Call local model directly."""
    import torch

    model, tokenizer, semaphore = get_local_model()
    device = model.device

    prompt = format_prompt(system_prompt, user_prompt, agent_data, expect_json)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)

    persona_features = None
    if agent_data:
        persona_features = extract_persona(agent_data)
        persona_features = {k: v.to(device) for k, v in persona_features.items()}

    async with semaphore:
        def generate():
            with torch.no_grad():
                outputs = model.generate(
                    inputs["input_ids"],
                    persona_features=persona_features,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    top_p=0.9,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            return outputs

        outputs = await asyncio.to_thread(generate)

    generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
    response = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()

    if expect_json:
        response = _clean_json_response(response)

    return response


# =============================================================================
# Remote Server (Optional)
# =============================================================================

async def call_llm_server(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = 256,
    temperature: float = 0.7,
    expect_json: bool = True,
) -> str:
    """Call remote model server."""
    client = get_http_client()

    payload = {
        "prompt": user_prompt,
        "system_prompt": system_prompt,
        "persona": agent_data,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "expect_json": expect_json,
    }

    response = await client.post("/generate", json=payload)
    response.raise_for_status()

    result = response.json()
    if not result.get("success"):
        raise RuntimeError(f"Server error: {result}")

    return result["content"]


# =============================================================================
# Unified Interface (Auto-routing)
# =============================================================================

def _clean_json_response(content: str) -> str:
    """Clean JSON output from model."""
    if content.startswith("```"):
        content = content.split("```")[1] if "```" in content[3:] else content[3:]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()
    return content


async def _detect_mode() -> str:
    """Auto-detect available LLM mode with caching."""
    global _detected_mode_cache
    if _detected_mode_cache:
        return _detected_mode_cache

    if LLM_MODE != "auto":
        _detected_mode_cache = LLM_MODE
        return LLM_MODE

    # Check for local model
    model_path = os.getenv("MODEL_PATH", "./checkpoints/phase3/merged")
    if os.path.exists(model_path):
        _detected_mode_cache = "local"
        return "local"

    # Check for server with short timeout
    try:
        async with httpx.AsyncClient(timeout=1.0) as client:
            response = await client.get(f"{SERVER_URL}/health")
            if response.status_code == 200:
                _detected_mode_cache = "server"
                return "server"
    except Exception:
        pass

    # Check for Groq
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.startswith("gsk_"):
        _detected_mode_cache = "groq"
        return "groq"

    # Check for NVIDIA
    if settings.NVIDIA_API_KEY and settings.NVIDIA_API_KEY.startswith("nvapi-"):
        _detected_mode_cache = "nvidia"
        return "nvidia"

    _detected_mode_cache = "nvidia"  # Default fallback
    return _detected_mode_cache


async def call_llm(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
    temperature: float = None,
    expect_json: bool = True,
) -> str:
    """
    Unified LLM call function with auto-routing.

    Priority:
    1. Groq API (fastest, free tier)
    2. NVIDIA NIM API (fallback)
    3. Local transformer (if available)
    4. Remote server (if running)
    """
    mode = await _detect_mode()

    if mode == "groq":
        return await call_llm_groq(
            system_prompt, user_prompt, agent_data, max_tokens, temperature, expect_json
        )
    elif mode == "nvidia":
        return await call_llm_nvidia(
            system_prompt, user_prompt, agent_data, max_tokens, temperature, expect_json
        )
    elif mode == "local":
        return await call_llm_local(
            system_prompt, user_prompt, agent_data, max_tokens, temperature, expect_json
        )
    elif mode == "server":
        return await call_llm_server(
            system_prompt, user_prompt, agent_data, max_tokens, temperature, expect_json
        )
    else:
        # Final fallback to Groq
        return await call_llm_groq(
            system_prompt, user_prompt, agent_data, max_tokens, temperature, expect_json
        )


async def call_llm_json(
    system_prompt: str,
    user_prompt: str,
    agent_data: Optional[Dict] = None,
    max_tokens: int = None,
) -> Dict:
    """Call LLM and parse JSON response (auto-routed)."""
    mode = await _detect_mode()

    if mode == "groq":
        return await call_llm_json_groq(system_prompt, user_prompt, agent_data, max_tokens)
    elif mode == "nvidia":
        return await call_llm_json_nvidia(system_prompt, user_prompt, agent_data, max_tokens)
    else:
        # Default to Groq
        return await call_llm_json_groq(system_prompt, user_prompt, agent_data, max_tokens)


async def batch_call_llm(
    prompts: List[tuple],
    max_tokens: int = 256,
    temperature: float = 0.7,
    expect_json: bool = True,
) -> List[str]:
    """Batch multiple LLM calls."""
    tasks = [
        call_llm(system, user, agent, max_tokens, temperature, expect_json)
        for system, user, agent in prompts
    ]
    return await asyncio.gather(*tasks)


async def shutdown():
    """Cleanup resources."""
    global _http_client
    if _http_client and not _http_client.is_closed:
        await _http_client.aclose()
