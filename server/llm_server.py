#!/usr/bin/env python3
"""
Buddhi Transformer Model Server.

High-performance serving using vLLM for optimized GPU inference.
Provides REST API compatible with Buddhi's existing LLM interface.

Usage:
    python llm_server.py --model ./checkpoints/phase3/merged --port 8001
"""

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import uvicorn

# Try vLLM first, fallback to transformers
try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    from transformers import AutoTokenizer
    import torch
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from buddhi_transformer.model import BuddhiTransformer
    from buddhi_transformer.config import BuddhiConfig


# =============================================================================
# Request/Response Models
# =============================================================================

class GenerationRequest(BaseModel):
    """Request model for text generation."""
    prompt: str
    system_prompt: Optional[str] = "You are a helpful assistant."
    persona: Optional[Dict] = None
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: Optional[int] = None
    expect_json: bool = False
    seed: Optional[int] = None


class GenerationResponse(BaseModel):
    """Response model for text generation."""
    success: bool
    content: str
    usage: Dict[str, int] = Field(default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0})
    model_info: Dict[str, str] = Field(default_factory=dict)


class BatchGenerationRequest(BaseModel):
    """Batch request for multiple generations."""
    requests: List[GenerationRequest]


class BatchGenerationResponse(BaseModel):
    """Batch response with multiple generations."""
    success: bool
    results: List[GenerationResponse]
    total_time_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    gpu_available: bool
    queue_size: int


# =============================================================================
# Model Server
# =============================================================================

class BuddhiServer:
    """Model server with vLLM or transformers backend."""

    def __init__(
        self,
        model_path: str,
        port: int = 8001,
        host: str = "0.0.0.0",
        tensor_parallel_size: int = 1,
        max_model_len: int = 16384,
    ):
        self.model_path = model_path
        self.port = port
        self.host = host
        self.tensor_parallel_size = tensor_parallel_size
        self.max_model_len = max_model_len

        self.llm = None
        self.tokenizer = None
        self.model = None
        self.device = None
        self.use_vllm = VLLM_AVAILABLE

        self._request_queue: List[Dict] = []

    def load_model(self):
        """Load model into memory."""
        if self.use_vllm:
            self._load_vllm()
        else:
            self._load_transformers()

    def _load_vllm(self):
        """Load model with vLLM for optimized inference."""
        print(f"Loading model with vLLM from {self.model_path}...")

        self.llm = LLM(
            model=self.model_path,
            tensor_parallel_size=self.tensor_parallel_size,
            max_model_len=self.max_model_len,
            gpu_memory_utilization=0.9,
            trust_remote_code=True,
            enforce_eager=False,
            swap_space=4,
        )

        # vLLM handles tokenizer internally
        print(f"vLLM model loaded successfully")
        print(f"  GPU memory: {self.llm.llm_engine.model_executor.max_shared_memory_per_gpu()}")

    def _load_transformers(self):
        """Load model with transformers (fallback)."""
        print(f"Loading model with transformers from {self.model_path}...")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # Load config and model
        config_path = Path(self.model_path) / "config.json"
        if config_path.exists():
            config = BuddhiConfig.from_pretrained(str(config_path))
            self.model = BuddhiTransformer(config).to(self.device)
            self.model.load_state_dict(
                torch.load(Path(self.model_path) / "pytorch_model.bin", map_location=self.device, weights_only=True)
            )
            self.model.eval()
        else:
            raise FileNotFoundError(f"Model config not found at {self.model_path}")

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            "meta-llama/Llama-3.2-3B",
            trust_remote_code=True,
        )
        self.tokenizer.pad_token = self.tokenizer.eos_token

        print(f"Transformers model loaded successfully")

    def format_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
        persona: Optional[Dict] = None,
        expect_json: bool = False,
    ) -> str:
        """Format prompt for Buddhi Transformer."""
        # Inject persona into system prompt if provided
        if persona:
            persona_str = (
                f"You are {persona.get('name', 'an agent')}, "
                f"a {persona.get('profession', 'person')} from {persona.get('culture', 'unknown')} "
                f"with {persona.get('emotion_bias', 'neutral')} outlook. "
                f"Political lean: {persona.get('political_lean', 0.0):.2f}. "
                f"Age: {persona.get('age', 30)}."
            )
            full_system = f"{system_prompt}\n\n{persona_str}"
        else:
            full_system = system_prompt

        # Format with special tokens
        prompt = f"<|system|>{full_system}<|end|>\n"
        prompt += f"<|user|>{user_prompt}<|end|>\n"
        prompt += f"<|assistant|>"

        if expect_json:
            prompt += "Return only valid JSON. "

        return prompt

    async def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate text for a single request."""
        import time
        start_time = time.time()

        # Format prompt
        prompt = self.format_prompt(
            request.system_prompt,
            request.prompt,
            request.persona,
            request.expect_json,
        )

        try:
            if self.use_vllm:
                content, prompt_tokens, completion_tokens = self._generate_vllm(prompt, request)
            else:
                content, prompt_tokens, completion_tokens = await self._generate_transformers(prompt, request)

            # Strip JSON markers if model adds them
            if request.expect_json:
                content = self._clean_json_output(content)

            return GenerationResponse(
                success=True,
                content=content,
                usage={
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                },
                model_info={
                    "path": self.model_path,
                    "backend": "vllm" if self.use_vllm else "transformers",
                },
            )

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")

    def _generate_vllm(self, prompt: str, request: GenerationRequest) -> tuple:
        """Generate with vLLM."""
        sampling_params = SamplingParams(
            temperature=request.temperature,
            max_tokens=request.max_tokens,
            top_p=request.top_p,
            top_k=request.top_k if request.top_k else -1,
            stop=["<|end|>", "<|user|>", "<|system|>"],
        )

        outputs = self.llm.generate([prompt], sampling_params)

        output = outputs[0]
        content = output.outputs[0].text.strip()
        prompt_tokens = len(output.prompt_token_ids)
        completion_tokens = len(output.outputs[0].token_ids)

        return content, prompt_tokens, completion_tokens

    async def _generate_transformers(self, prompt: str, request: GenerationRequest) -> tuple:
        """Generate with transformers (fallback)."""
        # Tokenize
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        prompt_tokens = inputs["input_ids"].shape[1]

        # Extract persona features if provided
        persona_features = None
        if request.persona:
            persona_features = self._extract_persona_features(request.persona)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                inputs["input_ids"],
                persona_features=persona_features,
                max_new_tokens=request.max_tokens,
                temperature=request.temperature,
                top_p=request.top_p,
                top_k=request.top_k,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        # Decode
        generated_ids = outputs[0, inputs["input_ids"].shape[1]:]
        content = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        completion_tokens = len(generated_ids)

        return content, prompt_tokens, completion_tokens

    def _extract_persona_features(self, persona: Dict) -> Dict[str, torch.Tensor]:
        """Extract persona features for model conditioning."""
        emotion_map = {
            "anxious": 0, "optimistic": 1, "skeptical": 2,
            "neutral": 3, "contrarian": 4,
        }
        culture_map = {
            "Tamil Nadu": 0, "Maharashtra": 1, "Delhi": 2, "Bengal": 3,
            "Punjab": 4, "Telangana": 5, "Kerala": 6, "Gujarat": 7,
        }

        return {
            "political_lean": torch.tensor([[persona.get("political_lean", 0.0)]]).to(self.device),
            "emotion_id": torch.tensor([emotion_map.get(persona.get("emotion_bias", "neutral"), 3)]).to(self.device),
            "culture_id": torch.tensor([culture_map.get(persona.get("culture", "Delhi"), 2)]).to(self.device),
            "age_norm": torch.tensor([[persona.get("age", 30) / 70.0]]).to(self.device),
        }

    def _clean_json_output(self, content: str) -> str:
        """Clean JSON output from model."""
        # Strip markdown code fences
        if content.startswith("```"):
            content = content.split("```")[1] if "```" in content[3:] else content[3:]
            if content.startswith("json"):
                content = content[4:]

        content = content.strip()

        # Ensure starts with { or [
        if content and not (content.startswith("{") or content.startswith("[")):
            # Try to find JSON in content
            for i, char in enumerate(content):
                if char in "{[":
                    content = content[i:]
                    break

        return content

    async def batch_generate(
        self,
        requests: List[GenerationRequest],
    ) -> BatchGenerationResponse:
        """Generate for multiple requests in batch."""
        import time
        start_time = time.time()

        if self.use_vllm:
            # vLLM handles batching natively
            prompts = [
                self.format_prompt(
                    r.system_prompt, r.prompt, r.persona, r.expect_json
                )
                for r in requests
            ]

            sampling_params = SamplingParams(
                temperature=max(r.temperature for r in requests),
                max_tokens=max(r.max_tokens for r in requests),
                top_p=0.9,
                stop=["<|end|>"],
            )

            outputs = self.llm.generate(prompts, sampling_params)

            results = []
            for i, output in enumerate(outputs):
                content = output.outputs[0].text.strip()
                if requests[i].expect_json:
                    content = self._clean_json_output(content)

                results.append(GenerationResponse(
                    success=True,
                    content=content,
                    usage={
                        "prompt_tokens": len(output.prompt_token_ids),
                        "completion_tokens": len(output.outputs[0].token_ids),
                    },
                ))

            total_time = (time.time() - start_time) * 1000

            return BatchGenerationResponse(
                success=True,
                results=results,
                total_time_ms=total_time,
            )

        else:
            # Sequential for transformers fallback
            results = []
            for request in requests:
                result = await self.generate(request)
                results.append(result)

            total_time = (time.time() - start_time) * 1000

            return BatchGenerationResponse(
                success=True,
                results=results,
                total_time_ms=total_time,
            )

    def get_health(self) -> HealthResponse:
        """Get server health status."""
        gpu_available = torch.cuda.is_available() if torch else False

        return HealthResponse(
            status="healthy",
            model_loaded=self.llm is not None or self.model is not None,
            gpu_available=gpu_available,
            queue_size=len(self._request_queue),
        )


# =============================================================================
# FastAPI Application
# =============================================================================

def create_app(server: BuddhiServer) -> FastAPI:
    """Create FastAPI application."""
    app = FastAPI(
        title="Buddhi Transformer Server",
        description="High-performance model serving for Buddhi Transformer",
        version="1.0.0",
    )

    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    async def health_check():
        """Health check endpoint."""
        return server.get_health()

    @app.post("/generate", response_model=GenerationResponse)
    async def generate(request: GenerationRequest):
        """Generate text for a single request."""
        return await server.generate(request)

    @app.post("/batch/generate", response_model=BatchGenerationResponse)
    async def batch_generate(request: BatchGenerationRequest):
        """Generate text for multiple requests."""
        return await server.batch_generate(request.requests)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        """OpenAI-compatible chat completions endpoint."""
        data = await request.json()

        messages = data.get("messages", [])
        max_tokens = data.get("max_tokens", 256)
        temperature = data.get("temperature", 0.7)

        # Extract system and user messages
        system_prompt = "You are a helpful assistant."
        user_prompt = ""

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                system_prompt = content
            elif role == "user":
                user_prompt = content

        gen_request = GenerationRequest(
            prompt=user_prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        response = await server.generate(gen_request)

        return {
            "id": "buddhi-123",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": server.model_path,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": response.content,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": response.usage,
        }

    return app


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Buddhi Transformer Model Server")
    parser.add_argument("--model", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--port", type=int, default=8001, help="Server port")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Server host")
    parser.add_argument("--tensor-parallel", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--max-len", type=int, default=16384, help="Max model length")
    args = parser.parse_args()

    # Create and load server
    server = BuddhiServer(
        model_path=args.model,
        port=args.port,
        host=args.host,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=args.max_len,
    )

    print("Loading model...")
    server.load_model()

    # Create app
    app = create_app(server)

    # Start server
    print(f"\nStarting server on {args.host}:{args.port}")
    print(f"Endpoints:")
    print(f"  GET  /health - Health check")
    print(f"  POST /generate - Single generation")
    print(f"  POST /batch/generate - Batch generation")
    print(f"  POST /v1/chat/completions - OpenAI-compatible")

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
