"""Tokenizer utilities for Buddhi Transformer."""

from typing import Optional, List, Union
import os


class BuddhiTokenizer:
    """
    Tokenizer for Buddhi Transformer.

    Uses a Llama-compatible tokenizer with special tokens for:
    - System prompts
    - User/Assistant turns
    - Persona features
    - JSON mode
    """

    # Special tokens
    BOS_TOKEN = "<|begin_of_text|>"
    EOS_TOKEN = "<|end|>"
    PAD_TOKEN = "<|pad|>"
    SYSTEM_TOKEN = "<|system|>"
    USER_TOKEN = "<|user|>"
    ASSISTANT_TOKEN = "<|assistant|>"
    JSON_TOKEN = "<|json|>"

    def __init__(
        self,
        vocab_path: Optional[str] = None,
        pretrained_tokenizer: str = "meta-llama/Llama-3.2-3B",
    ):
        """
        Initialize tokenizer.

        Args:
            vocab_path: Path to vocab file (if loading from scratch)
            pretrained_tokenizer: HuggingFace tokenizer to load
        """
        self.special_tokens = {
            'bos_token': self.BOS_TOKEN,
            'eos_token': self.EOS_TOKEN,
            'pad_token': self.PAD_TOKEN,
            'additional_special_tokens': [
                self.SYSTEM_TOKEN,
                self.USER_TOKEN,
                self.ASSISTANT_TOKEN,
                self.JSON_TOKEN,
            ]
        }

        if vocab_path is not None and os.path.exists(vocab_path):
            # Load from local vocab
            from transformers import LlamaTokenizerFast
            self._tokenizer = LlamaTokenizerFast.from_pretrained(vocab_path)
        else:
            # Load pretrained tokenizer
            try:
                from transformers import AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(
                    pretrained_tokenizer,
                    trust_remote_code=True,
                )
            except Exception:
                # Fallback: use basic Llama tokenizer
                from transformers import LlamaTokenizerFast
                self._tokenizer = LlamaTokenizerFast.from_pretrained(
                    "meta-llama/Llama-3.2-3B",
                    trust_remote_code=True,
                )

        # Add special tokens
        self._tokenizer.add_special_tokens(self.special_tokens)

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
        truncation: bool = True,
        max_length: int = 16384,
    ) -> List[int]:
        """Encode text to token IDs."""
        if add_bos:
            text = self.BOS_TOKEN + " " + text
        if add_eos:
            text = text + " " + self.EOS_TOKEN

        encoded = self._tokenizer.encode(
            text,
            truncation=truncation,
            max_length=max_length,
        )
        return encoded

    def decode(
        self,
        token_ids: Union[List[int], "torch.Tensor"],
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode token IDs to text."""
        if hasattr(token_ids, 'tolist'):
            token_ids = token_ids.tolist()
        return self._tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def format_prompt(
        self,
        system: str,
        user: str,
        expect_json: bool = False,
    ) -> str:
        """
        Format a prompt for Buddhi Transformer.

        Args:
            system: System prompt
            user: User prompt
            expect_json: Add JSON mode token

        Returns:
            Formatted prompt string
        """
        prompt = f"{self.SYSTEM_TOKEN}{system}{self.EOS_TOKEN}\n"
        prompt += f"{self.USER_TOKEN}{user}{self.EOS_TOKEN}\n"
        prompt += f"{self.ASSISTANT_TOKEN}"

        if expect_json:
            prompt += f"{self.JSON_TOKEN}"

        return prompt

    def format_agent_prompt(
        self,
        system: str,
        user: str,
        agent_name: str,
        agent_persona: dict,
        expect_json: bool = False,
    ) -> str:
        """
        Format a prompt with agent persona.

        Args:
            system: System prompt
            user: User prompt
            agent_name: Name of the agent
            agent_persona: Dict with agent traits
            expect_json: Add JSON mode token

        Returns:
            Formatted prompt string
        """
        # Inject persona into system prompt
        persona_str = (
            f"You are {agent_name}, a {agent_persona.get('profession', 'person')} "
            f"from {agent_persona.get('culture', 'unknown')} with {agent_persona.get('emotion_bias', 'neutral')} outlook. "
            f"Political lean: {agent_persona.get('political_lean', 0.0):.2f}."
        )
        full_system = f"{system}\n\n{persona_str}"

        return self.format_prompt(full_system, user, expect_json)

    @property
    def bos_token_id(self) -> int:
        return self._tokenizer.bos_token_id

    @property
    def eos_token_id(self) -> int:
        return self._tokenizer.eos_token_id

    @property
    def pad_token_id(self) -> int:
        return self._tokenizer.pad_token_id

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.vocab_size

    def __call__(
        self,
        text: Union[str, List[str]],
        padding: bool = True,
        truncation: bool = True,
        max_length: int = 16384,
        return_tensors: str = "pt",
    ):
        """Tokenize text(s) and return tensors."""
        return self._tokenizer(
            text,
            padding=padding,
            truncation=truncation,
            max_length=max_length,
            return_tensors=return_tensors,
        )


# Global tokenizer cache
_tokenizer: Optional[BuddhiTokenizer] = None


def get_tokenizer(
    vocab_path: Optional[str] = None,
    pretrained_tokenizer: str = "meta-llama/Llama-3.2-3B",
) -> BuddhiTokenizer:
    """Get or create tokenizer instance."""
    global _tokenizer
    if _tokenizer is None:
        _tokenizer = BuddhiTokenizer(vocab_path, pretrained_tokenizer)
    return _tokenizer
