"""Dataset utilities for Buddhi Transformer training."""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass

from torch.utils.data import Dataset, DataLoader
from transformers import PreTrainedTokenizer


@dataclass
class TrainingSample:
    """A single training sample."""
    text: str
    source: str
    domain: str
    metadata: Optional[Dict] = None


class BuddhiDataset(Dataset):
    """
    Dataset for Buddhi Transformer training.

    Supports multiple data sources:
    - Seed documents (news, articles)
    - Simulation logs (agent interactions)
    - Synthetic dialogues
    - Instruction tuning data
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: PreTrainedTokenizer,
        max_length: int = 16384,
        sources: Optional[List[str]] = None,
        domains: Optional[List[str]] = None,
    ):
        """
        Args:
            data_path: Path to data directory or file
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            sources: Filter by data sources (seed_document, simulation_log, synthetic)
            domains: Filter by domains (finance, sports, politics, etc.)
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.sources = sources
        self.domains = domains

        # Load samples
        self.samples = self._load_samples(data_path)

    def _load_samples(self, data_path: str) -> List[TrainingSample]:
        """Load samples from data path."""
        samples = []
        data_path = Path(data_path)

        if data_path.is_file():
            # Single file
            if data_path.suffix == '.jsonl':
                samples = self._load_jsonl(data_path)
            elif data_path.suffix == '.json':
                samples = self._load_json(data_path)
        elif data_path.is_dir():
            # Directory of files
            for file in data_path.glob("*.jsonl"):
                samples.extend(self._load_jsonl(file))
            for file in data_path.glob("*.json"):
                samples.extend(self._load_json(file))

        # Filter by sources
        if self.sources:
            samples = [s for s in samples if s.source in self.sources]

        # Filter by domains
        if self.domains:
            samples = [s for s in samples if s.domain in self.domains]

        return samples

    def _load_jsonl(self, path: Path) -> List[TrainingSample]:
        """Load samples from JSONL file."""
        samples = []
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data = json.loads(line)
                    samples.append(TrainingSample(
                        text=data.get('text', ''),
                        source=data.get('source', 'unknown'),
                        domain=data.get('domain', 'general'),
                        metadata=data.get('metadata'),
                    ))
                except json.JSONDecodeError:
                    continue
        return samples

    def _load_json(self, path: Path) -> List[TrainingSample]:
        """Load samples from JSON file."""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        samples = []
        if isinstance(data, list):
            for item in data:
                samples.append(TrainingSample(
                    text=item.get('text', ''),
                    source=item.get('source', 'unknown'),
                    domain=item.get('domain', 'general'),
                    metadata=item.get('metadata'),
                ))
        elif isinstance(data, dict):
            # Arrow dataset format
            if 'text' in data:
                for i in range(len(data['text'])):
                    samples.append(TrainingSample(
                        text=data['text'][i],
                        source=data.get('source', [])[i] if 'source' in data else 'unknown',
                        domain=data.get('domain', [])[i] if 'domain' in data else 'general',
                    ))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        # Tokenize
        encoded = self.tokenizer(
            sample.text,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']

        # Labels are same as input_ids for causal LM
        labels = input_ids.copy()

        # Replace padding with -100 (ignored in loss)
        labels = [l if m != 0 else -100 for l, m in zip(labels, attention_mask)]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'source': sample.source,
            'domain': sample.domain,
        }


class AgentInteractionDataset(Dataset):
    """
    Dataset specifically for agent interaction training.

    Formats agent personas and interactions for multi-turn dialogue training.
    """

    def __init__(
        self,
        simulation_logs: List[Dict],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 8192,
        include_memory: bool = True,
    ):
        """
        Args:
            simulation_logs: List of simulation log entries
            tokenizer: Tokenizer instance
            max_length: Maximum sequence length
            include_memory: Include agent memory in prompts
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.include_memory = include_memory

        # Process logs into training samples
        self.samples = self._process_logs(simulation_logs)

    def _process_logs(self, logs: List[Dict]) -> List[Dict]:
        """Process simulation logs into training format."""
        samples = []

        for log in logs:
            agent = log.get('agent', {})
            action = log.get('action', {})

            # Format as dialogue
            world_state = log.get('world_state', 'No context.')
            memory = log.get('memory', [])

            system_prompt = (
                "You are an agent in a social simulation. "
                "Based on your persona and the current situation, decide what action to take."
            )

            user_prompt = (
                f"Agent Profile:\n"
                f"- Name: {agent.get('name', 'Unknown')}\n"
                f"- Age: {agent.get('age', 30)}\n"
                f"- Profession: {agent.get('profession', 'Unknown')}\n"
                f"- Political Lean: {agent.get('political_lean', 0.0)}\n"
                f"- Emotion Bias: {agent.get('emotion_bias', 'neutral')}\n"
                f"- Culture: {agent.get('culture', 'Unknown')}\n\n"
                f"World State:\n{world_state}\n\n"
            )

            if self.include_memory and memory:
                memory_str = "\n".join([f"- {m}" for m in memory[-5:]])
                user_prompt += f"Your Recent Memory:\n{memory_str}\n\n"

            user_prompt += "What action do you take? Respond in JSON format."

            # Format response
            response = json.dumps({
                "action": action.get('action', 'ignore'),
                "content": action.get('content', ''),
                "confidence": action.get('confidence', 0.5),
                "reasoning": action.get('reasoning', ''),
            })

            # Format full conversation
            formatted = (
                f"<|system|>{system_prompt}<|end|>\n"
                f"<|user|>{user_prompt}<|end|>\n"
                f"<|assistant|>{response}<|end|>"
            )

            samples.append({
                'text': formatted,
                'agent_id': agent.get('id', ''),
                'round': log.get('round', 0),
            })

        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        sample = self.samples[idx]

        encoded = self.tokenizer(
            sample['text'],
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        labels = input_ids.copy()
        labels = [l if m != 0 else -100 for l, m in zip(labels, attention_mask)]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


class InstructionTuningDataset(Dataset):
    """
    Dataset for instruction tuning.

    Formats tasks as instruction-input-output triplets.
    """

    def __init__(
        self,
        instructions: List[Dict],
        tokenizer: PreTrainedTokenizer,
        max_length: int = 4096,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instructions = instructions

    def __len__(self) -> int:
        return len(self.instructions)

    def __getitem__(self, idx: int) -> Dict:
        item = self.instructions[idx]

        instruction = item.get('instruction', '')
        input_text = item.get('input', '')
        output_text = item.get('output', '')

        # Format
        if input_text:
            formatted = (
                f"<|system|>Follow the instructions.<|end|>\n"
                f"<|instruction|>{instruction}<|end|>\n"
                f"<|input|>{input_text}<|end|>\n"
                f"<|output|>{output_text}<|end|>"
            )
        else:
            formatted = (
                f"<|system|>Follow the instructions.<|end|>\n"
                f"<|instruction|>{instruction}<|end|>\n"
                f"<|output|>{output_text}<|end|>"
            )

        encoded = self.tokenizer(
            formatted,
            truncation=True,
            max_length=self.max_length,
            padding=False,
            return_tensors=None,
        )

        input_ids = encoded['input_ids']
        attention_mask = encoded['attention_mask']
        labels = input_ids.copy()
        labels = [l if m != 0 else -100 for l, m in zip(labels, attention_mask)]

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    pin_memory: bool = True,
) -> DataLoader:
    """Create DataLoader for dataset."""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        pin_memory=pin_memory,
        collate_fn=default_collate_fn,
    )


def default_collate_fn(batch: List[Dict]) -> Dict:
    """Collate function for batching samples."""
    import torch

    max_len = max(len(item['input_ids']) for item in batch)

    input_ids = []
    attention_mask = []
    labels = []

    for item in batch:
        # Pad to max length
        pad_len = max_len - len(item['input_ids'])

        input_ids.append(
            item['input_ids'] + [0] * pad_len
        )
        attention_mask.append(
            item['attention_mask'] + [0] * pad_len
        )
        labels.append(
            item['labels'] + [-100] * pad_len
        )

    return {
        'input_ids': torch.tensor(input_ids, dtype=torch.long),
        'attention_mask': torch.tensor(attention_mask, dtype=torch.long),
        'labels': torch.tensor(labels, dtype=torch.long),
    }
