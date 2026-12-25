#!/usr/bin/env python3
"""
Data preparation script for Buddhi Transformer.

Prepares training data from:
1. Seed documents (news, articles, domain texts)
2. Simulation logs (agent interactions)
3. Synthetic dialogues
4. Instruction tuning data

Usage:
    python prepare_data.py --seeds data/seeds --logs data/logs --output data/processed
"""

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List
from datasets import Dataset, DatasetDict


def load_seed_documents(seeds_dir: str) -> List[Dict]:
    """Load seed documents for pre-training."""
    samples = []
    seeds_path = Path(seeds_dir)

    if not seeds_path.exists():
        print(f"Warning: Seeds directory {seeds_dir} does not exist")
        return samples

    # Load text files
    for doc_file in seeds_path.glob("*.txt"):
        with open(doc_file, "r", encoding="utf-8") as f:
            content = f.read().strip()

        if len(content) < 100:  # Skip very short files
            continue

        # Format as completion task
        sample = {
            "text": (
                f"<|system|>You are analyzing a document.<|end|>\n"
                f"<|user|>Summarize and analyze this content:<|end|>\n"
                f"<|assistant|>{content}<|end|>"
            ),
            "source": "seed_document",
            "domain": "general",
        }
        samples.append(sample)

    # Load JSON files (structured data)
    for json_file in seeds_path.glob("*.json"):
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            for item in data:
                if isinstance(item, dict) and "content" in item:
                    sample = {
                        "text": (
                            f"<|system|>You are analyzing structured data.<|end|>\n"
                            f"<|user|>Explain this data:<|end|>\n"
                            f"<|assistant|>{json.dumps(item, ensure_ascii=False)}<|end|>"
                        ),
                        "source": "seed_document",
                        "domain": item.get("domain", "general"),
                    }
                    samples.append(sample)

    print(f"Loaded {len(samples)} seed documents")
    return samples


def load_simulation_logs(logs_dir: str) -> List[Dict]:
    """Load simulation logs for agent interaction training."""
    samples = []
    logs_path = Path(logs_dir)

    if not logs_path.exists():
        print(f"Warning: Logs directory {logs_dir} does not exist")
        return samples

    for log_file in logs_path.glob("*.json"):
        with open(log_file, "r", encoding="utf-8") as f:
            log_data = json.load(f)

        simulation_id = log_data.get("simulation_id", "unknown")
        domain = log_data.get("domain", "general")
        topic = log_data.get("topic", "general discussion")

        # Process influence log (agent interactions)
        influence_log = log_data.get("influence_log", [])

        for entry in influence_log:
            agent_name = entry.get("agent_name", "Agent")
            action = entry.get("action", "ignore")
            content = entry.get("content", "")
            reasoning = entry.get("reasoning", "No reasoning provided.")
            round_num = entry.get("round", 0)

            # Skip empty interactions
            if action == "ignore" and not content:
                continue

            # Format as agent reasoning
            response_data = {
                "action": action,
                "content": content,
                "reasoning": reasoning,
            }

            sample = {
                "text": (
                    f"<|system|>You are {agent_name} in a social simulation about {topic}.<|end|>\n"
                    f"<|user|>Round {round_num}: What is your response?<|end|>\n"
                    f"<|assistant|>{json.dumps(response_data, ensure_ascii=False)}<|end|>"
                ),
                "source": "simulation_log",
                "domain": domain,
                "metadata": {
                    "simulation_id": simulation_id,
                    "round": round_num,
                },
            }
            samples.append(sample)

    print(f"Loaded {len(samples)} simulation log entries")
    return samples


def generate_synthetic_dialogues(num_samples: int = 50000) -> List[Dict]:
    """Generate synthetic agent dialogues for diversity."""
    random.seed(42)

    professions = [
        "teacher", "engineer", "doctor", "student", "artist",
        "lawyer", "journalist", "scientist", "business owner",
        "farmer", "software developer", "nurse", "accountant",
        "chef", "architect", "consultant", "researcher",
    ]

    cultures = [
        "Tamil Nadu", "Maharashtra", "Delhi", "Bengal",
        "Punjab", "Telangana", "Kerala", "Gujarat",
    ]

    emotions = ["anxious", "optimistic", "skeptical", "neutral", "contrarian"]

    topics = [
        "cricket match results",
        "stock market trends",
        "election polling",
        "climate policy",
        "technology adoption",
        "healthcare reform",
        "education policy",
        "economic development",
        "sports leagues",
        "startup ecosystem",
        "real estate market",
        "cryptocurrency",
    ]

    action_types = ["post", "repost", "reply", "ignore"]

    samples = []
    for i in range(num_samples):
        profession = random.choice(professions)
        culture = random.choice(cultures)
        emotion = random.choice(emotions)
        topic = random.choice(topics)
        lean = round(random.uniform(-1.0, 1.0), 2)
        age = random.randint(18, 70)

        lean_label = "progressive" if lean < -0.3 else ("conservative" if lean > 0.3 else "moderate")
        action = random.choice(action_types)

        # Generate varied response templates
        templates = [
            f"As a {profession} from {culture}, I believe {topic} is important because...",
            f"From my perspective as a {profession}, {topic} affects us by...",
            f"Living in {culture}, I've seen how {topic} impacts our community...",
            f"Being {age} years old and working as a {profession}, my view on {topic} is...",
        ]

        template = random.choice(templates)
        response = f"{template} (lean: {lean_label}, emotion: {emotion})"

        response_data = {
            "action": action,
            "content": response,
            "confidence": round(random.uniform(0.3, 0.95), 2),
        }

        sample = {
            "text": (
                f"<|system|>You are a {profession} from {culture} with {emotion} outlook. "
                f"Political lean: {lean_label}. Age: {age}.<|end|>\n"
                f"<|user|>What are your thoughts on {topic}?<|end|>\n"
                f"<|assistant|>{json.dumps(response_data)}<|end|>"
            ),
            "source": "synthetic",
            "domain": random.choice(["finance", "sports", "politics", "general"]),
        }
        samples.append(sample)

    print(f"Generated {num_samples} synthetic dialogues")
    return samples


def create_instruction_data(base_samples: List[Dict], num_samples: int = 10000) -> List[Dict]:
    """Create instruction-tuning formatted samples."""
    random.seed(42)

    instructions = [
        "Analyze this agent's reasoning pattern.",
        "Predict how this agent would respond.",
        "Summarize the influence chain.",
        "Identify the dominant narrative.",
        "Extract key entities and relationships.",
        "Classify the agent's emotional state.",
        "Determine the political leaning from this response.",
        "Explain the cultural factors influencing this decision.",
        "Generate a counter-argument to this position.",
        "Cluster similar viewpoints together.",
    ]

    samples = []
    for i in range(min(num_samples, len(base_samples))):
        sample = base_samples[i % len(base_samples)]
        instruction = random.choice(instructions)

        # Extract content from original sample
        if "<|assistant|>" in sample["text"]:
            parts = sample["text"].split("<|assistant|>")
            input_text = parts[0].replace("<|system|>", "").replace("<|end|>", "").strip()
            output_text = parts[1].strip() if len(parts) > 1 else "No response."
        else:
            input_text = sample["text"][:500]
            output_text = "Analysis based on the input."

        formatted = {
            "text": (
                f"<|system|>Follow the instructions carefully.<|end|>\n"
                f"<|instruction|>{instruction}<|end|>\n"
                f"<|input|>{input_text}<|end|>\n"
                f"<|output|>{output_text}<|end|>"
            ),
            "source": "instruction",
            "domain": sample.get("domain", "general"),
        }
        samples.append(formatted)

    print(f"Created {len(samples)} instruction tuning samples")
    return samples


def prepare_domain_specific_data(
    simulation_logs: List[Dict],
    output_dir: str,
) -> Dict[str, Dataset]:
    """Split data by domain for fine-tuning."""
    domain_data = {}

    for domain in ["finance", "sports", "politics", "general", "healthcare", "technology"]:
        domain_samples = [s for s in simulation_logs if s.get("domain") == domain]

        if len(domain_samples) < 100:
            # Augment with synthetic data
            synthetic = generate_synthetic_dialogues(num_samples=500)
            for s in synthetic:
                s["domain"] = domain
            domain_samples.extend(synthetic)

        if domain_samples:
            dataset = Dataset.from_list(domain_samples)
            domain_data[domain] = dataset

    return domain_data


def main():
    parser = argparse.ArgumentParser(description="Prepare Buddhi training data")
    parser.add_argument("--seeds", type=str, default="data/seeds", help="Seed documents directory")
    parser.add_argument("--logs", type=str, default="data/simulation_logs", help="Simulation logs directory")
    parser.add_argument("--output", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--synthetic", type=int, default=50000, help="Number of synthetic dialogues")
    parser.add_argument("--instructions", type=int, default=10000, help="Number of instruction samples")
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output, exist_ok=True)

    print("=" * 60)
    print("Buddhi Training Data Preparation")
    print("=" * 60)

    # Load data
    seed_docs = load_seed_documents(args.seeds)
    sim_logs = load_simulation_logs(args.logs)
    synthetic = generate_synthetic_dialogues(args.synthetic)

    # Combine all pre-training data
    all_pretrain = seed_docs + sim_logs + synthetic
    print(f"\nTotal pre-training samples: {len(all_pretrain)}")

    # Create instruction data
    instruction_data = create_instruction_data(all_pretrain, args.instructions)

    # Save main training dataset
    train_dataset = Dataset.from_list(all_pretrain)
    train_test_split = train_dataset.train_test_split(test_size=0.1, seed=42)

    dataset_dict = DatasetDict({
        "train": train_test_split["train"],
        "test": train_test_split["test"],
    })
    dataset_dict.save_to_disk(f"{args.output}/buddhi_train")
    print(f"Saved main training dataset to {args.output}/buddhi_train")

    # Save instruction tuning dataset
    instruction_dataset = Dataset.from_list(instruction_data)
    instruction_dataset.save_to_disk(f"{args.output}/buddhi_instructions")
    print(f"Saved instruction dataset to {args.output}/buddhi_instructions")

    # Save domain-specific datasets
    domain_datasets = prepare_domain_specific_data(sim_logs + synthetic, args.output)
    for domain, dataset in domain_datasets.items():
        split = dataset.train_test_split(test_size=0.1, seed=42)
        domain_dict = DatasetDict({
            "train": split["train"],
            "test": split["test"],
        })
        domain_dict.save_to_disk(f"{args.output}/domain_{domain}")
        print(f"Saved domain dataset: {domain} ({len(dataset)} samples)")

    # Print statistics
    print("\n" + "=" * 60)
    print("Dataset Statistics")
    print("=" * 60)
    print(f"Seed documents: {len(seed_docs)}")
    print(f"Simulation logs: {len(sim_logs)}")
    print(f"Synthetic dialogues: {len(synthetic)}")
    print(f"Instruction samples: {len(instruction_data)}")
    print(f"Total pre-training: {len(all_pretrain)}")
    print(f"\nOutput directory: {args.output}")


if __name__ == "__main__":
    main()
