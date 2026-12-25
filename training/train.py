#!/usr/bin/env python3
"""
Training script for Buddhi Transformer.

Three-phase training:
1. Base pre-training on raw text data
2. Domain-specific fine-tuning
3. Instruction tuning with LoRA

Usage:
    python train.py --phase 1 --config training_config.yaml
"""

import argparse
import os
import sys
import yaml
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import (
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)
from datasets import load_from_disk, DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from buddhi_transformer.model import BuddhiTransformer
from buddhi_transformer.config import BuddhiConfig


def load_config(config_path: str) -> dict:
    """Load training configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_model(config: dict, device: torch.device = None) -> BuddhiTransformer:
    """Create and initialize model."""
    model_config = BuddhiConfig.from_dict(config["model"])
    model = BuddhiTransformer(model_config)

    # Initialize weights
    def init_weights(module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, std=model_config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, std=model_config.initializer_range)

    model.apply(init_weights)

    if device:
        model = model.to(device)

    return model


def create_trainer(
    model: torch.nn.Module,
    train_dataset,
    eval_dataset,
    training_args: TrainingArguments,
    tokenizer,
) -> Trainer:
    """Create Trainer instance."""
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM
    )

    return Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )


def train_phase1(
    model: BuddhiTransformer,
    train_dataset,
    eval_dataset,
    config: dict,
    tokenizer,
    output_dir: str = "./checkpoints/phase1",
) -> BuddhiTransformer:
    """
    Phase 1: Base pre-training.

    Trains on raw text data (seed documents, synthetic dialogues, simulation logs).
    """
    print("\n" + "=" * 60)
    print("PHASE 1: Base Pre-training")
    print("=" * 60)

    training_cfg = config["training"]["phase1"]
    hardware_cfg = config.get("hardware", {})

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=training_cfg["batch_size"],
        per_device_eval_batch_size=training_cfg["batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        warmup_ratio=training_cfg["warmup_ratio"],
        lr_scheduler_type=training_cfg.get("lr_scheduler", "cosine"),
        max_grad_norm=training_cfg.get("max_grad_norm", 1.0),
        num_train_epochs=training_cfg["epochs"],
        fp16=hardware_cfg.get("mixed_precision", "fp16") == "fp16",
        bf16=hardware_cfg.get("mixed_precision", "fp16") == "bf16",
        gradient_checkpointing=hardware_cfg.get("gradient_checkpointing", True),
        save_steps=config["checkpointing"]["save_steps"],
        eval_steps=config["checkpointing"]["evaluation_steps"],
        evaluation_strategy="steps",
        save_total_limit=config["checkpointing"]["save_total_limit"],
        logging_steps=50,
        report_to=["wandb"] if "WANDB_PROJECT" in os.environ else [],
        run_name="buddhi-2b-phase1",
        dataloader_num_workers=hardware_cfg.get("num_workers", 4),
        optim=hardware_cfg.get("optimizer", "adamw_torch"),
    )

    trainer = create_trainer(model, train_dataset, eval_dataset, training_args, tokenizer)

    print(f"Starting Phase 1 training...")
    print(f"  Train samples: {len(train_dataset):,}")
    print(f"  Eval samples: {len(eval_dataset):,}")
    print(f"  Batch size: {training_cfg['batch_size']} x {training_cfg['gradient_accumulation_steps']}")
    print(f"  Learning rate: {training_cfg['learning_rate']}")
    print(f"  Epochs: {training_cfg['epochs']}")

    trainer.train()

    # Save final model
    final_path = f"{output_dir}/final"
    trainer.save_model(final_path)
    tokenizer.save_pretrained(final_path)
    model.config.save_pretrained(final_path)

    print(f"Phase 1 complete. Model saved to {final_path}")

    return model


def train_phase2(
    model: BuddhiTransformer,
    domain_datasets: Dict[str, DatasetDict],
    config: dict,
    tokenizer,
    output_dir: str = "./checkpoints/phase2",
) -> BuddhiTransformer:
    """
    Phase 2: Domain-specific fine-tuning.

    Fine-tunes on domain-specific data (finance, sports, politics, etc.).
    """
    print("\n" + "=" * 60)
    print("PHASE 2: Domain Fine-tuning")
    print("=" * 60)

    training_cfg = config["training"]["phase2"]
    hardware_cfg = config.get("hardware", {})

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=training_cfg["batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        warmup_ratio=training_cfg["warmup_ratio"],
        num_train_epochs=training_cfg["epochs"],
        fp16=hardware_cfg.get("mixed_precision", "fp16") == "fp16",
        bf16=hardware_cfg.get("mixed_precision", "fp16") == "bf16",
        gradient_checkpointing=hardware_cfg.get("gradient_checkpointing", True),
        save_steps=500,
        eval_steps=200,
        evaluation_strategy="steps",
        save_total_limit=3,
        logging_steps=50,
        report_to=["wandb"] if "WANDB_PROJECT" in os.environ else [],
        dataloader_num_workers=hardware_cfg.get("num_workers", 4),
    )

    for domain, dataset in domain_datasets.items():
        print(f"\n{'=' * 40}")
        print(f"Training on domain: {domain.upper()}")
        print(f"{'=' * 40}")

        train_data = dataset["train"]
        eval_data = dataset.get("test", None)

        trainer = create_trainer(model, train_data, eval_data, training_args, tokenizer)

        trainer.train()

        # Save domain-specific checkpoint
        domain_path = f"{output_dir}/{domain}"
        trainer.save_model(domain_path)
        tokenizer.save_pretrained(domain_path)

        print(f"Domain {domain} complete. Saved to {domain_path}")

    # Save merged model
    merged_path = f"{output_dir}/merged"
    model.save_pretrained(merged_path)
    tokenizer.save_pretrained(merged_path)

    print(f"\nPhase 2 complete. Merged model saved to {merged_path}")

    return model


def train_phase3_lora(
    model: BuddhiTransformer,
    instruction_dataset,
    config: dict,
    tokenizer,
    output_dir: str = "./checkpoints/phase3",
) -> BuddhiTransformer:
    """
    Phase 3: Instruction tuning with LoRA.

    Uses Low-Rank Adaptation for efficient fine-tuning on instruction data.
    """
    print("\n" + "=" * 60)
    print("PHASE 3: Instruction Tuning (LoRA)")
    print("=" * 60)

    training_cfg = config["training"]["phase3"]
    hardware_cfg = config.get("hardware", {})
    lora_cfg = config.get("lora", {})

    # LoRA configuration
    lora_config = LoraConfig(
        r=lora_cfg.get("r", 64),
        lora_alpha=lora_cfg.get("alpha", 128),
        target_modules=lora_cfg.get("target_modules", [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ]),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        bias="none",
        task_type="CAUSAL_LM",
    )

    # Prepare model for LoRA
    model = prepare_model_for_kbit_training(model) if hardware_cfg.get("quantization") else model
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=training_cfg["batch_size"],
        gradient_accumulation_steps=training_cfg["gradient_accumulation_steps"],
        learning_rate=training_cfg["learning_rate"],
        weight_decay=training_cfg["weight_decay"],
        warmup_ratio=training_cfg["warmup_ratio"],
        num_train_epochs=training_cfg["epochs"],
        fp16=hardware_cfg.get("mixed_precision", "fp16") == "fp16",
        bf16=hardware_cfg.get("mixed_precision", "fp16") == "bf16",
        gradient_checkpointing=hardware_cfg.get("gradient_checkpointing", True),
        save_steps=200,
        eval_steps=100,
        evaluation_strategy="steps" if len(instruction_dataset) > 1000 else "no",
        save_total_limit=2,
        logging_steps=25,
        report_to=["wandb"] if "WANDB_PROJECT" in os.environ else [],
        run_name="buddhi-2b-phase3-lora",
        dataloader_num_workers=hardware_cfg.get("num_workers", 4),
    )

    # Split for evaluation if needed
    if len(instruction_dataset) > 1000:
        train_test_split = instruction_dataset.train_test_split(test_size=0.1, seed=42)
        train_data = train_test_split["train"]
        eval_data = train_test_split["test"]
    else:
        train_data = instruction_dataset
        eval_data = None

    trainer = create_trainer(model, train_data, eval_data, training_args, tokenizer)

    print(f"Starting Phase 3 training with LoRA...")
    print(f"  Train samples: {len(train_data):,}")
    print(f"  Learning rate: {training_cfg['learning_rate']}")
    print(f"  LoRA rank: {lora_config.r}")
    print(f"  Target modules: {len(lora_config.target_modules)}")

    trainer.train()

    # Save LoRA weights
    final_path = f"{output_dir}/final"
    model.save_pretrained(final_path)
    tokenizer.save_pretrained(final_path)

    print(f"Phase 3 complete. LoRA weights saved to {final_path}")

    # Optionally merge LoRA into base model
    if config.get("merge_lora", True):
        print("Merging LoRA weights into base model...")
        merged_model = model.merge_and_unload()
        merged_path = f"{output_dir}/merged"
        merged_model.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)
        print(f"Merged model saved to {merged_path}")
        return merged_model

    return model


def main():
    parser = argparse.ArgumentParser(description="Train Buddhi Transformer")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3], required=True, help="Training phase")
    parser.add_argument("--config", type=str, default="training_config.yaml", help="Config file")
    parser.add_argument("--data", type=str, default="data/processed", help="Data directory")
    parser.add_argument("--output", type=str, default="./checkpoints", help="Output directory")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--local_rank", type=int, default=-1, help="For distributed training")
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        config.get("tokenizer", "meta-llama/Llama-3.2-3B"),
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.add_special_tokens({
        "additional_special_tokens": [
            "<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|json|>",
        ]
    })

    # Create or load model
    if args.resume:
        print(f"Resuming from {args.resume}")
        model = BuddhiTransformer.from_pretrained(args.resume, device=device)
    else:
        print("Creating new model...")
        model = create_model(config, device)

    # Run specified phase
    if args.phase == 1:
        # Load pre-training data
        train_data = load_from_disk(f"{args.data}/buddhi_train/train")
        eval_data = load_from_disk(f"{args.data}/buddhi_train/test")

        model = train_phase1(
            model, train_data, eval_data, config, tokenizer,
            output_dir=f"{args.output}/phase1",
        )

    elif args.phase == 2:
        # Load domain datasets
        domain_datasets = {}
        for domain in ["finance", "sports", "politics", "general"]:
            domain_path = f"{args.data}/domain_{domain}"
            if os.path.exists(domain_path):
                domain_datasets[domain] = load_from_disk(domain_path)

        if not domain_datasets:
            print("No domain datasets found. Run Phase 1 first or prepare domain data.")
            sys.exit(1)

        # Optionally load Phase 1 checkpoint
        phase1_path = f"{args.output}/phase1/final"
        if os.path.exists(phase1_path):
            print(f"Loading Phase 1 checkpoint from {phase1_path}")
            model = BuddhiTransformer.from_pretrained(phase1_path, device=device)

        model = train_phase2(
            model, domain_datasets, config, tokenizer,
            output_dir=f"{args.output}/phase2",
        )

    elif args.phase == 3:
        # Load instruction data
        instruction_data = load_from_disk(f"{args.data}/buddhi_instructions")

        # Optionally load Phase 2 checkpoint
        phase2_path = f"{args.output}/phase2/merged"
        if os.path.exists(phase2_path):
            print(f"Loading Phase 2 checkpoint from {phase2_path}")
            model = BuddhiTransformer.from_pretrained(phase2_path, device=device)

        model = train_phase3_lora(
            model, instruction_data, config, tokenizer,
            output_dir=f"{args.output}/phase3",
        )

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    main()
