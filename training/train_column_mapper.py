"""
Training script for Q-Sense Column Mapper
Fine-tunes DistilBERT for Excel column header classification
"""
import json
import logging
from pathlib import Path

import torch
from datasets import load_from_disk
from transformers import (
    DistilBertTokenizer,
    DistilBertForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.config import (
    MODEL_PATH,
    BASE_MODEL_NAME,
    TRAINING_CONFIG,
    MAX_SEQUENCE_LENGTH
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_metrics(eval_pred):
    """Compute metrics for evaluation"""
    predictions, labels = eval_pred
    predictions = predictions.argmax(axis=-1)
    
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average='weighted', zero_division=0
    )
    acc = accuracy_score(labels, predictions)
    
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }


def tokenize_function(examples, tokenizer):
    """Tokenize text examples"""
    return tokenizer(
        examples['text'],
        padding=False,
        truncation=True,
        max_length=MAX_SEQUENCE_LENGTH
    )


def train_column_mapper(
    data_dir: str = './data/training',
    output_dir: str = None,
    num_epochs: int = None,
    batch_size: int = None,
    resume_from_checkpoint: str = None
):
    """
    Train the column mapper model
    
    Args:
        data_dir: Directory containing train/validation/test datasets
        output_dir: Directory to save the model
        num_epochs: Number of training epochs
        batch_size: Training batch size
        resume_from_checkpoint: Path to checkpoint to resume from
    """
    # Set defaults from config
    output_dir = output_dir or str(MODEL_PATH / 'qsense-column-mapper')
    num_epochs = num_epochs or TRAINING_CONFIG['epochs']
    batch_size = batch_size or TRAINING_CONFIG['batch_size']
    
    logger.info(f"Starting training with config:")
    logger.info(f"  Epochs: {num_epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Output: {output_dir}")
    
    # Load label mapping
    with open(Path(data_dir) / 'label_map.json', 'r') as f:
        label_map = json.load(f)
    
    num_labels = len(label_map)
    logger.info(f"Number of labels: {num_labels}")
    
    # Load tokenizer and model
    if resume_from_checkpoint and Path(resume_from_checkpoint).exists():
        logger.info(f"Resuming from checkpoint: {resume_from_checkpoint}")
        tokenizer = DistilBertTokenizer.from_pretrained(resume_from_checkpoint)
        model = DistilBertForSequenceClassification.from_pretrained(resume_from_checkpoint)
    else:
        logger.info(f"Loading base model: {BASE_MODEL_NAME}")
        tokenizer = DistilBertTokenizer.from_pretrained(BASE_MODEL_NAME)
        model = DistilBertForSequenceClassification.from_pretrained(
            BASE_MODEL_NAME,
            num_labels=num_labels
        )
    
    # Load datasets
    logger.info("Loading datasets...")
    train_dataset = load_from_disk(Path(data_dir) / 'train')
    val_dataset = load_from_disk(Path(data_dir) / 'validation')
    test_dataset = load_from_disk(Path(data_dir) / 'test')
    
    # Tokenize datasets
    logger.info("Tokenizing datasets...")
    train_dataset = train_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=['text']
    )
    val_dataset = val_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=['text']
    )
    test_dataset = test_dataset.map(
        lambda x: tokenize_function(x, tokenizer),
        batched=True,
        remove_columns=['text']
    )
    
    # Data collator for dynamic padding
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    
    # Training arguments optimized for CPU
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        learning_rate=TRAINING_CONFIG['learning_rate'],
        weight_decay=TRAINING_CONFIG['weight_decay'],
        warmup_steps=TRAINING_CONFIG['warmup_steps'],
        logging_dir='./logs',
        logging_steps=50,
        evaluation_strategy='epoch',
        save_strategy='epoch',
        load_best_model_at_end=True,
        metric_for_best_model='f1',
        greater_is_better=True,
        fp16=False,  # Disable fp16 for CPU
        dataloader_num_workers=2,
        remove_unused_columns=False,
        report_to=[],  # Disable wandb/tensorboard for simplicity
        save_total_limit=1  # Keep only the best checkpoint
    )
    
    # Initialize trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
    )
    
    # Train
    logger.info("Starting training...")
    trainer.train()
    
    # Evaluate on test set
    logger.info("Evaluating on test set...")
    test_results = trainer.evaluate(test_dataset)
    logger.info(f"Test results: {test_results}")
    
    # Save model
    logger.info(f"Saving model to {output_dir}")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save label map
    with open(Path(output_dir) / 'label_map.json', 'w') as f:
        json.dump(label_map, f, indent=2)
    
    logger.info("Training complete!")
    return output_dir


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Q-Sense Column Mapper')
    parser.add_argument('--data-dir', default='./data/training', help='Training data directory')
    parser.add_argument('--output-dir', default=None, help='Model output directory')
    parser.add_argument('--epochs', type=int, default=None, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=None, help='Batch size')
    parser.add_argument('--resume-from-checkpoint', default=None, help='Checkpoint to resume from')
    
    args = parser.parse_args()
    
    train_column_mapper(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        resume_from_checkpoint=args.resume_from_checkpoint
    )
