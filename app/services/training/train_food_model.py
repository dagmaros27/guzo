
import os
import torch
from datasets import load_dataset
from transformers import ViTImageProcessor, ViTForImageClassification, TrainingArguments, Trainer
from torchvision.transforms import (
    CenterCrop,
    Compose,
    Normalize,
    RandomHorizontalFlip,
    RandomResizedCrop,
    Resize,
    ToTensor,
)
from PIL import Image

def train_model():
    print("Loading dataset...")
    # Load dataset from Hugging Face
    dataset = load_dataset("Tinsae/Ethiopian-foods")
    
    # The dataset has 'image' and 'text' columns. We need to create integer labels from 'text'.
    print("Processing labels...")
    unique_labels = sorted(list(set(dataset['train']['text'])))
    label2id = {label: i for i, label in enumerate(unique_labels)}
    id2label = {i: label for i, label in enumerate(unique_labels)}
    labels = unique_labels

    print(f"Found classes: {labels}")

    def add_label_column(example):
        example['label'] = label2id[example['text']]
        return example

    dataset = dataset.map(add_label_column)


    # Load processor
    model_name_or_path = 'google/vit-base-patch16-224-in21k'
    processor = ViTImageProcessor.from_pretrained(model_name_or_path)

    # Transform functions
    normalize = Normalize(mean=processor.image_mean, std=processor.image_std)
    
    _train_transforms = Compose(
        [
            RandomResizedCrop(processor.size["height"]),
            RandomHorizontalFlip(),
            ToTensor(),
            normalize,
        ]
    )

    _val_transforms = Compose(
        [
            Resize(processor.size["height"]),
            CenterCrop(processor.size["height"]),
            ToTensor(),
            normalize,
        ]
    )

    def train_transforms(examples):
        examples['pixel_values'] = [_train_transforms(image.convert("RGB")) for image in examples['image']]
        return examples

    def val_transforms(examples):
        examples['pixel_values'] = [_val_transforms(image.convert("RGB")) for image in examples['image']]
        return examples

    # Split dataset
    splits = dataset['train'].train_test_split(test_size=0.1)
    train_ds = splits['train']
    val_ds = splits['test']

    # Apply transforms
    train_ds.set_transform(train_transforms)
    val_ds.set_transform(val_transforms)

    # Collate function
    def collate_fn(examples):
        pixel_values = torch.stack([example["pixel_values"] for example in examples])
        labels = torch.tensor([example["label"] for example in examples])
        return {"pixel_values": pixel_values, "labels": labels}

    # Load Model
    print("Loading model...")
    model = ViTForImageClassification.from_pretrained(
        model_name_or_path,
        num_labels=len(labels),
        id2label=id2label,
        label2id=label2id,
    )

    # Output directory
    # Go up from app/services/training to app, then to models
    output_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../models/food_classifier'))
    os.makedirs(os.path.dirname(output_dir), exist_ok=True)


    # Training args
    training_args = TrainingArguments(
        output_dir=output_dir + "_checkpoints",
        per_device_train_batch_size=16,
        eval_strategy="epoch",
        save_strategy="epoch",
        num_train_epochs=5,
        fp16=torch.cuda.is_available(),
        save_total_limit=2,
        remove_unused_columns=False,
        push_to_hub=False,
        report_to='none',
        load_best_model_at_end=True,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
    )

    print("Starting training...")
    trainer.train()

    print("Saving model...")
    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"Model saved to {output_dir}")

if __name__ == "__main__":
    train_model()
