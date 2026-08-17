from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch
from torch.utils.data import Dataset

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "aspect_sentiment_data.csv"
MODEL_DIR = BASE_DIR / "models" / "absa_model"

# Load dataset
df = pd.read_csv(DATA_PATH)
df['label'] = df['sentiment'].map({"Positive": 2, "Neutral": 1, "Negative": 0})

# Custom Dataset
class ABSDataset(Dataset):
    def __init__(self, texts, aspects, labels, tokenizer, max_length=128):
        self.texts = texts
        self.aspects = aspects
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        aspect = str(self.aspects[idx])
        label = self.labels[idx]
        encoded = self.tokenizer(
            text, aspect, 
            padding='max_length', 
            truncation=True, 
            max_length=self.max_length, 
            return_tensors='pt'
        )
        return {
            'input_ids': encoded['input_ids'].flatten(),
            'attention_mask': encoded['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

# Load tokenizer and model
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=3)

# Prepare data
texts = df['text'].values
aspects = df['aspect'].values
labels = df['label'].values
train_texts, val_texts, train_aspects, val_aspects, train_labels, val_labels = train_test_split(
    texts, aspects, labels, test_size=0.2, random_state=42
)

train_dataset = ABSDataset(train_texts, train_aspects, train_labels, tokenizer)
val_dataset = ABSDataset(val_texts, val_aspects, val_labels, tokenizer)

# Training arguments
output_dir = BASE_DIR / "results"
logging_dir = BASE_DIR / "logs"

training_args = TrainingArguments(
    output_dir=str(output_dir),
    num_train_epochs=5,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    learning_rate=2e-5,
    warmup_steps=10,
    weight_decay=0.01,
    logging_dir=str(logging_dir),
    logging_steps=5,
    report_to="none"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset
)

if __name__ == "__main__":
    # Train the model
    trainer.train()

    # Save the model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(MODEL_DIR))
    tokenizer.save_pretrained(str(MODEL_DIR))
    print(f"Model saved successfully to {MODEL_DIR}")
