import re
import torch
from transformers import BlipProcessor, BlipForQuestionAnswering
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from torch.nn.utils.rnn import pad_sequence

# Função para limpar texto
def clean_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r'[^\w\s.,?!-]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if text else "unknown"

# Função para limitar tokens
def clamp_tokens(tensor, max_idx):
    return torch.clamp(tensor, min=0, max=max_idx - 1)

# Dataset personalizado
class VQARadDataset(Dataset):
    def __init__(self, csv_file, processor, split="train"):
        self.data = pd.read_csv(csv_file)
        self.data = self.data[self.data["split"] == split].reset_index(drop=True)
        self.processor = processor
        self.vocab_size = processor.tokenizer.vocab_size
        print(f"Vocabulário do tokenizer: {self.vocab_size}")
        print(f"Amostras ({split}): {len(self.data)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx]["image_path"]
        question = clean_text(self.data.iloc[idx]["question"])
        answer = clean_text(self.data.iloc[idx]["answer"])

        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Amostra {idx} ignorada: erro ao abrir imagem {image_path}: {str(e)}")
            return None

        try:
            inputs = self.processor(
                images=image,
                text=question,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128,
                return_attention_mask=True
            )
            labels = self.processor.tokenizer(
                answer,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=32,
                return_attention_mask=True
            )
            input_ids = inputs["input_ids"].squeeze(0)
            attention_mask = inputs["attention_mask"].squeeze(0)
            label_ids = labels["input_ids"].squeeze(0)
            label_attention_mask = labels["attention_mask"].squeeze(0)

            # Limitar tokens
            input_ids = clamp_tokens(input_ids, self.vocab_size)
            label_ids = clamp_tokens(label_ids, self.vocab_size)

            # Verificar após clamp
            if input_ids.max().item() >= self.vocab_size or label_ids.max().item() >= self.vocab_size:
                print(f"Amostra {idx} ignorada: tokens inválidos após clamp (Q: {question}, A: {answer})")
                return None

        except Exception as e:
            print(f"Amostra {idx} ignorada: erro na tokenização (Q: {question}, A: {answer}): {str(e)}")
            # Fallback: usar pergunta e resposta genéricas
            try:
                inputs = self.processor(
                    images=image,
                    text="Is this normal?",
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128,
                    return_attention_mask=True
                )
                labels = self.processor.tokenizer(
                    "Yes",
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=32,
                    return_attention_mask=True
                )
                input_ids = inputs["input_ids"].squeeze(0)
                attention_mask = inputs["attention_mask"].squeeze(0)
                label_ids = labels["input_ids"].squeeze(0)
                label_attention_mask = labels["attention_mask"].squeeze(0)
            except Exception as e:
                print(f"Amostra {idx} ignorada mesmo com fallback: {str(e)}")
                return None

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": label_ids,
            "label_attention_mask": label_attention_mask,
            "answer": answer
        }

# Função de collate personalizada
def custom_collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if not batch:
        raise ValueError("Batch vazio após filtragem")

    input_ids = pad_sequence([item["input_ids"] for item in batch], batch_first=True, padding_value=0)
    attention_mask = pad_sequence([item["attention_mask"] for item in batch], batch_first=True, padding_value=0)
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    labels = pad_sequence([item["labels"] for item in batch], batch_first=True, padding_value=-100)
    label_attention_mask = pad_sequence([item["label_attention_mask"] for item in batch], batch_first=True, padding_value=0)
    answers = [item["answer"] for item in batch]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "labels": labels,
        "label_attention_mask": label_attention_mask,
        "answer": answers
    }

# Carregar modelo e processador
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

# Preparar dataset
train_dataset = VQARadDataset("vqa_rad.csv", processor, split="train")
train_dataloader = DataLoader(
    train_dataset,
    batch_size=1,
    shuffle=True,
    collate_fn=custom_collate_fn
)

# Configurar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Otimizador
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
accumulation_steps = 4

# Treinamento
model.train()
for epoch in range(20):
    total_loss = 0
    batch_count = 0
    optimizer.zero_grad()
    for batch_idx, batch in enumerate(train_dataloader):
        try:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=pixel_values,
                labels=labels
            )
            loss = outputs.loss
            loss = loss / accumulation_steps
            total_loss += loss.item() * accumulation_steps
            loss.backward()

            if (batch_idx + 1) % accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()

            batch_count += 1
        except Exception as e:
            print(f"Erro no batch {batch_idx}: {str(e)}")
            continue

    if batch_count > 0:
        print(f"Época {epoch + 1}, Loss média: {total_loss / batch_count:.4f}, Batches processados: {batch_count}/{len(train_dataloader)}")
    else:
        print(f"Época {epoch + 1}: Nenhum batch válido processado")

# Salvar modelo
model.save_pretrained("blip_vqa_rad")
processor.save_pretrained("blip_vqa_rad")

