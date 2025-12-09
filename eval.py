import re
import torch
from transformers import BlipProcessor, BlipForQuestionAnswering
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import pandas as pd
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import accuracy_score, f1_score
from nltk.translate.bleu_score import sentence_bleu
import numpy as np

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
    def __init__(self, csv_file, processor, split="test"):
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
processor = BlipProcessor.from_pretrained("blip_vqa_rad")
model = BlipForQuestionAnswering.from_pretrained("blip_vqa_rad")

# Configurar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Dataset de validação
val_dataset = VQARadDataset("vqa_rad.csv", processor, split="test")
val_dataloader = DataLoader(
    val_dataset,
    batch_size=8,
    shuffle=False,
    collate_fn=custom_collate_fn
)

# Função de avaliação
def evaluate_model(model, dataloader, processor, device):
    model.eval()
    all_preds = []
    all_labels = []
    bleu_scores = []

    if len(dataloader) == 0:
        raise ValueError("O dataloader de validação está vazio.")

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            true_answers = batch["answer"]

            try:
                outputs = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    pixel_values=pixel_values,
                    max_length=32,
                    num_beams=1
                )
                pred_answers = [processor.decode(pred_id, skip_special_tokens=True).strip().capitalize() for pred_id in outputs]

                if i < 2:
                    for true, pred in zip(true_answers, pred_answers):
                        print(f"Esperado: '{true}', Previsto: '{pred}'")

                all_preds.extend(pred_answers)
                all_labels.extend(true_answers)

                for pred, true in zip(pred_answers, true_answers):
                    if len(true.split()) > 1:
                        bleu = sentence_bleu([true.split()], pred.split())
                        bleu_scores.append(bleu)
            except Exception as e:
                print(f"Erro no batch {i}: {str(e)}")
                continue

    print(f"Total de previsões: {len(all_preds)}, Total de rótulos: {len(all_labels)}")
    print("Amostras finais:", [(p, l) for p, l in zip(all_preds[-5:], all_labels[-5:])])

    binary_preds = [p for p, l in zip(all_preds, all_labels) if l.lower() in ["yes", "no"]]
    binary_labels = [l for l in all_labels if l.lower() in ["yes", "no"]]
    binary_accuracy = accuracy_score(binary_labels, binary_preds) if binary_labels else 0
    binary_f1 = f1_score(binary_labels, binary_preds, average="weighted", labels=["Yes", "No"]) if binary_labels else 0
    binary_em = np.mean([1 if p == l else 0 for p, l in zip(binary_preds, binary_labels)]) if binary_labels else 0

    desc_em = np.mean([1 if p == l else 0 for p, l in zip(all_preds, all_labels) if l.lower() not in ["yes", "no"]]) if any(l.lower() not in ["yes", "no"] for l in all_labels) else 0
    avg_bleu = np.mean(bleu_scores) if bleu_scores else 0

    return {
        "Binary Accuracy": binary_accuracy,
        "Binary F1-Score": binary_f1,
        "Binary Exact Match": binary_em,
        "Descriptive Exact Match": desc_em,
        "Descriptive BLEU Score": avg_bleu
    }

# Executar avaliação
metrics = evaluate_model(model, val_dataloader, processor, device)
print("Resultados da Avaliação:")
for metric, value in metrics.items():
    print(f"{metric}: {value:.4f}")
