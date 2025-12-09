from transformers import BlipProcessor, BlipForQuestionAnswering
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import numpy as np

# Dataset personalizado (mantido para contexto)
class PneumoniaMNISTVQADataset(Dataset):
    def __init__(self, csv_file, processor, split="train"):
        full_data = pd.read_csv(csv_file)
        if split == "train":
            self.data = full_data[full_data["image_path"].str.contains("train")]
        else:  # validação
            self.data = full_data[full_data["image_path"].str.contains("val")]
        self.processor = processor

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        image_path = self.data.iloc[idx]["image_path"]
        question = self.data.iloc[idx]["question"]
        answer = self.data.iloc[idx]["answer"]

        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        inputs = self.processor(images=image, text=question, return_tensors="pt", padding=True)
        labels = self.processor.tokenizer(answer, return_tensors="pt", padding=True)["input_ids"]
        
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": labels.squeeze(0),
            "answer": answer
        }

# Função de avaliação revisada
def evaluate_model(model, dataloader, processor, device):
    model.eval()
    all_preds = []
    all_labels = []

    if len(dataloader) == 0:
        raise ValueError("O dataloader de validação está vazio.")

    with torch.no_grad():
        for i, batch in enumerate(dataloader):
            input_ids = batch["input_ids"].to(device)
            pixel_values = batch["pixel_values"].to(device)
            true_answers = batch["answer"]

            print(f"Batch {i}: {len(true_answers)} amostras")

            # Gerar previsões
            outputs = model.generate(
                input_ids=input_ids,
                pixel_values=pixel_values,
                max_length=10,  # Limitar para respostas curtas como "Yes"/"No"
                num_beams=1,
                return_dict_in_generate=True
            )
            pred_ids = outputs.sequences
            pred_answers = [processor.decode(pred_id, skip_special_tokens=True).strip() for pred_id in pred_ids]

            # Normalizar respostas para evitar problemas de formatação
            pred_answers = [p.capitalize() for p in pred_answers]  # "yes" -> "Yes", "no" -> "No"

            # Debug: Comparar previsões e rótulos
            if i < 100:  # Mostrar os 2 primeiros batches
                for true, pred in zip(true_answers, pred_answers):
                    print(f"Esperado: '{true}', Previsto: '{pred}'")

            all_preds.extend(pred_answers)
            all_labels.extend(true_answers)

    print(f"Total de previsões: {len(all_preds)}, Total de rótulos: {len(all_labels)}")
    # Mostrar algumas amostras finais
    print("Amostras finais:")
    for i in range(min(5, len(all_preds))):
        print(f"Pred: '{all_preds[i]}', Label: '{all_labels[i]}'")

    # Calcular métricas
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted", labels=["Yes", "No"])
    exact_match = np.mean([1 if p == l else 0 for p, l in zip(all_preds, all_labels)])

    return {
        "Accuracy": accuracy,
        "F1-Score": f1,
        "Exact Match": exact_match
    }

# Configuração e execução
def main():
    processor = BlipProcessor.from_pretrained("blip_vqa_pneumonia_mnist", use_fast=True)
    model = BlipForQuestionAnswering.from_pretrained("blip_vqa_pneumonia_mnist")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    val_dataset = PneumoniaMNISTVQADataset("vqa_pneumonia_mnist.csv", processor, split="val")
    print(f"Tamanho do dataset de validação: {len(val_dataset)}")
    val_dataloader = DataLoader(val_dataset, batch_size=8, shuffle=False)

    try:
        metrics = evaluate_model(model, val_dataloader, processor, device)
        print("Resultados da Avaliação:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")
    except Exception as e:
        print(f"Erro durante a avaliação: {str(e)}")

if __name__ == "__main__":
    # !pip install medmnist transformers torch torchvision pandas Pillow scikit-learn
    main()
