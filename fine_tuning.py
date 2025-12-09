from transformers import BlipProcessor, BlipForQuestionAnswering
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torch
import pandas as pd
import gc

# Dataset personalizado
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

        # Carregar imagem e garantir RGB
        image = Image.open(image_path)
        if image.mode != "RGB":
            image = image.convert("RGB")
        
        inputs = self.processor(images=image, text=question, return_tensors="pt", padding=True)
        labels = self.processor.tokenizer(answer, return_tensors="pt", padding=True)["input_ids"]
        
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": labels.squeeze(0)
        }

# Carregar modelo e processador
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base")
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

# Preparar dataset
train_dataset = PneumoniaMNISTVQADataset("vqa_pneumonia_mnist.csv", processor, split="train")
train_dataloader = DataLoader(train_dataset, batch_size=2, shuffle=True)


# Configurar dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Otimizador
optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5)

# Treinamento
model.train()
for epoch in range(3):
    print(f"Época {epoch + 1}")
    for batch in train_dataloader:
        input_ids = batch["input_ids"].to(device)
        pixel_values = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)

        outputs = model(input_ids=input_ids, pixel_values=pixel_values, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        print(f"Loss: {loss.item()}")

# Salvar modelo
model.save_pretrained("blip_vqa_pneumonia_mnist")
processor.save_pretrained("blip_vqa_pneumonia_mnist")
