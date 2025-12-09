import medmnist
from medmnist import PneumoniaMNIST
import pandas as pd
from PIL import Image
import os

# Baixar e carregar o dataset
train_dataset = PneumoniaMNIST(split="train", download=True, size=224)  # Redimensionar para 224x224
val_dataset = PneumoniaMNIST(split="val", download=True, size=224)

# Diretório para salvar imagens
image_dir = "pneumonia_mnist_images/"
os.makedirs(image_dir, exist_ok=True)

# Gerar pares VQA
vqa_data = []
for split, dataset in [("train", train_dataset), ("val", val_dataset)]:
    for i, (img, label) in enumerate(dataset):
        # img já é um objeto PIL.Image, apenas garantir que é RGB
        if img.mode != "RGB":
            img = img.convert("RGB")
        image_path = os.path.join(image_dir, f"{split}_{i}.jpg")
        img.save(image_path)

        # Criar par pergunta-resposta
        question = "Does this image show pneumonia?"
        answer = "Yes" if label[0] == 1 else "No"
        vqa_data.append({"image_path": image_path, "question": question, "answer": answer})

# Salvar em CSV
pd.DataFrame(vqa_data).to_csv("vqa_pneumonia_mnist.csv", index=False)
print(f"Gerado dataset com {len(vqa_data)} amostras.")
