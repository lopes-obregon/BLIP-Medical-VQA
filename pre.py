import pandas as pd
import os
import json
from PIL import Image
import kagglehub
import shutil

# Função para baixar dataset do Kaggle
def download_kaggle_dataset(dataset_path="shashankshekhar1205/vqa-rad-visual-question-answering-radiology"):
    try:
        print(f"Baixando dataset {dataset_path} do Kaggle...")
        path = kagglehub.dataset_download(dataset_path)
        print(f"Dataset baixado em: {path}")
        return path
    except Exception as e:
        print(f"Erro ao baixar do Kaggle: {str(e)}")
        raise Exception("Falha ao baixar o dataset.")

# Diretório do dataset
dataset_path = download_kaggle_dataset()

# Diretório para salvar imagens
image_dir = "vqa_rad_images/"
os.makedirs(image_dir, exist_ok=True)

# Localizar o arquivo JSON
json_path = os.path.join(dataset_path, "VQA_RAD Dataset Public.json")
if not os.path.exists(json_path):
    raise FileNotFoundError(f"Arquivo JSON não encontrado em {json_path}")

# Ler o arquivo JSON
print(f"Lendo arquivo JSON: {json_path}")
with open(json_path, 'r') as f:
    data = json.load(f)

# Verificar a estrutura do primeiro item
print("Estrutura do primeiro item do JSON:")
print(data[0])

# Encontrar diretório de imagens
image_base_path = None
for root, dirs, _ in os.walk(dataset_path):
    print("root:", root)
    if "images" in dirs:
        image_base_path = os.path.join(root, "images")
        break
if not image_base_path:
    print("Aviso: Nenhum diretório 'images' encontrado. Verifique se as imagens estão em outro subdiretório.")
    print("Dataset_path:", dataset_path)
    image_base_path = dataset_path  # Fallback para o diretório raiz

# Gerar dados VQA
vqa_data = []
for i, item in enumerate(data):
    question = item.get("question", item.get("Q", ""))
    answer = item.get("answer", item.get("A", ""))
    image_name = item.get("image_name", None)
    split = item.get("split", "train" if i % 5 != 0 else "test")  # Divisão 80/20 se não houver campo split

    if not question or not answer or not image_name:
        print(f"Amostra {i} ignorada: campos incompletos (question: {question}, answer: {answer}, image_name: {image_name})")
        continue

    # Processar imagem
    try:
        image_path = os.path.join(image_dir, f"{split}_{i}.jpg")
        src_image_path = os.path.join(image_base_path+"/VQA_RAD Image Folder", image_name)
        if os.path.exists(src_image_path):
            img = Image.open(src_image_path).convert("RGB")
            img.save(image_path)
        else:
            print(f"Amostra {i} ignorada: imagem não encontrada em {src_image_path}")
            continue

        vqa_data.append({
            "image_path": image_path,
            "question": str(question),
            "answer": str(answer).capitalize(),
            "split": split
        })

    except Exception as e:
        print(f"Amostra {i} ignorada: erro {str(e)}")
        continue

# Salvar em CSV
if vqa_data:
    pd.DataFrame(vqa_data).to_csv("vqa_rad.csv", index=False)
    print(f"Gerado dataset com {len(vqa_data)} amostras.")
else:
    print("Nenhuma amostra válida encontrada. Verifique o dataset e o diretório de imagens.")
