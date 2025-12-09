from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

# Carregar o modelo e o processador BLIP
processor = BlipProcessor.from_pretrained("Salesforce/blip-vqa-base", use_fast=True)
model = BlipForQuestionAnswering.from_pretrained("Salesforce/blip-vqa-base")

# Função para processar a imagem e a pergunta
def answer_medical_question(image_path, question):
    # Abrir a imagem
    image = Image.open(image_path).convert("RGB")
    
    # Preparar os inputs (imagem + pergunta)
    inputs = processor(image, question, return_tensors="pt")
    
    # Gerar a resposta
    with torch.no_grad():
        outputs = model.generate(**inputs)
    
    # Decodificar a resposta
    answer = processor.decode(outputs[0], skip_special_tokens=True)
    return answer

# Exemplo de uso
def main():
    # Caminho para a imagem médica (substitua pelo seu arquivo)
    image_path = "chest_xray.png"  # Exemplo: raio-X de tórax
    questions = [
        "Is there a fracture visible in the image?",
        "What is the location of the abnormality?",
        "Does this image show pneumonia?"
    ]
    
    print("Analisando a imagem médica...")
    for question in questions:
        answer = answer_medical_question(image_path, question)
        print(f"Pergunta: {question}")
        print(f"Resposta: {answer}\n")

if __name__ == "__main__":
    # Instalar dependências (descomente para primeira execução)
    # !pip install transformers torch Pillow
    
    main()
