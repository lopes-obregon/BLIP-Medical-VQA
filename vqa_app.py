import streamlit as st
from transformers import BlipProcessor, BlipForQuestionAnswering
from PIL import Image
import torch

# Configurar o dispositivo
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Carregar o modelo e o processador do fine-tuning
@st.cache_resource  # Cache para carregar o modelo apenas uma vez
def load_model():
    processor = BlipProcessor.from_pretrained("blip_vqa_pneumonia_mnist", use_fast=True)#Salesforce/blip-vqa-base
    model = BlipForQuestionAnswering.from_pretrained("blip_vqa_pneumonia_mnist")#Salesforce/blip-vqa-base
    model.to(device)
    model.eval()
    return processor, model

processor, model = load_model()

# Função para gerar resposta
def get_answer(image, question):
    # Garantir que a imagem esteja em RGB
    if image.mode != "RGB":
        image = image.convert("RGB")
    
    # Processar imagem e pergunta
    inputs = processor(images=image, text=question, return_tensors="pt").to(device)
    
    # Gerar previsão
    with torch.no_grad():
        outputs = model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_length=100,  # Limitar para respostas curtas
            num_beams=1
        )
    answer = processor.decode(outputs[0], skip_special_tokens=True).strip()
    return answer.capitalize()  # Normalizar para "Yes"/"No" ou similar

# Interface Streamlit
st.title("VQA Médico com BLIP")

# Upload da imagem
uploaded_file = st.file_uploader("Carregue uma imagem de raio-X", type=["jpg", "png", "jpeg"])
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Imagem carregada", use_column_width=True)

    # Campo para a pergunta
    question = st.text_input("Faça uma pergunta sobre a imagem", value="Does this image show pneumonia?")
    
    # Botão para gerar resposta
    if st.button("Obter Resposta"):
        if question:
            with st.spinner("Processando..."):
                answer = get_answer(image, question)
                st.success(f"Resposta: **{answer}**")
        else:
            st.warning("Por favor, insira uma pergunta.")

# Instruções
st.markdown("""
### Instruções
1. Carregue uma imagem de raio-X (JPG, PNG ou JPEG).
2. Digite uma pergunta (ex.: "Does this image show pneumonia?").
3. Clique em "Obter Resposta" para ver o resultado do modelo.
""")

# Rodapé
st.markdown("---")
st.write("Desenvolvido com Streamlit e BLIP ajustado com PneumoniaMNIST.")
