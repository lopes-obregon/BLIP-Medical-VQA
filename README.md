# BLIP-Medical-VQA
Implementação de ajuste fino (fine-tuning) do modelo BLIP no dataset VQA-RAD para Visual Question Answering (VQA) em imagens médicas. Código oficial do Trabalho de Conclusão de Curso (TCC).

O projeto realiza o ajuste fino (*fine-tuning*) do modelo **BLIP (Bootstrapping Language-Image Pre-training)** utilizando o dataset **VQA-RAD**, visando capacitar o modelo a responder perguntas clínicas sobre imagens radiológicas (Raios-X, TC e RM).

## 📝 Sobre o Projeto

A análise automatizada de imagens médicas apresenta desafios únicos devido à variabilidade anatômica e à necessidade de precisão terminológica. Este trabalho investiga a capacidade do BLIP de generalizar para este domínio específico.

### Principais Características
- **Modelo Base:** BLIP (Salesforce)
- **Tarefa:** Visual Question Answering (Medical VQA)
- **Dataset:** VQA-RAD (Lau et al.)
- **Framework:** PyTorch & Hugging Face Transformers

## 📊 Dataset e Metodologia

Foi utilizada a divisão oficial (*official split*) do dataset VQA-RAD:
- **Treinamento:** 3.064 pares de pergunta-resposta.
- **Teste:** 451 pares (composto por 300 perguntas *free-form* e suas 151 paráfrases, garantindo avaliação semântica robusta).

## 💻 Ambiente de Execução

Todos os experimentos foram conduzidos com a seguinte infraestrutura:
- **Linguagem:** Python 3.x
- **Framework:** PyTorch 2.0.1
- **Hardware:** Workstation com GPU NVIDIA TITAN V
