# CAPÍTULO 3: METODOLOGIA

## 3.1 Caracterização da Pesquisa

Esta pesquisa caracteriza-se como um estudo experimental aplicado, de abordagem quantitativa e natureza computacional. O trabalho propõe o desenvolvimento, treinamento e avaliação de um modelo de Deep Learning para classificação binária de mamografias digitais, associado à utilização de técnicas de Inteligência Artificial Explicável (XAI) para interpretação das decisões do algoritmo. [REF_METODOLOGIA]

---

## 3.2 Dataset RSNA Screening Mammography

O estudo utiliza o dataset público **RSNA Screening Mammography Breast Cancer Detection**, disponibilizado pela plataforma Kaggle e amplamente utilizado em pesquisas de Inteligência Artificial aplicada ao diagnóstico do câncer de mama. [REF_RSNA]

A base apresenta as seguintes características:

- **Formato original:** DICOM;
- **Classe negativa (ausência de câncer):** 53.548 exames;
- **Classe positiva (presença de câncer):** 1.158 exames;
- **Desbalanceamento:** aproximadamente 97,9% das amostras pertencem à classe negativa.

Esse elevado desbalanceamento representa um dos principais desafios do treinamento, justificando a adoção de estratégias específicas de amostragem e funções de perda ponderadas. [REF_RSNA]

---

## 3.3 Pré-processamento

Antes do treinamento, as imagens passam por uma etapa de pré-processamento responsável por compatibilizar o dataset com a arquitetura ResNet50.

As etapas executadas são:

1. Conversão das imagens do formato DICOM para PNG;
2. Conversão das imagens em tons de cinza para três canais RGB utilizando `img.convert("RGB")`;
3. Redimensionamento das imagens para resolução fixa de **224 × 224 pixels**, correspondente ao tamanho de entrada esperado pela ResNet50 pré-treinada no ImageNet.

Essas transformações garantem compatibilidade entre os dados de entrada e a arquitetura utilizada neste trabalho. [REF_PREPROCESSING]

---

## 3.4 Normalização

Após o pré-processamento, as imagens são normalizadas utilizando a média e o desvio padrão empregados durante o treinamento original da ResNet50 no ImageNet:

$$
\mu=[0.485,0.456,0.406]
$$

$$
\sigma=[0.229,0.224,0.225]
$$

Essa etapa padroniza a distribuição dos pixels, permitindo que os dados sejam apresentados à rede em uma escala compatível com seus pesos pré-treinados. [REF_IMAGENET]

---

## 3.5 Data Augmentation

Para aumentar a diversidade das imagens utilizadas durante o treinamento e reduzir os efeitos do overfitting, são aplicadas transformações aleatórias de forma dinâmica a cada época.

As técnicas utilizadas incluem:

- Horizontal Flip;
- Rotações controladas;
- Random Crop;
- Ajustes de brilho;
- Ajustes de contraste (*Color Jitter*).

Essas transformações preservam as características anatômicas relevantes e permitem que o modelo seja exposto a diferentes variações da mesma imagem durante o treinamento. [REF_DATA_AUGMENTATION]

---

## 3.6 Divisão Treino/Teste

O conjunto de dados é dividido em:

- **80% para treinamento**
- **20% para teste**

A divisão é realizada por estratificação em nível de paciente, garantindo que diferentes projeções pertencentes à mesma paciente estejam presentes apenas em uma das partições.

Essa estratégia evita o fenômeno conhecido como **data leakage**, proporcionando uma avaliação mais confiável do modelo. [REF_DATA_SPLIT]

---

## 3.7 Dataset Customizado

Para organizar o acesso às imagens é implementada uma classe customizada baseada em `torch.utils.data.Dataset`.

Essa classe é responsável por:

- localizar a imagem em disco;
- realizar sua leitura;
- aplicar as transformações definidas;
- retornar a imagem e seu respectivo rótulo binário.

[REF_PYTORCH]

---

## 3.8 DataLoader

O carregamento das imagens é realizado por meio do `DataLoader` do PyTorch, responsável por organizar os dados em lotes (*batches*) durante o treinamento.

Para reduzir os efeitos do desbalanceamento entre as classes, é utilizado o mecanismo `WeightedRandomSampler`, que aumenta a frequência de seleção das amostras positivas, produzindo lotes mais equilibrados durante a atualização dos pesos da rede. [REF_SAMPLER]

---

## 3.9 Arquitetura ResNet50

A arquitetura escolhida para extração das características visuais é a **ResNet50**, inicializada com pesos pré-treinados no ImageNet.

A camada totalmente conectada original é substituída por uma nova camada linear (`nn.Linear(2048,1)`), permitindo adaptar a rede para um problema de classificação binária (presença ou ausência de câncer). [REF_RESNET]

---

## 3.10 Função de Perda

Para lidar com o forte desbalanceamento entre as classes, utiliza-se a função de perda **BCEWithLogitsLoss**, associada ao hiperparâmetro `pos_weight`.

O valor utilizado é dado por:

$$
pos\_weight=\frac{N_{negativos}}{N_{positivos}}\approx46,3
$$

Esse coeficiente aumenta a penalização dos erros cometidos sobre a classe positiva, incentivando o modelo a identificar corretamente os casos de câncer. [REF_BCE]

---

## 3.11 Otimizador

O treinamento utiliza o algoritmo **AdamW**, escolhido por combinar aprendizado adaptativo com regularização baseada em *weight decay*, reduzindo o risco de sobreajuste.

Os parâmetros adotados são:

- Learning Rate: $1\times10^{-4}$
- Weight Decay: $1\times10^{-4}$

[REF_ADAMW]

---

## 3.12 Pré-treinamento

Na primeira etapa do treinamento, o backbone da ResNet50 permanece congelado (`requires_grad=False`).

Durante essa fase, apenas a nova camada de classificação é atualizada, permitindo adaptar o modelo ao novo problema sem modificar significativamente os padrões visuais aprendidos durante o treinamento no ImageNet. [REF_TRANSFER]

---

## 3.13 Fine-Tuning

Após o pré-treinamento, todas as camadas da ResNet50 são descongeladas.

Nessa etapa, toda a arquitetura passa a ajustar seus filtros convolucionais às características específicas das mamografias digitais, refinando o desempenho do modelo para o domínio do câncer de mama. [REF_FINE_TUNING]

---

## 3.14 Avaliação do Modelo

O desempenho do modelo será avaliado utilizando:

- Área Sob a Curva ROC (AUC);
- F1-score;
- Matriz de Confusão.

Essas métricas permitem analisar tanto a capacidade discriminativa do modelo quanto o equilíbrio entre precisão e sensibilidade em um cenário altamente desbalanceado. [REF_METRICS]

---

## 3.15 Inteligência Artificial Explicável (Grad-CAM)

Para aumentar a interpretabilidade das decisões da rede neural, será utilizada a técnica **Grad-CAM (Gradient-weighted Class Activation Mapping)**.

O método gera mapas de calor a partir das ativações da última camada convolucional da ResNet50, destacando visualmente as regiões da mamografia que mais contribuíram para a classificação realizada pelo modelo.

Essa etapa permite relacionar o resultado obtido pela Inteligência Artificial às estruturas anatômicas presentes na imagem, fornecendo maior transparência ao processo de decisão e aproximando o modelo das necessidades da prática clínica. [REF_GRADCAM]