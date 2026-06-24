# Referências Bibliográficas — Análise e Contribuições

**TCC:** Detecção de Câncer de Mama com Deep Learning e Grad-CAM  
**Dataset:** RSNA Screening Mammography Breast Cancer Detection  
**Fonte:** `levantamento_tcc.pdf` + `analise_tcc.pdf`  
**Total:** 17 referências únicas

---

## SEÇÃO 1 — Artigos que utilizam o Dataset RSNA diretamente

---

### REF_RSNA_DATASET

**Título:** Open-Source Dataset for the RSNA Screening Mammography Cancer Detection Challenge  
**Autores:** Hari M. Trivedi, Maryam Vazirabad, Felipe C. Kitamura, Yan Chen, Helen Frazer  
**Ano:** 2026  
**Fonte:** *Radiology: Artificial Intelligence*

**Resumo:**  
Paper oficial do dataset RSNA. Descreve a composição da base de dados, critérios de inclusão, processo de anonimização DICOM, inclusão de BI-RADS, densidade mamária, lateralidade e confirmação patológica. A base reúne aproximadamente 20 mil exames em 4 vistas (CC + MLO), provenientes de instituições dos Estados Unidos e da Austrália. Os autores destacam que datasets anteriores tinham poucas imagens, pouca diversidade e baixa aplicabilidade clínica.

**Contribuição principal:**  
Referência obrigatória ao citar o dataset RSNA. Justifica a escolha da base de dados e descreve sua estrutura, diversidade multiétnica e representatividade clínica.

**Onde é utilizado no TCC:**  
- Seção 3.2 (Dataset RSNA Screening Mammography) — descrição da base de dados  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_RSNA_DATASET]`  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_RSNA_CHALLENGE]`

**Palavras-chave:**  
dataset, RSNA, mamografia, DICOM, BI-RADS, diversidade, rastreamento

---

### REF_RSNA_CHALLENGE

**Título:** Performance of Algorithms Submitted in the 2023 RSNA Breast Cancer Detection AI Challenge  
**Autores:** Yan Chen, George J. W. Partridge, Linda Moy et al.  
**Ano:** 2025  
**Fonte:** *Radiology*

**Resumo:**  
Avaliação comparativa dos algoritmos submetidos ao challenge RSNA. Analisa CNNs, ensembles e modelos híbridos. Métricas avaliadas: sensibilidade, recall, AUC e taxa de falso positivo. Os melhores modelos alcançaram desempenho próximo ao nível humano. O ensemble dos top algoritmos superou modelos individuais e reduziu erros. O estudo evidenciou diferenças de performance entre grupos populacionais e a importância da diversidade do dataset. A maioria das equipes utilizou conversão DICOM para PNG, cortes da mama, remoção de artefatos, redimensão (geralmente 1024–2048 px) e normalização de intensidade. Predominantemente Binary Cross Entropy (BCE) e variantes ponderadas; otimizador predominante: AdamW.

**Contribuição principal:**  
Demonstra que ensembles superam modelos individuais e que o pipeline de pré-processamento é determinante para o desempenho. Evidencia disparidades de performance entre subgrupos demográficos.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_RSNA_CHALLENGE]`  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_RSNA_CHALLENGE]`

**Palavras-chave:**  
challenge, ensemble, AUC, sensibilidade, pipeline, pré-processamento, equidade

---

### REF_CHAKRABORTY

**Título:** Screening Mammography Breast Cancer Detection  
**Autores:** Debajyoti Chakraborty  
**Ano:** 2023  
**Fonte:** arXiv:2307.11274

**Resumo:**  
CNN com pré-processamento, classificação binária e validação cruzada no dataset RSNA. Analisa o desbalanceamento extremo (97,9% negativos) e estratégias para mitigação. Utiliza augmentation de dados e a métrica pF1. pF1 médio ≈ 0,56. O autor conclui que o pré-processamento influencia fortemente os resultados e que ensembles com múltiplas views são essenciais. Destaca a necessidade de estratégias específicas para lidar com o forte desbalanceamento do RSNA. Função de perda: Binary Cross Entropy (BCE) e BCE ponderada por classe. Otimizador: Adam (lr = 0.0003). Testou over-sampling e under-sampling para balanceamento.

**Contribuição principal:**  
Quantifica o desbalanceamento do RSNA (97,9% negativos) e propõe o pF1 como métrica mais adequada para cenários altamente desbalanceados. Referência para justificar o uso de pos_weight na função de perda.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_PF1]`  
- Seção 3.10 (Função de Perda) — justifica o uso de BCEWithLogitsLoss com pos_weight

**Palavras-chave:**  
desbalanceamento, pF1, BCE, over-sampling, under-sampling, validação cruzada, RSNA

---

### REF_CONVNEXT

**Título:** Deep Learning for Breast Cancer Detection: Comparative Analysis of ConvNeXT and EfficientNet  
**Autores:** Mahmudul Hasan  
**Ano:** 2025  
**Fonte:** arXiv:2505.18725

**Resumo:**  
Comparação entre ConvNeXt-small e EfficientNetV2-S no dataset RSNA. Pré-processamento extenso, treinamento supervisionado com classificação binária. Métricas: AUC, accuracy e F1-score. ConvNeXT alcançou AUC 94,33%, accuracy 93,36% e F1 95,13%, superando EfficientNet em todos os critérios. Conclui que arquiteturas modernas baseadas em convoluções com capacidade transformers melhoram a detecção em mamografia. Função de perda: Binary Cross Entropy. Otimizador: Adam. Normalização ImageNet (mean/std padrão). Resize: 224×224. Augmentation: flip horizontal, color jitter.

**Contribuição principal:**  
Benchmarks comparativos entre ConvNeXt e EfficientNet no RSNA. Justifica a escolha de arquiteturas modernas e embasa a discussão de resultados do TCC com a literatura recente.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_CONVNEXT]`  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_RSNA_CHALLENGE]`

**Palavras-chave:**  
ConvNeXt, EfficientNet, AUC, classificação binária, transfer learning, mamografia, RSNA

---

### REF_FAIRNESS

**Título:** Bias and Fairness in AI Breast Cancer Detection Models  
**Autores:** Amit Kumar Kundu, Florence X. Doo et al.  
**Ano:** 2025  
**Fonte:** arXiv:2502.10562

**Resumo:**  
Avaliação de modelos treinados no RSNA em subgrupos por idade, densidade mamária e atributos demográficos. Métricas de classificação, detecção de drift e monitoramento temporal de performance. Detectou degradação de performance em subgrupos específicos e risco de viés algorítmico. Conclui que modelos de IA médica podem falhar em populações específicas e que datasets diversos são essenciais para equidade diagnóstica. Função de perda: BCE com pos_weight. Otimizador: SGD (lr=0.001, momentum=0.9, weight_decay=2×10⁻⁶) com cosine annealing + EMA (decay=0.9998). Normalização ImageNet. Resize: 1024×2048. Augmentations: crop, flip H/V, brightness/contrast, rotação, distorção elástica, grid distortion, random erase.

**Contribuição principal:**  
Evidencia a importância de mecanismos de XAI para identificar vieses algorítmicos. Justifica a adoção do Grad-CAM como ferramenta de transparência e auditoria do modelo.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_FAIRNESS]`  
- Seção 2.11 (Considerações da Revisão Bibliográfica) — citado como `[REF_XAI_REVIEW]`

**Palavras-chave:**  
viés, equidade, fairness, subgrupos, drift, XAI, auditoria, densidade mamária

---

### REF_MULTIVIEW

**Título:** Multi-View Mammography Analysis for Breast Cancer Detection  
**Autores:** Beibit Abdikenov, Tomiris Zhaksylyk, Aruzhan Imasheva, Yerzhan Orazayev, Temirlan Karibekov  
**Ano:** 2025  
**Fonte:** *Journal of Imaging* (MDPI)

**Resumo:**  
Estratégia multi-view (CC + MLO, mama esquerda/direita). Fusão de features entre as 4 vistas por paciente. Comparativo de arquiteturas CNN (ResNet, DenseNet, EfficientNet, VGG19, ViT) com combinação das imagens no dataset RSNA. Duas estratégias de fusão testadas: DBE (Dual-Branch Ensemble) e MDV (Merged Dual-View). VGG19 atingiu AUC 0.9051 e DenseNet AUC 0.7960 com MDV. A análise multi-view supera a análise isolada por imagem. Função de perda: BCE e Focal Loss. Otimizador: Adam/AdamW. Normalização ImageNet. Resize: 512px (4 vistas).

**Contribuição principal:**  
Demonstra que a combinação das 4 vistas padrão melhora sensibilidade e reduz falsos negativos. As relações espaciais entre as vistas são fundamentais para detecção precisa em mamografia.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_MULTIVIEW]`

**Palavras-chave:**  
multi-view, CC, MLO, fusão de features, ensemble, VGG19, DenseNet, mamografia bilateral

---

### REF_WINNER_PIPELINE

**Título:** 1st Place Solution — RSNA Breast Cancer Detection (Kaggle)  
**Autores:** Dang Nguyen  
**Ano:** 2023  
**Fonte:** GitHub / Kaggle Discussion

**Resumo:**  
Solução vencedora da competição RSNA. EfficientNet + ConvNeXt em ensemble; pseudo-labeling em 2 etapas; cross-validation estratificada em 4 folds; augmentations avançadas (flip, escala, rotação, distorção geométrica); preprocessamento DICOM completo; ROI extraction via YOLOX-nano; inferência em múltiplas escalas. Demonstra que o pipeline de pré-processamento é tão importante quanto a arquitetura. Função de perda: Focal Loss (α=0.25, γ=2.0). Otimizador: AdamW com warm-up + cosine annealing. Normalização ImageNet. Resize: 512px (ROI crop).

**Contribuição principal:**  
Pipeline de referência para o estado da arte no RSNA. Justifica o uso de Focal Loss, AdamW, normalização ImageNet e a importância do pré-processamento. Referência central para a metodologia do TCC.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_WINNER_PIPELINE]`  
- Seção 3.3 (Pré-processamento) — embasa as etapas de conversão e normalização  
- Seção 3.10 (Função de Perda) — referência para Focal Loss

**Palavras-chave:**  
1st place, ensemble, pseudo-labeling, YOLOX, ROI, Focal Loss, AdamW, cosine annealing, RSNA

---

### REF_RADIOMICS

**Título:** Ensemble of Radiomics and ConvNeXt for Breast Cancer Diagnosis  
**Autores:** Jorge A. Garza-Abdala, Gerardo A. Fumagal-González, Beatriz A. Bosques-Palomo et al.  
**Ano:** 2026  
**Fonte:** arXiv:2601.05373

**Resumo:**  
Abordagem híbrida: ConvNeXtV1-small (deep learning) + extração de features radiômicas + ensemble calibrado. Treinamento no RSNA 2023 (~11.913 exames) com validação externa no dataset TecSalud México (~19.400 exames). ConvNeXtV1-small AUC 0.83; radiomics AUC 0.80; ensemble AUC 0.87. Ensemble híbrido (DL + radiomics) melhora significativamente a detecção e generaliza melhor na validação externa. Função de perda: BCE ponderada. Otimizador: AdamW com LR diferenciado (backbone < cabeça). Normalização ImageNet. Resize: 512px.

**Contribuição principal:**  
Demonstra que combinar deep learning e radiomics aumenta robustez e interpretabilidade clínica. Referência para discussão de generalização e validação externa do modelo.

**Onde é utilizado no TCC:**  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_RADIOMICS]`

**Palavras-chave:**  
radiomics, ConvNeXt, ensemble, generalização, validação externa, TecSalud, híbrido

---

## SEÇÃO 2 — Artigos de Suporte à Implementação

---

### REF_GRADCAM_AMEEN

**Título:** Explainable Mammogram Analysis with EfficientNetV2 and Grad-CAM++  
**Autores:** Ameen, M.  
**Ano:** 2025  
**Fonte:** *Diagnostics* (MDPI)

**Resumo:**  
Framework de interpretabilidade para mamografias utilizando Grad-CAM++ combinado com mecanismo de atenção CBAM (Convolutional Block Attention Module) e CLAHE (Contrast Limited Adaptive Histogram Equalization). Endereça o problema da "caixa-preta" em modelos de diagnóstico por imagem. Mostra como integrar atenção (CBAM) antes do heatmap para resultados mais precisos.

**Contribuição principal:**  
Base metodológica para implementar e justificar o Grad-CAM no TCC. Demonstra como mecanismos de atenção melhoram a qualidade dos mapas de calor gerados.

**Onde é utilizado no TCC:**  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_GRADCAM]`  
- Seção 3.15 (Inteligência Artificial Explicável — Grad-CAM) — citado como `[REF_GRADCAM]`

**Palavras-chave:**  
Grad-CAM++, CBAM, CLAHE, XAI, interpretabilidade, EfficientNetV2, mamografia

---

### REF_GRADCAM_TALAAT

**Título:** Grad-CAM Enabled Breast Cancer Classification with a 3D Inception-ResNet V2 (BCaXAI)  
**Autores:** Talaat et al.  
**Ano:** 2024  
**Fonte:** *Cancers* (MDPI)

**Resumo:**  
Utiliza Inception-ResNet v2 combinado com Grad-CAM como ferramenta de insights visuais para radiologistas. Propõe diagnóstico não invasivo e objetivo. Boa discussão sobre como apresentar os heatmaps para profissionais de saúde de forma compreensível e clinicamente relevante.

**Contribuição principal:**  
Referência para posicionar o Grad-CAM como ferramenta de confiança clínica. Embasa a discussão sobre como os heatmaps podem ser utilizados na prática radiológica.

**Onde é utilizado no TCC:**  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_GRADCAM]`  
- Seção 3.15 (Inteligência Artificial Explicável — Grad-CAM) — citado como `[REF_GRADCAM]`

**Palavras-chave:**  
Grad-CAM, Inception-ResNet, BCaXAI, heatmap, radiologista, confiança clínica, XAI

---

### REF_GRADCAM_CAMURDAN

**Título:** Annotation-efficient, patch-based, explainable deep learning using curriculum method  
**Autores:** Camurdan et al.  
**Ano:** 2025  
**Fonte:** *Insights into Imaging*

**Resumo:**  
Grad-CAM validado quantitativamente por radiologistas via Pointing Game e IoU (Intersection over Union) contra ground truth. Combina anotações fracas e fortes. Demonstra como medir objetivamente se o heatmap acertou a região correta da lesão com métricas numéricas. Abordagem de curriculum learning para treinamento eficiente com poucas anotações.

**Contribuição principal:**  
Essencial para validação objetiva do Grad-CAM no TCC. Fornece métricas (Pointing Game, IoU) para avaliar se os heatmaps gerados correspondem às regiões anatomicamente relevantes.

**Onde é utilizado no TCC:**  
- Seção 3.15 (Inteligência Artificial Explicável — Grad-CAM) — citado como `[REF_GRADCAM]`  
- Seção 2.11 (Considerações da Revisão Bibliográfica) — citado como `[REF_XAI_REVIEW]`

**Palavras-chave:**  
Grad-CAM, Pointing Game, IoU, ground truth, anotações fracas, curriculum learning, validação quantitativa

---

### REF_GRADCAM_XAI

**Título:** Enhancing Breast Cancer Diagnosis: CNNs and Explainable AI (XAI)  
**Autores:** Anônimo  
**Ano:** 2024  
**Fonte:** arXiv:2404.03892

**Resumo:**  
Pipeline XAI completa para mamografia utilizando VGG-16, Inception-V3 e ResNet com Grad-CAM no dataset CBIS-DDSM. Cobre desde o pré-processamento até a geração e interpretação dos heatmaps. Referência para estrutura metodológica do TCC com XAI.

**Contribuição principal:**  
Fornece estrutura metodológica completa para integração de XAI em pipelines de classificação de mamografias. Referência para organização da seção de Grad-CAM no TCC.

**Onde é utilizado no TCC:**  
- Seção 3.15 (Inteligência Artificial Explicável — Grad-CAM) — citado como `[REF_GRADCAM]`

**Palavras-chave:**  
XAI, Grad-CAM, VGG-16, Inception-V3, ResNet, CBIS-DDSM, pipeline, heatmap

---

### REF_TRANSFER_REVIEW

**Título:** Mammography with Deep Learning for Breast Cancer Detection  
**Autores:** Wang, L.  
**Ano:** 2024  
**Fonte:** *Frontiers in Oncology*

**Resumo:**  
Revisão sistemática de arquiteturas CNN e ViT para mamografia. Comparativo de datasets e estratégias de Transfer Learning. Analisa o estado da arte em detecção de câncer de mama com deep learning, discutindo vantagens e limitações de diferentes abordagens arquiteturais.

**Contribuição principal:**  
Embasa a escolha de arquitetura (EfficientNet, ResNet, DenseNet) e justifica o uso de Transfer Learning no TCC. Referência para a seção de revisão bibliográfica sobre arquiteturas.

**Onde é utilizado no TCC:**  
- Seção 2.4 (Redes Neurais Convolucionais) — citado como `[REF_CNN_APPLIED]`  
- Seção 2.6 (Transfer Learning) — citado como `[REF_TRANSFER_REVIEW]`

**Palavras-chave:**  
transfer learning, CNN, ViT, revisão sistemática, mamografia, arquiteturas, deep learning

---

### REF_ARCHITECTURES

**Título:** Advanced Deep Learning Architectures for Mammography: CNNs and ViT  
**Autores:** Anônimo  
**Ano:** 2025  
**Fonte:** *Discover Artificial Intelligence* (Springer)

**Resumo:**  
Comparativo de 15 modelos (CNN + ViT) em 4 datasets públicos. Inclui Grad-CAM e attention maps. Benchmarks detalhados para justificar escolha de arquitetura e comparar resultados com a literatura recente. Avalia ResNet, DenseNet, EfficientNet, ConvNeXt e Vision Transformers em tarefas de classificação de mamografias.

**Contribuição principal:**  
Benchmarks detalhados para justificar a escolha da ResNet50 e comparar os resultados do TCC com a literatura recente. Referência para a discussão de resultados.

**Onde é utilizado no TCC:**  
- Seção 2.5 (A Arquitetura ResNet50) — citado como `[REF_CNN_APPLIED]`  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_RSNA_CHALLENGE]`

**Palavras-chave:**  
CNN, ViT, benchmark, ResNet, DenseNet, EfficientNet, ConvNeXt, attention maps, mamografia

---

### REF_FOCAL_LOSS

**Título:** Focal Loss for Dense Object Detection (RetinaNet)  
**Autores:** Tsung-Yi Lin, Priya Goyal, Ross Girshick, Kaiming He, Piotr Dollár (Facebook AI Research)  
**Ano:** 2017  
**Fonte:** ICCV (IEEE)

**Resumo:**  
Paper original da Focal Loss. Função de perda que penaliza mais os exemplos fáceis, forçando o modelo a focar nos casos difíceis (positivos raros). Introduzida no contexto de detecção de objetos densos (RetinaNet), mas amplamente adotada em problemas de classificação com classes desbalanceadas. Parâmetros: α (peso da classe positiva) e γ (fator de foco). Configuração típica no RSNA: α=0.25, γ=2.0.

**Contribuição principal:**  
Paper original da Focal Loss. Citar obrigatoriamente ao justificar a função de perda escolhida para lidar com os 97,9% de negativos do RSNA. Fundamenta teoricamente a escolha da função de perda.

**Onde é utilizado no TCC:**  
- Seção 3.10 (Função de Perda) — citado como `[REF_BCE]` ou `[REF_FOCAL_LOSS]`  
- Seção 2.10 (Trabalhos Relacionados) — referenciado indiretamente via `[REF_WINNER_PIPELINE]`

**Palavras-chave:**  
Focal Loss, RetinaNet, desbalanceamento, detecção de objetos, alpha, gamma, classe positiva

---

### REF_PF1

**Título:** Probabilistic Extension of Precision, Recall, and F1 Score  
**Autores:** Reda Yacouby, Dustin Axman  
**Ano:** 2020  
**Fonte:** EMNLP Workshop (ACL)

**Resumo:**  
Define o pF1 — métrica probabilística para avaliação justa em cenários com classes fortemente desbalanceadas. Estende as métricas clássicas de precisão, recall e F1 para o domínio probabilístico, permitindo avaliação mais robusta quando as probabilidades de saída do modelo são utilizadas diretamente, sem limiar fixo. Métrica oficial da competição RSNA.

**Contribuição principal:**  
Métrica oficial da competição RSNA. Citar ao definir e reportar as métricas de avaliação do modelo no TCC. Justifica a escolha de métricas adequadas para cenários desbalanceados.

**Onde é utilizado no TCC:**  
- Seção 3.14 (Avaliação do Modelo) — citado como `[REF_METRICS]`  
- Seção 2.10 (Trabalhos Relacionados) — citado como `[REF_PF1]`

**Palavras-chave:**  
pF1, F1 probabilístico, métricas, desbalanceamento, precisão, recall, avaliação, RSNA

---

### REF_OPEN_DATASETS

**Título:** Unleashing the Power of Deep Learning through Open Mammography Datasets  
**Autores:** Cadrin-Chênevert, A.  
**Ano:** 2023  
**Fonte:** *Radiology: Artificial Intelligence*

**Resumo:**  
Análise crítica comparativa de datasets públicos de mamografia. Discute limitações do RSNA em relação a outros datasets disponíveis (CBIS-DDSM, VinDr-Mammo, INbreast, etc.). Avalia critérios como tamanho, diversidade, anotações disponíveis e aplicabilidade clínica. Embasa com respaldo científico a escolha do dataset RSNA e a discussão de suas limitações.

**Contribuição principal:**  
Embasa com respaldo científico a escolha do dataset RSNA e a discussão de suas limitações na seção de metodologia do TCC. Referência para a seção de limitações e trabalhos futuros.

**Onde é utilizado no TCC:**  
- Seção 3.2 (Dataset RSNA Screening Mammography) — citado como `[REF_RSNA]`  
- Seção 2.10 (Trabalhos Relacionados) — referência de suporte metodológico

**Palavras-chave:**  
datasets abertos, mamografia, RSNA, CBIS-DDSM, VinDr, limitações, diversidade, benchmarks públicos

---

## SEÇÃO 3 — Referências Fundamentais e Clássicas

---

### REF_CNN

**Título:** Gradient-Based Learning Applied to Document Recognition  
**Autores:** Yann LeCun, Léon Bottou, Yoshua Bengio, Patrick Haffner  
**Ano:** 1998  
**Fonte:** *Proceedings of the IEEE*, vol. 86, n. 11, pp. 2278–2324  
**DOI:** 10.1109/5.726791

**Resumo:**  
Paper seminal que introduz as Redes Neurais Convolucionais (CNNs) aplicadas ao reconhecimento de documentos e dígitos manuscritos (dataset MNIST). Apresenta a arquitetura LeNet-5, composta por camadas convolucionais, funções de ativação e camadas de pooling, demonstrando que redes convolucionais podem aprender automaticamente características relevantes diretamente dos pixels da imagem, sem necessidade de extração manual de features.

**Contribuição principal:**  
Paper original das CNNs. Fundamenta teoricamente a seção 2.4 do TCC, que descreve a arquitetura, propriedades e funcionamento das redes convolucionais.

**Aplicação no TCC:**  
- Seção 2.4 (Redes Neurais Convolucionais) — citado como `[REF_CNN]`

**Palavras-chave:**  
CNN, convolução, LeNet, reconhecimento de padrões, aprendizado automático de features, deep learning

---

### REF_RESNET

**Título:** Deep Residual Learning for Image Recognition  
**Autores:** Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun  
**Ano:** 2016  
**Fonte:** *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*  
**DOI:** 10.1109/CVPR.2016.90

**Resumo:**  
Introduz a arquitetura ResNet (Residual Network) com conexões residuais (skip connections) que permitem treinar redes muito profundas sem o problema do vanishing gradient. A ResNet50 venceu o ImageNet Large Scale Visual Recognition Challenge (ILSVRC) 2015. Os blocos residuais aprendem a função F(x) = H(x) − x em vez do mapeamento direto H(x), tornando o treinamento de redes profundas estável e eficiente.

**Contribuição principal:**  
Paper original da ResNet. Fundamenta a seção 2.5 do TCC, que descreve a arquitetura ResNet50, os blocos Bottleneck e as conexões residuais utilizadas no projeto.

**Aplicação no TCC:**  
- Seção 2.5 (A Arquitetura ResNet50) — citado como `[REF_RESNET]`  
- Seção 3.9 (Arquitetura ResNet50) — citado como `[REF_RESNET]`

**Palavras-chave:**  
ResNet, conexões residuais, skip connections, vanishing gradient, deep learning, CVPR, ImageNet

---

### REF_TRANSFER

**Título:** A Survey on Transfer Learning  
**Autores:** Sinno Jialin Pan, Qiang Yang  
**Ano:** 2010  
**Fonte:** *IEEE Transactions on Knowledge and Data Engineering*, vol. 22, n. 10, pp. 1345–1359  
**DOI:** 10.1109/TKDE.2009.191

**Resumo:**  
Revisão abrangente sobre Transfer Learning, definindo formalmente o conceito de domínio, tarefa e transferência de conhecimento entre domínios. Categoriza as abordagens de transfer learning em indutivo, transdutivo e não supervisionado. Discute quando e como o conhecimento aprendido em uma tarefa pode ser transferido para melhorar o desempenho em outra tarefa relacionada, especialmente em cenários com dados limitados.

**Contribuição principal:**  
Referência conceitual fundamental para Transfer Learning. Fundamenta a seção 2.6 do TCC, que descreve o uso de modelos pré-treinados no ImageNet adaptados ao domínio de mamografias.

**Aplicação no TCC:**  
- Seção 2.6 (Transfer Learning) — citado como `[REF_TRANSFER]`  
- Seção 3.12 (Pré-treinamento) — citado como `[REF_TRANSFER]`

**Palavras-chave:**  
transfer learning, domínio, tarefa, conhecimento, pré-treinamento, fine-tuning, generalização

---

### REF_IMAGENET

**Título:** ImageNet: A Large-Scale Hierarchical Image Database  
**Autores:** Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, Li Fei-Fei  
**Ano:** 2009  
**Fonte:** *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*  
**DOI:** 10.1109/CVPR.2009.5206848

**Resumo:**  
Apresenta o dataset ImageNet, uma base de dados hierárquica de larga escala com mais de 14 milhões de imagens distribuídas em mais de 21 mil categorias, organizada segundo a hierarquia WordNet. O ImageNet tornou-se o benchmark padrão para avaliação de modelos de visão computacional e o dataset de pré-treinamento mais utilizado em Transfer Learning. Os valores de normalização mean=[0.485, 0.456, 0.406] e std=[0.229, 0.224, 0.225] derivam deste dataset.

**Contribuição principal:**  
Referência obrigatória ao citar o ImageNet como dataset de pré-treinamento da ResNet50 e ao justificar os valores de normalização utilizados no pipeline do TCC.

**Aplicação no TCC:**  
- Seção 2.6 (Transfer Learning) — citado como `[REF_IMAGENET]`  
- Seção 3.4 (Normalização) — citado como `[REF_IMAGENET]`

**Palavras-chave:**  
ImageNet, dataset, pré-treinamento, normalização, mean, std, visão computacional, benchmark

---

### REF_PYTORCH

**Título:** PyTorch: An Imperative Style, High-Performance Deep Learning Library  
**Autores:** Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga et al.  
**Ano:** 2019  
**Fonte:** *Advances in Neural Information Processing Systems (NeurIPS)*

**Resumo:**  
Apresenta o framework PyTorch, uma biblioteca de deep learning de código aberto baseada em execução imperativa (eager execution) e diferenciação automática (autograd). PyTorch tornou-se o framework dominante em pesquisa de deep learning por sua flexibilidade, facilidade de depuração e integração com Python. Inclui módulos como `torch.utils.data.Dataset`, `DataLoader`, `WeightedRandomSampler` e `nn.Module`, utilizados diretamente na implementação do TCC.

**Contribuição principal:**  
Referência obrigatória ao citar o uso do PyTorch na implementação do modelo. Fundamenta as seções 3.7 (Dataset Customizado) e 3.8 (DataLoader) do TCC.

**Aplicação no TCC:**  
- Seção 3.7 (Dataset Customizado) — citado como `[REF_PYTORCH]`  
- Seção 3.8 (DataLoader / WeightedRandomSampler) — citado como `[REF_PYTORCH]`

**Palavras-chave:**  
PyTorch, deep learning, autograd, Dataset, DataLoader, WeightedRandomSampler, framework

---

### REF_ADAMW

**Título:** Decoupled Weight Decay Regularization  
**Autores:** Ilya Loshchilov, Frank Hutter  
**Ano:** 2019  
**Fonte:** *International Conference on Learning Representations (ICLR)*

**Resumo:**  
Propõe o otimizador AdamW, que corrige uma inconsistência no Adam original ao desacoplar o weight decay da atualização adaptativa dos gradientes. No Adam padrão, o weight decay é implementado como L2 regularization, o que interage de forma indesejada com a adaptação dos gradientes. O AdamW aplica o weight decay diretamente aos pesos, resultando em melhor regularização e generalização, especialmente em modelos de grande escala.

**Contribuição principal:**  
Paper original do AdamW. Fundamenta a seção 3.11 do TCC, que utiliza AdamW com lr=1e-4 e weight_decay=1e-4 como otimizador do modelo.

**Aplicação no TCC:**  
- Seção 3.11 (Otimizador) — citado como `[REF_ADAMW]`

**Palavras-chave:**  
AdamW, otimizador, weight decay, regularização, Adam, ICLR, deep learning

---

### REF_DATA_AUGMENTATION

**Título:** A Survey on Image Data Augmentation for Deep Learning  
**Autores:** Connor Shorten, Taghi M. Khoshgoftaar  
**Ano:** 2019  
**Fonte:** *Journal of Big Data*, vol. 6, n. 1, p. 60  
**DOI:** 10.1186/s40537-019-0197-0

**Resumo:**  
Revisão abrangente das técnicas de data augmentation para imagens em deep learning. Categoriza as transformações em geométricas (flip, rotação, crop, zoom), fotométricas (brilho, contraste, saturação) e avançadas (mixup, cutout, GAN-based). Discute o impacto de cada técnica no desempenho dos modelos, especialmente em cenários com dados limitados ou desbalanceados. Inclui análise de augmentation em imagens médicas.

**Contribuição principal:**  
Fundamenta a seção 3.5 do TCC, que aplica flip horizontal, rotações, random crop e ajustes de brilho/contraste como estratégias de augmentation durante o treinamento.

**Aplicação no TCC:**  
- Seção 3.5 (Data Augmentation) — citado como `[REF_DATA_AUGMENTATION]`

**Palavras-chave:**  
data augmentation, flip, rotação, crop, color jitter, overfitting, imagens médicas, deep learning

---

### REF_DATA_SPLIT

**Título:** Leakage in Data Mining: Formulation, Detection, and Avoidance  
**Autores:** Shachar Kaufman, Saharon Rosset, Claudia Perlich  
**Ano:** 2012  
**Fonte:** *Proceedings of the 17th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD)*  
**DOI:** 10.1145/2020408.2020496

**Resumo:**  
Define formalmente o conceito de data leakage em aprendizado de máquina — a contaminação do conjunto de teste com informações do conjunto de treinamento, levando a estimativas otimistas e irreais de desempenho. Apresenta taxonomia dos tipos de leakage, métodos de detecção e estratégias de prevenção, incluindo a importância da divisão estratificada por paciente em datasets médicos.

**Contribuição principal:**  
Fundamenta a seção 3.6 do TCC, que realiza divisão 80/20 estratificada em nível de paciente para evitar data leakage entre as partições de treino e teste.

**Aplicação no TCC:**  
- Seção 3.6 (Divisão Treino/Teste) — citado como `[REF_DATA_SPLIT]`

**Palavras-chave:**  
data leakage, divisão treino/teste, estratificação, validação, KDD, avaliação de modelos

---

### REF_CANCER

**Título:** Global cancer statistics 2022: GLOBOCAN estimates of incidence and mortality worldwide for 36 cancers in 185 countries  
**Autores:** Freddie Bray, Mathieu Laversanne, Hyuna Sung, Jacques Ferlay, Rebecca L. Siegel, Isabelle Soerjomataram, Ahmedin Jemal  
**Ano:** 2024  
**Fonte:** *CA: A Cancer Journal for Clinicians*  
**DOI:** 10.3322/caac.21834

**Resumo:**  
Relatório GLOBOCAN 2022, publicado pela International Agency for Research on Cancer (IARC/WHO). Apresenta estimativas de incidência e mortalidade por câncer em 185 países para 36 tipos de câncer. O câncer de mama é o tipo mais incidente entre mulheres no mundo, com aproximadamente 2,3 milhões de casos novos em 2022 (11,6% de todos os cânceres diagnosticados). É também a principal causa de morte por câncer entre mulheres em nível global, com 670 mil óbitos estimados. O relatório destaca a necessidade urgente de estratégias de rastreamento precoce, especialmente em países de baixa e média renda.

**Contribuição principal:**  
Referência epidemiológica oficial e amplamente aceita para justificar a relevância clínica e social do câncer de mama como problema de saúde pública mundial. Fundamenta a seção 2.7 do TCC ao contextualizar a magnitude do problema em escala global.

**Aplicação no TCC:**  
- Seção 2.7 (Câncer de Mama) — citado como `[REF_CANCER]`

**Palavras-chave:**  
GLOBOCAN, câncer de mama, epidemiologia global, incidência, mortalidade, IARC, WHO, saúde pública

---

### REF_MAMMOGRAPHY

**Título:** Swedish Two-County Trial: Impact of Mammographic Screening on Breast Cancer Mortality during 3 Decades  
**Autores:** László Tabár, Bedrich Vitak, Tony H. H. Chen, Amy Ming-Fang Yen, Amnon Cohen, Tibor Tot, Sherry Yueh-Hsia Chiu, Shu-Li Lo, Hsiu-Shi Tsau, Jean Ching-Yuan Fann, Robert A. Smith, Stephen W. Duffy  
**Ano:** 2011  
**Fonte:** *Radiology*, vol. 260, n. 3, pp. 658–663 — Radiological Society of North America (RSNA)  
**DOI:** 10.1148/radiol.11110469

**Resumo:**  
Estudo clássico de referência sobre rastreamento mamográfico, com 30 anos de seguimento do Swedish Two-County Trial. Demonstra que o rastreamento mamográfico sistemático reduziu a mortalidade por câncer de mama em aproximadamente 30% na população rastreada em comparação ao grupo controle. O estudo evidencia que a detecção precoce por mamografia está diretamente associada à redução da mortalidade, justificando programas de rastreamento populacionais. Publicado na revista *Radiology* (RSNA), a principal revista científica de radiologia do mundo.

**Contribuição principal:**  
Referência clássica e amplamente citada para justificar a mamografia como principal método de rastreamento do câncer de mama e sua eficácia na redução da mortalidade. Fundamenta a seção 2.8 do TCC ao descrever a importância clínica do exame.

**Aplicação no TCC:**  
- Seção 2.8 (Mamografia) — citado como `[REF_MAMMOGRAPHY]`

**Palavras-chave:**  
mamografia, rastreamento, mortalidade, Swedish Two-County Trial, detecção precoce, RSNA, Radiology, screening

---

### REF_INCA

**Título:** Estimativa 2023: Incidência de Câncer no Brasil
**Autores:** Instituto Nacional de Câncer (INCA)  
**Ano:** 2022  
**Fonte:** Instituto Nacional de Câncer José Alencar Gomes da Silva, Rio de Janeiro

**Resumo:**  
Relatório oficial do INCA com estimativas de incidência e mortalidade por câncer no Brasil para o biênio 2023–2024. Apresenta dados epidemiológicos por tipo de câncer, sexo, faixa etária e região geográfica. O câncer de mama é apontado como o tipo mais incidente entre mulheres brasileiras (excluindo tumores de pele não melanoma), com estimativa de 73.610 casos novos para 2023, representando uma taxa de incidência de 41,89 casos por 100 mil mulheres.

**Contribuição principal:**  
Referência oficial para dados epidemiológicos do câncer de mama no Brasil. Fundamenta a seção 2.7 do TCC ao citar os dados do INCA sobre incidência nacional.

**Aplicação no TCC:**  
- Seção 2.7 (Câncer de Mama) — citado como `[REF_INCA]`

**Palavras-chave:**  
INCA, câncer de mama, epidemiologia, incidência, Brasil, saúde pública, rastreamento

---

### REF_AI_MEDICAL

**Título:** High-performance medicine: the convergence of human and artificial intelligence  
**Autores:** Eric J. Topol  
**Ano:** 2019  
**Fonte:** *Nature Medicine*, vol. 25, n. 1, pp. 44–56  
**DOI:** 10.1038/s41591-018-0300-7

**Resumo:**  
Revisão abrangente sobre a aplicação de Inteligência Artificial na medicina, com foco em deep learning para diagnóstico por imagem. Discute o desempenho de modelos de IA em radiologia, patologia, dermatologia e oftalmologia, demonstrando que sistemas de deep learning podem atingir ou superar o desempenho de especialistas em tarefas específicas. Aborda questões de interpretabilidade, viés algorítmico, regulamentação e o papel da IA como ferramenta de suporte — não substituição — ao médico.

**Contribuição principal:**  
Referência central para posicionar a IA como ferramenta de suporte ao diagnóstico médico. Fundamenta as seções 2.8 e 2.9 do TCC sobre mamografia e IA aplicada ao diagnóstico.

**Aplicação no TCC:**  
- Seção 2.8 (Mamografia) — citado como `[REF_AI_MEDICAL]`  
- Seção 2.9 (Inteligência Artificial Aplicada ao Diagnóstico) — citado como `[REF_AI_MEDICAL]`

**Palavras-chave:**  
IA médica, diagnóstico por imagem, deep learning, radiologia, suporte clínico, interpretabilidade, Nature Medicine
