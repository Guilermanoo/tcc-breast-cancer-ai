## 2.4 Redes Neurais Convolucionais (CNNs)

As Redes Neurais Convolucionais (Convolutional Neural Networks – CNNs) representam uma das principais arquiteturas utilizadas em tarefas de Visão Computacional, sendo consideradas o estado da arte para diversos problemas de classificação, segmentação e detecção de imagens. Inspiradas na organização do córtex visual biológico, essas redes utilizam camadas convolucionais que aplicam filtros matemáticos (*kernels*) sobre a matriz de pixels da imagem, permitindo a extração automática de características relevantes. [REF_CNN]

A operação de convolução permite que a rede apresente duas propriedades fundamentais: a **invariância à translação**, que corresponde à capacidade de reconhecer um padrão independentemente de sua posição na imagem, e a **localidade espacial**, responsável por capturar correlações entre pixels vizinhos e identificar estruturas visuais importantes. [REF_CNN]

O pipeline tradicional de uma CNN é composto pela alternância entre camadas convolucionais, funções de ativação não lineares, como a ReLU (*Rectified Linear Unit*), e camadas de subamostragem (*pooling*), finalizando com camadas totalmente conectadas (*fully connected*) responsáveis pela classificação da imagem. [REF_CNN]

Dessa forma, as CNNs são capazes de aprender automaticamente padrões hierárquicos presentes nas imagens, dispensando a necessidade de extração manual de características. Essa capacidade tornou essa arquitetura amplamente empregada em aplicações médicas, incluindo classificação de mamografias, tomografias computadorizadas, radiografias e exames de ressonância magnética. [REF_TRANSFER_REVIEW]

## 2.5 A Arquitetura ResNet50

O aumento da profundidade das redes neurais convolucionais trouxe ganhos significativos de desempenho, mas também introduziu problemas como o desapareciomento (*vanishing gradient*) e a explosão (*exploding gradient*) do gradiente durante o treinamento, dificultando o treinamento de modelos muito profundos durante a etapa de retropropagação (*backpropagation*). [REF_RESNET]

Para mitigar essa limitação, a arquitetura **ResNet50** (*Residual Network*) introduz o conceito de **conexões residuais** (*skip connections* ou *shortcut connections*), permitindo que parte da informação seja propagada diretamente entre camadas não consecutivas. [REF_RESNET]

Matematicamente, em vez de forçar o aprendizado direto de um mapeamento \(H(x)\), cada bloco residual aprende apenas uma função residual \(F(x)\), definida por:

$$
F(x)=H(x)-x
$$

Nesse mecanismo, o sinal de entrada \(x\) é somado diretamente à saída do bloco convolucional, permitindo que o gradiente seja propagado de forma mais estável até as camadas iniciais da rede, tornando o treinamento de arquiteturas profundas mais estável e eficiente. [REF_RESNET]

A ResNet50 organiza-se estruturalmente em blocos do tipo **Bottleneck**, compostos por convoluções \(1\times1\), \(3\times3\) e novamente \(1\times1\). Essa estratégia reduz o número de parâmetros e o custo computacional, mantendo elevada capacidade de representação das características extraídas. [REF_RESNET]

Em outras palavras, a rede passa a aprender apenas as diferenças necessárias para melhorar a representação da entrada, tornando o treinamento mais estável, eficiente e adequado para tarefas complexas de classificação de imagens médicas. [REF_RESNET]

## 2.6 Transfer Learning

O aprendizado por transferência (*Transfer Learning*) consiste no reaproveitamento de um modelo previamente treinado em uma determinada tarefa como ponto de partida para a resolução de um novo problema relacionado. Essa estratégia reduz o custo computacional do treinamento e melhora a capacidade de generalização do modelo em cenários com quantidade limitada de dados. [REF_TRANSFER]

No contexto do diagnóstico por imagem, treinar uma rede neural profunda completamente do zero exige grandes volumes de dados rotulados e alto poder computacional, tornando essa abordagem pouco viável em muitos projetos acadêmicos e aplicações médicas. [REF_TRANSFER_REVIEW]

Assim, utiliza-se uma arquitetura previamente treinada em um dataset generalista de larga escala, como o **ImageNet**, que contém milhões de imagens distribuídas em milhares de categorias diferentes. Durante esse treinamento inicial, a rede aprende características visuais universais, como bordas, texturas, curvas e formas geométricas, que podem ser reutilizadas em novas aplicações. [REF_IMAGENET]

Na etapa de adaptação, as camadas iniciais do modelo permanecem preservadas (*backbone congelado*), enquanto as camadas superiores são ajustadas para aprender padrões específicos do novo domínio, como alterações morfológicas presentes em mamografias. [REF_TRANSFER]

Neste trabalho será utilizada a arquitetura **ResNet50 pré-treinada no ImageNet**, permitindo reutilizar características visuais previamente aprendidas e adaptá-las ao dataset RSNA para a tarefa de classificação binária do câncer de mama. [REF_METODOLOGIA_RSNA]

## 2.7 Câncer de Mama

O câncer de mama constitui um dos principais desafios de saúde pública mundial, figurando entre as neoplasias malignas de maior incidência e uma das principais causas de mortalidade entre mulheres. [REF_CANCER]

A doença caracteriza-se pela proliferação descontrolada de células epiteliais presentes nos ductos ou lóbulos mamários, podendo evoluir para formas invasivas quando não diagnosticada precocemente. [REF_CANCER]

Segundo o Instituto Nacional de Câncer (INCA), milhares de novos casos são registrados anualmente no Brasil, tornando essa patologia um importante problema de saúde pública e justificando investimentos em estratégias de rastreamento e diagnóstico precoce. [REF_INCA]

Além do impacto clínico, o câncer de mama apresenta consequências econômicas e sociais significativas, afetando diretamente a qualidade de vida das pacientes, aumentando os custos hospitalares e exigindo políticas públicas voltadas para prevenção, rastreamento e tratamento. [REF_CANCER]

## 2.8 Mamografia

A mamografia consiste em um exame radiográfico de baixa dose utilizado como principal método de rastreamento do câncer de mama. Sua elevada sensibilidade permite identificar microcalcificações, assimetrias e distorções arquiteturais antes mesmo do surgimento dos sintomas clínicos, aumentando significativamente as chances de diagnóstico precoce. [REF_MAMMOGRAPHY]

A identificação antecipada de lesões malignas possibilita tratamentos menos invasivos e está diretamente relacionada à redução da mortalidade associada à doença. [REF_MAMMOGRAPHY]

Entretanto, a interpretação das mamografias representa um desafio para os radiologistas devido à sobreposição de estruturas glandulares, à alta densidade mamária e à presença de alterações sutis que podem passar despercebidas durante a análise humana. Esses fatores podem resultar em falsos positivos ou falsos negativos, impactando diretamente a qualidade do diagnóstico. [REF_MAMMOGRAPHY]

Nesse contexto, técnicas baseadas em Inteligência Artificial surgem como ferramentas capazes de auxiliar especialistas durante a análise das imagens, funcionando como uma segunda leitura computacional e contribuindo para aumentar a confiabilidade do processo diagnóstico. [REF_AI_MEDICAL]

## 2.9 Inteligência Artificial Aplicada ao Diagnóstico

A aplicação de sistemas baseados em Inteligência Artificial na medicina tem crescido significativamente nos últimos anos, especialmente em tarefas relacionadas ao diagnóstico por imagem. Esses sistemas atuam como ferramentas de suporte à decisão clínica, fornecendo uma segunda análise capaz de complementar a avaliação realizada pelo especialista. [REF_AI_MEDICAL]

Modelos baseados em Deep Learning são capazes de analisar milhões de pixels simultaneamente, identificando padrões, assimetrias, microcalcificações e distorções arquiteturais que poderiam passar despercebidas durante uma análise convencional. [REF_AI_MEDICAL]

Diversos estudos demonstram que arquiteturas profundas, como ResNet, EfficientNet, DenseNet e ConvNeXt, apresentam desempenho comparável ao de especialistas em tarefas de classificação de mamografias quando treinadas em grandes bases de dados. [REF_RSNA_CHALLENGE]

Entretanto, o objetivo da Inteligência Artificial não é substituir o profissional de saúde, mas atuar como uma ferramenta de apoio, reduzindo a variabilidade entre observadores, aumentando a acurácia diagnóstica e otimizando o fluxo de triagem em programas de rastreamento do câncer de mama. [REF_AI_MEDICAL]

Além disso, a utilização de métodos de Inteligência Artificial Explicável (*Explainable Artificial Intelligence – XAI*), como o Grad-CAM, permite visualizar as regiões da imagem que mais contribuíram para a decisão do modelo, aumentando a interpretabilidade e a confiança na utilização dessas tecnologias em ambientes clínicos. [REF_GRADCAM_AMEEN]

## 2.10 Trabalhos Relacionados

O desenvolvimento de modelos preditivos aplicados à mamografia digital avançou significativamente com a disponibilização pública de bases de dados de grande escala. Nesse contexto, o dataset **RSNA Screening Mammography Breast Cancer Detection** consolidou-se como uma das principais referências para pesquisas envolvendo Inteligência Artificial aplicada ao diagnóstico do câncer de mama. Segundo Trivedi et al., essa base reúne exames provenientes de instituições dos Estados Unidos e da Austrália, superando limitações presentes em conjuntos de dados anteriores, como baixa quantidade de amostras, pouca diversidade populacional e reduzida representatividade da prática clínica real. [REF_RSNA_DATASET]

O desempenho dos modelos treinados com essa base foi analisado retrospectivamente por Chen et al., que demonstraram que as melhores soluções submetidas à competição alcançaram resultados próximos ao desempenho de radiologistas especialistas. Além disso, o estudo mostrou que arquiteturas organizadas em **ensembles** apresentaram desempenho superior ao de modelos individuais, reduzindo erros sistemáticos e aumentando a robustez das classificações, embora ainda tenham sido observadas diferenças de desempenho entre determinados grupos demográficos. [REF_RSNA_CHALLENGE]

Em relação à comparação entre arquiteturas modernas, Hasan realizou um estudo utilizando os modelos ConvNeXt-small e EfficientNetV2-S aplicados ao mesmo repositório. Após um pipeline robusto de pré-processamento, o autor verificou que a ConvNeXt alcançou uma Área Sob a Curva (AUC) de 94,33%, superando a EfficientNet em todos os critérios avaliados. Os resultados sugerem que arquiteturas convolucionais modernas, inspiradas em conceitos introduzidos pelos Transformers, apresentam maior capacidade para extrair padrões texturais complexos presentes em mamografias. [REF_CONVNEXT]

Outra abordagem relevante foi apresentada por Abdikenov et al., que propuseram uma estratégia baseada em múltiplas vistas (*multi-view*). O método combina simultaneamente informações provenientes das quatro incidências radiológicas padrão de cada paciente — Crânio-Caudal (CC) e Médio-Lateral Oblíqua (MLO) das duas mamas. Os experimentos demonstraram que essa integração espacial reduz significativamente a ocorrência de falsos negativos quando comparada à análise isolada de cada imagem, permitindo ao modelo considerar relações anatômicas bilaterais durante o processo de classificação. [REF_MULTIVIEW]

No âmbito da competição oficial do RSNA, a solução vencedora desenvolvida por Nguyen evidenciou que a qualidade do pipeline de pré-processamento pode ser tão importante quanto a escolha da arquitetura da rede neural. O método empregou uma rede YOLOX para extrair automaticamente a Região de Interesse (ROI) da mama e remover artefatos presentes no fundo da imagem. Em seguida, foram aplicadas validação cruzada estratificada em quatro *folds*, técnicas de *pseudo-labeling* e um *ensemble* ponderado formado por arquiteturas EfficientNet e ConvNeXt. Para lidar com o forte desbalanceamento entre as classes, a solução utilizou a função de perda **Focal Loss**, direcionando maior atenção aos exemplos mais difíceis durante o treinamento. [REF_WINNER_PIPELINE]

Abordagens híbridas também vêm demonstrando resultados promissores. Garza-Abdala et al. desenvolveram um framework que combina características extraídas por Deep Learning, utilizando ConvNeXtV1-small, com atributos radiômicos tradicionais obtidos matematicamente a partir das imagens. Validado externamente no dataset TecSalud, do México, o estudo mostrou que essa combinação aumenta a capacidade de generalização do modelo e melhora sua robustez clínica, ampliando sua aplicabilidade para diferentes populações e cenários de diagnóstico. [REF_RADIOMICS]

Apesar dos elevados índices de desempenho apresentados pelas redes neurais, o forte desbalanceamento existente no dataset RSNA continua sendo um dos principais desafios metodológicos. Chakraborty identificou que aproximadamente 97,9% dos exames pertencem à classe negativa. Em seus experimentos, verificou que a utilização da função de perda Binary Cross Entropy (BCE) convencional tende a favorecer excessivamente a classe majoritária, comprometendo a identificação dos casos positivos. Como alternativa, o autor destaca o uso de versões ponderadas da BCE e a adoção do **F1-score Probabilístico (pF1)** como métricas mais adequadas para avaliação em cenários altamente desbalanceados. [REF_PF1]

Além do desempenho estatístico, aspectos relacionados à equidade e ao viés algorítmico também vêm recebendo crescente atenção. Kundu et al. submeteram modelos treinados no RSNA a testes de justiça algorítmica e análise de *drift* temporal, identificando redução de desempenho em determinados grupos definidos por idade e densidade mamária. Esses resultados evidenciam a importância de incorporar mecanismos de Inteligência Artificial Explicável (XAI), capazes de fornecer maior transparência sobre as regiões da imagem que influenciaram a decisão do modelo e de auxiliar na identificação de possíveis vieses durante sua utilização clínica. [REF_FAIRNESS]

De maneira geral, os trabalhos analisados demonstram que o sucesso de modelos aplicados à detecção do câncer de mama depende da integração de múltiplos fatores, incluindo um pipeline robusto de pré-processamento, estratégias para tratamento do desbalanceamento de classes, técnicas de aprendizado por transferência, arquiteturas modernas de Deep Learning e mecanismos de Inteligência Artificial Explicável. Essas evidências fundamentam as escolhas metodológicas adotadas neste trabalho, que utiliza a arquitetura ResNet50 pré-treinada no ImageNet, associada a um pipeline de processamento e avaliação baseado nas práticas mais consolidadas da literatura recente. [REF_RSNA_CHALLENGE] [REF_CONVNEXT]

## 2.11 Considerações da Revisão Bibliográfica

A revisão da literatura demonstra que a aplicação de Redes Neurais Convolucionais (CNNs), associada ao uso de técnicas de *Transfer Learning*, promoveu avanços significativos no diagnóstico auxiliado por computador em mamografias digitais. Os estudos analisados evidenciam que o desempenho desses modelos não depende apenas da arquitetura utilizada, mas também da construção de um pipeline robusto, capaz de realizar um pré-processamento adequado das imagens, tratar o desbalanceamento entre as classes e utilizar funções de perda apropriadas para esse cenário. [REF_TRANSFER_REVIEW]

Embora os trabalhos recentes apresentem elevados valores de acurácia, AUC e F1-score, a literatura também aponta desafios importantes relacionados à confiabilidade, à generalização e à interpretabilidade dos modelos de Deep Learning. A natureza de "caixa-preta" dessas arquiteturas limita a compreensão dos critérios utilizados durante o processo de classificação, fator especialmente relevante em aplicações médicas, nas quais a transparência das decisões possui impacto direto na confiança dos profissionais de saúde. [REF_GRADCAM_AMEEN]

Nesse contexto, métodos de Inteligência Artificial Explicável (Explainable Artificial Intelligence – XAI) surgem como ferramentas capazes de complementar a análise preditiva, permitindo visualizar as regiões da imagem que mais contribuíram para a decisão do modelo e facilitando a auditoria de possíveis vieses algorítmicos. [REF_GRADCAM_CAMURDAN]

Diante das evidências apresentadas, a proposta deste trabalho fundamenta-se na utilização da arquitetura ResNet50 pré-treinada no ImageNet, combinada a um pipeline de pré-processamento e treinamento inspirado nas práticas mais consolidadas da literatura recente. Além disso, será empregada a técnica Grad-CAM como mecanismo de interpretabilidade, buscando associar elevado desempenho na classificação de mamografias à transparência necessária para aplicações no contexto clínico. Dessa forma, a metodologia proposta procura integrar desempenho preditivo, robustez estatística e explicabilidade, alinhando-se às principais tendências observadas no estado da arte. [REF_TRANSFER_REVIEW] [REF_WINNER_PIPELINE] [REF_GRADCAM_AMEEN]
