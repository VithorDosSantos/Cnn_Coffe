# Glossário detalhado dos termos novos

Material de estudo da equipe (Vithor dos Santos, Murilo Pantoja e João Felipe). Explica os termos que aparecem **em laranja nos slides**, ou seja, os que provavelmente não foram vistos em aula.

Cada termo segue o mesmo formato:
- **O que é:** a definição curta.
- **Como funciona:** o mecanismo, sem matemática pesada.
- **No nosso trabalho:** onde aparece e com quais números.
- **Se perguntarem:** uma resposta pronta, de 1 ou 2 frases.

---

## 1. Arquitetura (EfficientNet)

### Escalonamento composto (*compound scaling*)
- **O que é:** a principal inovação da EfficientNet. Em vez de aumentar só uma dimensão da rede, ela aumenta **profundidade, largura e resolução ao mesmo tempo**, na proporção certa.
- **Como funciona:** antes, para melhorar uma CNN, aumentava-se uma coisa só: mais camadas (ResNet-50 → ResNet-152), mais canais por camada (Wide ResNet) ou imagens maiores. Os autores mostraram que o ganho satura rápido assim. A EfficientNet controla as três com **um único coeficiente φ**:
  - profundidade × 1,2^φ;
  - largura × 1,1^φ;
  - resolução × 1,15^φ.

  A restrição α · β² · γ² ≈ 2 faz cada aumento de φ **dobrar aproximadamente o custo** de processamento.
- **Intuição:** uma imagem maior tem mais detalhes. Para aproveitá-los, a rede precisa de mais camadas (para "enxergar" regiões maiores) e de mais canais (para representar mais tipos de padrão).
- **No nosso trabalho:** a B1 é a B0 com profundidade ×1,1 e resolução 240 (largura igual).
- **Se perguntarem:** *"Em vez de só aprofundar a rede, como a ResNet, a EfficientNet escala profundidade, largura e resolução juntas, com um único coeficiente."*

### NAS (Neural Architecture Search, busca de arquitetura neural)
- **O que é:** um método em que **um algoritmo projeta a rede**, em vez de uma pessoa.
- **Como funciona:** o algoritmo testa muitas combinações (tipos de bloco, tamanhos de filtro, número de camadas) e escolhe a que dá o melhor equilíbrio entre **acerto e custo**.
- **No nosso trabalho:** a **EfficientNet-B0** foi encontrada por NAS (no mesmo espaço de busca da MnasNet). As versões B1 a B7 são a B0 aumentada com o escalonamento composto.
- **Se perguntarem:** *"A B0 não foi desenhada à mão: veio de uma busca automática que otimizou acurácia e custo; a B1 é ela escalonada."*

### MBConv (*Mobile Inverted Bottleneck Convolution*)
- **O que é:** o **bloco que se repete** dentro da EfficientNet: 23 vezes na B1 e 16 na B0. Ele veio da MobileNetV2.
- **Como funciona, em 5 passos:**
  1. **Expansão 1×1:** multiplica os canais por 6 (o "6" de MBConv6), para ter espaço para representar mais padrões;
  2. **Convolução depthwise k×k:** filtra cada canal separadamente (ver abaixo);
  3. **Squeeze-and-Excitation:** dá um peso para cada canal (ver abaixo);
  4. **Projeção 1×1:** reduz os canais de volta, sem função de ativação ("linear"), para não perder informação ao comprimir;
  5. **Atalho residual:** soma a entrada na saída.
- **Por que "invertido":** num bloco "gargalo" clássico (ResNet), o meio é **estreito**; no MBConv, o meio é **largo** (expande e depois comprime).
- **No nosso trabalho:** 7 estágios de MBConv, com filtros 3×3 ou 5×5 e de 16 a 320 canais.
- **Se perguntarem:** *"É o bloco básico: expande os canais, aplica uma convolução depthwise, o Squeeze-and-Excitation, projeta de volta e soma a entrada pelo atalho residual."*

### Convolução depthwise
- **O que é:** uma convolução que aplica **um filtro separado em cada canal**, sem misturar os canais.
- **Como funciona:** numa convolução comum, cada filtro olha **todos os canais de uma vez**. Na depthwise, o canal 1 tem o seu filtro, o canal 2 tem o seu, e assim por diante. A mistura entre canais fica para a convolução 1×1 seguinte. Juntas, as duas formam a chamada **convolução separável**.
- **A conta (vale decorar):** para ir de 144 a 144 canais com filtro 3×3:
  - convolução comum: 3 · 3 · 144 · 144 ≈ **186 mil** multiplicações por pixel;
  - depthwise 3 · 3 · 144 ≈ 1,3 mil, mais a 1×1 com 144 · 144 ≈ 20,7 mil, dá **≈ 22 mil** no total;
  - ou seja, cerca de **8× menos contas**, com desempenho parecido.
- **No nosso trabalho:** é o que torna a EfficientNet leve o suficiente para treinar na T4 gratuita do Colab.
- **Se perguntarem:** *"Usa um filtro por canal em vez de misturar todos; com a 1×1 depois, faz cerca de 8 vezes menos contas."*

### Squeeze-and-Excitation (SE)
- **O que é:** um mecanismo de **atenção por canal**: a rede aprende quais canais importam para cada imagem.
- **Como funciona:**
  1. **Squeeze (espremer):** resume cada canal num único número, a média de todos os pixels dele (*Global Average Pooling*);
  2. **Excitation (excitar):** esse vetor passa por duas camadas densas pequenas e uma sigmoide, que gera **um peso entre 0 e 1 para cada canal**;
  3. **Reponderação:** multiplica cada canal pelo seu peso. Os canais úteis são reforçados e os inúteis, abafados.
- **Analogia:** um equalizador de som que aumenta as frequências importantes daquela música e baixa as outras.
- **No nosso trabalho:** está em todos os blocos MBConv. Num exemplo hipotético, canais que respondem a manchas alaranjadas podem ser reforçados em imagens de ferrugem.
- **Se perguntarem:** *"Resume cada canal num número, calcula um peso de 0 a 1 para ele e multiplica: é uma atenção que destaca os canais importantes para aquela imagem."*

### Swish (SiLU)
- **O que é:** a **função de ativação** da EfficientNet: f(x) = x · sigmoide(x).
- **Como funciona:** parece a ReLU (zero para negativos grandes e linear para positivos), mas é **suave**: não tem "quina" no zero e deixa passar um pouco dos valores negativos pequenos. Isso costuma ajudar o treino de redes profundas.
- **No nosso trabalho:** usada após a expansão e após a depthwise, dentro de cada MBConv.
- **Se perguntarem:** *"É uma ativação parecida com a ReLU, porém suave: x vezes a sigmoide de x."*

### Atalho residual (*skip connection*) e drop connect
- **O que é:**
  - **atalho residual:** **soma a entrada do bloco na saída**. O bloco só precisa aprender "o que mudar", e não refazer tudo;
  - **drop connect** (na EfficientNet, também chamado de *stochastic depth*): durante o treino, **desliga o bloco ao acaso** e deixa passar só o atalho.
- **Como funciona:** o atalho cria um caminho direto para a informação e para o gradiente, o que facilita treinar redes profundas (a ideia vem da ResNet). Ele só existe quando entrada e saída têm o mesmo formato. O drop connect funciona como um *dropout* de blocos inteiros: força a rede a não depender demais de um bloco específico, reduzindo overfitting.
- **No nosso trabalho:** presentes em todos os MBConv em que entrada e saída têm o mesmo tamanho.
- **Se perguntarem:** *"O atalho soma a entrada na saída, o que facilita treinar redes profundas; o drop connect desliga blocos ao acaso no treino, como regularização."*

### GAP (*Global Average Pooling*)
- **O que é:** uma camada que tira a **média de cada canal** do último mapa.
- **Como funciona:** o topo da B1 gera um mapa de **8×8 com 1.280 canais**. O GAP transforma cada canal 8×8 num único número (a média), e assim saem **1.280 números**, que vão para a camada densa final.
- **Por que não "achatar" (*flatten*)?** O flatten geraria 8 × 8 × 1.280 = 81.920 números e muito mais parâmetros, com mais risco de overfitting. O GAP é compacto.
- **No nosso trabalho:** é a primeira camada do classificador novo: **GAP → Dropout 0,3 → Dense de 5 classes**, com 6.405 parâmetros (1.280 × 5 + 5).
- **Se perguntarem:** *"Faz a média de cada um dos 1.280 canais do último mapa, gerando um vetor de 1.280 números para o classificador."*

---

## 2. Dados

### Vazamento de dados (*data leakage*)
- **O que é:** quando uma informação do **teste (ou da validação) "vaza" para o treino**, e o resultado parece melhor do que é.
- **Como funciona:** se dois recortes da **mesma folha** caem um no treino e outro no teste, o modelo pode acertar no teste porque **reconhece a folha** (a mesma iluminação, textura e fundo), e não porque aprendeu a doença. O número sai inflado e não vale no mundo real.
- **No nosso trabalho:** a divisão oficial dos autores tinha **286 folhas** com recortes em mais de um conjunto. A nossa tem **0**.
- **Se perguntarem:** *"É quando o modelo vê no treino algo do teste, como recortes da mesma folha, e o resultado fica otimista. Dividimos por folha para evitar."*

### StratifiedGroupKFold
- **O que é:** uma função do scikit-learn que divide os dados respeitando **duas regras ao mesmo tempo**.
- **Como funciona:**
  - **Group:** cada **grupo** (no nosso caso, cada folha) vai **inteiro** para um só pedaço; uma folha nunca é partida;
  - **Stratified:** tenta manter a **proporção das classes** igual em todos os pedaços.

  Ela divide os grupos em **K pedaços (folds)**. Usamos K = 20 e distribuímos assim: 3 para teste (15%), 3 para validação (15%) e 14 para treino (70%).
- **No nosso trabalho:** os grupos foram montados pelo número da folha no nome do arquivo, unidos às imagens duplicadas. Resultado: 1.916 / 388 / 418 imagens. Por manter folhas inteiras, a proporção ficou aproximada (a classe saudável tem 9,0% / 9,0% / 11,5%).
- **Se perguntarem:** *"Divide mantendo cada folha inteira num só conjunto e tentando preservar a proporção das classes."*

---

## 3. Métricas e avaliação

### F1 macro
- **O que é:** a **média do F1 de cada classe**, com o mesmo peso para todas.
- **Como funciona:**
  - **precisão** = dos que o modelo chamou de "ferrugem", quantos eram ferrugem;
  - **recall** = das ferrugens reais, quantas o modelo achou;
  - **F1** = combinação das duas (média harmônica): só é alto se as duas forem altas;
  - **"macro"** = calcula o F1 de cada classe e tira a média simples. Uma classe pequena (saudável, 256 imagens) pesa o mesmo que uma grande (ferrugem, 991).
- **Por que não a acurácia:** a acurácia é dominada pelas classes grandes. Um modelo que errasse quase toda a classe saudável ainda teria acurácia alta.
- **No nosso trabalho:** é a **métrica principal e a regra de seleção**. Base congelada 0,903 → estratégia A 0,950.
- **Se perguntarem:** *"É a média do F1 de cada classe, todas com o mesmo peso; com classes desbalanceadas (3,9:1), não deixa a ferrugem dominar a nota."*

### Balanced accuracy
- **O que é:** a **média do recall de cada classe**.
- **Como funciona:** mede, em média, que fração de cada classe o modelo acerta. Como o F1 macro, dá o mesmo peso a todas as classes.
- **No nosso trabalho:** base congelada 0,914 → A 0,946 / B 0,952. Serve para confirmar o F1 macro.
- **Se perguntarem:** *"É a média dos acertos por classe; não é afetada pelo desbalanceamento."*

### Intervalo de confiança (IC) 95% por bootstrap
- **O que é:** uma **margem de erro** para a métrica.
- **Como funciona:** a validação tem só 388 imagens; com outras 388, o F1 seria um pouco diferente. O **bootstrap** simula isso:
  1. sorteia 388 imagens **com reposição** (algumas repetem, outras ficam de fora);
  2. calcula o F1 nesse sorteio;
  3. repete **1.000 vezes**;
  4. o IC 95% é a faixa que contém 95% desses resultados.
- **IC pareado:** para comparar dois modelos, usa **as mesmas imagens sorteadas** nos dois e calcula a **diferença** a cada vez. Se a faixa da diferença **não inclui zero**, o ganho é real.
- **No nosso trabalho:**
  - F1 da base congelada = 0,903 (IC 0,870–0,934);
  - A − congelada = +0,047 (IC +0,016 a +0,080): **ganho real**;
  - B − A = +0,002 (IC −0,015 a +0,018): **inclui zero, é um empate**.
- **Se perguntarem:** *"Reamostramos a validação mil vezes para estimar a variação da métrica; o IC pareado mostrou que o fine-tuning melhora de verdade e que A e B empatam."*

### *Domain shift* (mudança de domínio)
- **O que é:** a diferença entre os **dados em que o modelo foi treinado** e os **dados do mundo real** em que ele será usado.
- **Como funciona:** nosso modelo viu **recortes** de lesões, quase todos com fundo branco ou de folha. Uma foto de celular no campo (folha inteira, sol, sombra, várias doenças juntas) é diferente, e o desempenho pode cair.
- **No nosso trabalho:** citado nas limitações. A imagem externa (folha inteira com ferrugem) foi acertada, mas é um caso só.
- **Se perguntarem:** *"É quando os dados reais diferem dos de treino; nosso modelo usa recortes, e para fotos de campo precisaria de uma etapa que localize as lesões."*

---

## 4. Treino

### Pesos de classe (*class weights*)
- **O que é:** fazer os **erros nas classes pequenas pesarem mais** no treino.
- **Como funciona:** cada classe recebe um peso = total de imagens ÷ (número de classes × imagens daquela classe). A classe saudável (pequena) recebe peso ~2,2 e a ferrugem (grande) ~0,5. Assim, errar uma folha saudável "custa" mais para a rede.
- **No nosso trabalho:** usado nas três condições, combinando com a escolha do F1 macro.
- **Se perguntarem:** *"Compensa o desbalanceamento: erros nas classes com poucas imagens contam mais na função de perda."*

### Early stopping (parada antecipada) e checkpoint
- **O que é:** duas peças que trabalham juntas na regra de seleção:
  - **early stopping:** **para o treino automaticamente** quando a métrica de validação deixa de melhorar;
  - **checkpoint** (`ModelCheckpoint`): a cada época, **salva os pesos se o F1 de validação for o melhor até ali**. No fim do treino, o notebook recarrega esse arquivo.
- **Como funciona:** a cada época, o early stopping olha o F1 macro de validação. Se ele não melhora por **4 épocas seguidas** (a "paciência"), o treino para. Independentemente de parar ou não, quem garante que ficamos com a melhor época é o **checkpoint**.
- **Por que serve:** evita treinar demais e **decorar** o treino (overfitting), e economiza tempo.
- **No nosso trabalho:**
  - **base congelada:** rodou **as 20 épocas** (o teto). A melhor foi a 17, e só as épocas 18, 19 e 20 vieram sem melhora (3 < 4), então **o early stopping não disparou**. A época 17 foi guardada pelo **checkpoint**;
  - **estratégia A:** aqui o early stopping **disparou**: melhor época 6, parou na 10.
- **Cuidado na fala:** não digam que o early stopping "escolheu" a época 17 da base congelada. Quem a guardou foi o checkpoint.
- **Se perguntarem:** *"Para o treino quando o F1 de validação para de melhorar por 4 épocas e restaura os pesos da melhor época."*

### BatchNorm congelada
- **O que é:** manter **travadas** as camadas de *Batch Normalization* da rede pré-treinada, inclusive no fine-tuning.
- **Como funciona:** a BatchNorm normaliza os valores dentro da rede usando **médias e desvios** aprendidos no ImageNet. No treino, ela normalmente recalcularia essas médias a cada lote. Com lotes de só **32 imagens**, essas médias ficariam instáveis e "estragariam" o que foi pré-treinado. Por isso a base é chamada com `training=False` e as camadas de BN ficam com `trainable=False`.
- **No nosso trabalho:** em todas as condições. É a recomendação oficial do Keras para fine-tuning da EfficientNet.
- **Se perguntarem:** *"Com batch de 32, recalcular as médias da BatchNorm seria instável e destruiria o pré-treino; por isso mantemos as estatísticas do ImageNet."*

---

## 5. Fine-tuning

### Descongelamento progressivo (*gradual unfreezing*)
- **O que é:** destravar a rede **aos poucos**, das últimas camadas para as primeiras, em vez de tudo de uma vez.
- **Como funciona:** as últimas camadas são as mais específicas do ImageNet (objetos); as primeiras detectam coisas genéricas (bordas e cores) e já servem para folhas. Então começa-se pelo fim e vão sendo liberadas mais camadas, com **learning rate cada vez menor**.
- **No nosso trabalho:** é a **estratégia B**, em 3 etapas:
  - etapa 1: estágio 7 + topo, lr 1e-4;
  - etapa 2: estágios 5 a 7, lr 3e-5;
  - etapa 3: a rede inteira, lr 1e-5.

  Ela empatou com a A (0,952 × 0,950), mas levou 76% mais tempo.
- **Se perguntarem:** *"Libera a rede em etapas, do fim para o começo, diminuindo o learning rate, para adaptar mais sem destruir o pré-treino."*

### *Catastrophic forgetting* (esquecimento catastrófico)
- **O que é:** quando uma rede pré-treinada, ao ser ajustada para uma nova tarefa, **"esquece" o que sabia** e fica pior.
- **Como funciona:** se o learning rate é grande, ou se a rede inteira é ajustada de uma vez, os pesos bons do ImageNet são alterados demais logo no início, quando o classificador novo ainda erra muito.
- **Como evitamos:**
  - treinamos primeiro só o classificador (base congelada);
  - usamos learning rate **10 a 100 vezes menor** no fine-tuning (1e-4 a 1e-5, contra 1e-3);
  - na estratégia B, liberamos a rede aos poucos;
  - mantivemos a BatchNorm congelada.
- **Se perguntarem:** *"É a rede perder o conhecimento do pré-treino por ajustes grandes demais; evitamos com learning rate pequeno e descongelando em etapas."*

---

## 6. Explicabilidade

### Grad-CAM (*Gradient-weighted Class Activation Mapping*)
- **O que é:** uma técnica que gera um **mapa de calor** mostrando quais regiões da imagem mais pesaram na decisão do modelo.
- **Como funciona:**
  1. pega a **última camada convolucional**: a `top_activation`, um mapa 8×8 com 1.280 canais;
  2. escolhe uma classe (a prevista);
  3. calcula o **gradiente**: o quanto cada canal aumenta a nota dessa classe. Canais importantes recebem peso alto;
  4. soma os canais ponderados pelos pesos e zera os valores negativos;
  5. amplia o mapa de 8×8 para 240×240 e pinta sobre a foto (vermelho = mais importante).
- **No nosso trabalho:**
  - **falso saudável corrigido:** a base congelada olhava o tecido ao redor da pústula; depois do fine-tuning, A e B olham **a pústula** e acertam com 1,00;
  - **erros persistentes:** o mapa está **na lesão**, então é ambiguidade de sintoma ou de rótulo, e não atalho.
- **Limitação:** o mapa 8×8 é grosseiro (cada célula cobre ~30×30 pixels): mostra a **região**, não o detalhe.
- **Se perguntarem:** *"Mostra onde o modelo olhou: usa o gradiente da classe prevista na última camada convolucional para gerar um mapa de calor sobre a imagem."*

### top_activation
- **O que é:** o **nome, no Keras, da última camada** da EfficientNetB1 antes do classificador.
- **Detalhe:** é a ativação (Swish) depois da convolução 1×1 do topo. A saída é **8×8×1.280**. É a camada que usamos no Grad-CAM, porque é a última que ainda guarda **informação espacial** (onde as coisas estão); depois dela, o GAP faz a média e a posição se perde.
- **Se perguntarem:** *"É a última camada convolucional da B1, com saída 8×8×1.280; a escolhemos para o Grad-CAM porque ainda tem informação de posição."*

---

## 7. Termos de apoio (podem aparecer nas perguntas)

| Termo | Explicação curta |
|---|---|
| **ImageNet** | Banco de ~1,2 milhão de fotos de 1.000 tipos de objeto; a EfficientNet foi pré-treinada nele. |
| **Logit** | A "nota" que a rede dá a cada classe antes do softmax. No Grad-CAM usamos o logit para não saturar quando a confiança é 100%. |
| **Softmax** | Transforma os logits em probabilidades que somam 1 (o "score" de cada previsão). |
| **Dropout** | No treino, desliga ao acaso 30% das conexões do classificador, para evitar que a rede decore. |
| **Learning rate** | O tamanho do passo de ajuste dos pesos. Usamos 1e-3 na base congelada e de 1e-4 a 1e-5 no fine-tuning. |
| **Adam** | O otimizador: o algoritmo que ajusta os pesos, adaptando o passo de cada um. |
| **Data augmentation** | Variações das fotos no treino (virar, girar, aproximar, mudar o contraste) para a rede ver mais exemplos. Nunca aplicado na validação nem no teste. |
| **pHash** | Uma "impressão digital" da imagem usada para achar fotos quase iguais (encontramos 2 pares de duplicatas). |
| **sha256** | Um código de verificação de arquivo; mostrou que o zip do DOI é o publicado, mas está truncado. |
| **Seed** | O número que fixa o sorteio aleatório, para os resultados poderem ser repetidos. |
| **Holdout** | Separar os dados uma vez em treino, validação e teste (no nosso caso, 70/15/15). |
