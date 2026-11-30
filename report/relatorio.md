# Quem vai cancelar? Previsão probabilística de cancelamentos de reservas hoteleiras e política de overbooking por risco de Bayes

<p class="center">Projeto Final - Aprendizado de Máquina Supervisionado (Prof. Marcos M. Raimundo)<br>
Alícia Gonçalves Vieira - 219950<br>Lucca Pavanatti Duarte - 230555</p>

> **Resumo.** Usamos as 119.390 reservas de dois hotéis portugueses da base *Hotel Booking Demand* (Kaggle) para estimar a probabilidade de cancelamento no momento da reserva. Com partição temporal (treino 2015–2016, validação jan–abr/2017, teste mai–ago/2017) e remoção explícita de cinco atributos com vazamento, comparamos três famílias base (logística regularizada, CART e SVM RBF) e quatro ensembles (Bagging, Random Forest, AdaBoost e LightGBM). A hipótese registrada antes dos ensembles era que o erro é dominado por viés (e ruído), não por variância. Ela se confirmou. O Random Forest reduz em mais de 99% a variância da árvore profunda (ρ̂ ≈ 0,02), mas fica **abaixo** da logística no teste (ROC-AUC 0,839 contra 0,853), porque seu termo de viés² + ruído é maior. Só o gradient boosting supera a logística: ROC-AUC 0,862, ganho pareado de +0,009 (IC 95% [0,006; 0,011]). O ganho vem de interações de baixa ordem: com árvores-base de 2 folhas (modelo aditivo) o boosting empata com a logística. Após calibração isotônica (ECE 0,088 → 0,034), o limiar de Bayes $t^* = 2/3$ reduz o custo esperado em 27% frente a não fazer overbooking. Esse limiar coincide com o ótimo empírico escolhido na validação (0,67).

## 1. Contextualização do problema, checagem e sanidade dos dados

### 1.1 Domínio e pergunta

Cancelamentos são o principal fator de incerteza na gestão de receita (*revenue management*) hoteleira. Na base estudada, 37% das reservas são canceladas. Os hotéis respondem com **overbooking**: vendem mais quartos do que têm, apostando que parte das reservas não se concretiza. A decisão é tomada reserva a reserva e tem custos assimétricos:

* **Falso negativo (FN):** o modelo diz que o hóspede virá, ele cancela, e o quarto fica vazio. Perde-se a receita da estadia (custo normalizado $c_{FN}=1$).
* **Falso positivo (FP):** o modelo diz que a reserva será cancelada, o quarto é revendido e o hóspede aparece. É preciso realocá-lo (*walk*) num concorrente, pagar compensação e absorver dano reputacional. A literatura de revenue management estima esse custo entre 1,5 e 3 vezes a diária. Adotamos $c_{FP}=2$ e fazemos análise de sensibilidade.

**Pergunta de pesquisa.** Com as informações disponíveis no momento da reserva, qual família de modelos estima melhor $\eta(x)=P(Y=1\mid X=x)$, por qual mecanismo de erro, e qual regra de decisão minimiza o risco esperado da política de overbooking?

### 1.2 Formulação

Seja $\mathbf X\in\mathbb R^{N\times d}$ a matriz de atributos, com $N=118.563$ reservas após a limpeza e $d=25$ atributos brutos (16 numéricos e 9 categóricos). Após *log1p*, padronização e *one-hot*, a representação dos modelos lineares e do SVM tem $p=158$ colunas. O alvo é $\mathbf y\in\{0,1\}^N$, com $y_i=1$ se a reserva $i$ foi cancelada. Buscamos a regra $\delta:\mathcal X\to\{0,1\}$ ("revender/overbook" ou não) que minimiza o risco

$$R(\delta)=\mathbb E\big[L(\delta(X),Y)\big],\qquad L(1,0)=c_{FP},\; L(0,1)=c_{FN},\; L(0,0)=L(1,1)=0.$$

A regra de Bayes é $\delta^*(x)=\mathbb 1\{\eta(x)\,c_{FN}>(1-\eta(x))\,c_{FP}\}=\mathbb 1\{\eta(x)>t^*\}$, com $t^*=c_{FP}/(c_{FP}+c_{FN})=2/3$. O problema estatístico é estimar bem $\eta$, com boa ordenação e boa calibração. Por isso os modelos são ajustados por perdas próprias (log-verossimilhança Bernoulli ou equivalente) e a decisão vem por *plug-in*.

### 1.3 Dados e checagens de sanidade

**Fonte.** Kaggle, *Hotel Booking Demand* (jessemostipak), originalmente publicado por Antonio, Almeida & Nunes (2019, *Data in Brief*). A base tem 119.390 reservas com chegada entre jul/2015 e ago/2017, num *City Hotel* (Lisboa; 41,7% de cancelamento) e num *Resort Hotel* (Algarve; 27,8%), e 31 atributos além do alvo. A base passa folgadamente no "gate de sanidade" ($N\ge 1000$, $d\ge 8$). A logística ingênua (sem tuning) obtém ROC-AUC de 0,913 no treino, 0,888 na validação e 0,854 no teste, com acurácia ≤ 0,84 e F1 ≤ 0,76. Fica abaixo de 0,92 em todas as partições.

**Tipos de variável.** Os atributos *contínuos ou de contagem* são `lead_time` (dias entre reserva e chegada), `adr` (diária média em €), noites em fim de semana e em dias úteis, adultos, crianças, bebês, cancelamentos anteriores, reservas anteriores não canceladas, dias em lista de espera e número de pedidos especiais. Há dois *binários*: hóspede recorrente e reserva via empresa (`has_company`). O mês de chegada é *cíclico* e codificado por $(\sin,\cos)$; o dia da semana da chegada é *ordinal*. Os *categóricos nominais* são hotel, regime de refeição, país (177 níveis), segmento de mercado, canal de distribuição, tipo de quarto reservado, tipo de depósito, tipo de cliente e agente (333 níveis).

**Faltantes.** `company` está ausente em 94,3% das linhas. Trocamos o identificador pelo indicador `has_company`, porque a ausência significa "não é reserva corporativa". `agent` está ausente em 13,7% das linhas; a ausência é estrutural (reserva direta) e vira a categoria "none". `country` falta em 488 linhas e recebe uma constante "missing" dentro do pipeline. `children` falta em 4 linhas e é imputado pela mediana do treino.

**Anomalias.** Removemos 827 linhas (0,7%): 180 reservas com zero hóspedes, 715 com zero noites (com sobreposição entre os dois grupos), uma diária negativa e uma diária de 5.400 € (as demais ficam abaixo de 510 €). `lead_time` (assimetria 1,35) e `adr` (assimetria 10,5) têm cauda longa à direita, o que motiva *log1p* nos modelos sensíveis à escala.

**Duplicatas.** Há 31.994 linhas idênticas (27%). Como a base não tem identificador de reserva, elas são consistentes com reservas de grupo (vários quartos idênticos na mesma reserva) e foram mantidas. Linhas idênticas têm a mesma data de chegada e, portanto, caem sempre na mesma partição temporal. Assim não vazam entre treino, validação e teste.

**Distribuição do alvo.** A prevalência de cancelamento é 37,0%: há desbalanceamento moderado, sem necessidade de reamostragem. Ela **muda no tempo** (Fig. 1): 36,4% no treino, 36,6% na validação e 40,6% no teste (verão de 2017). Esse *prior shift* reaparece na calibração (Seção 5). A Fig. 1 também mostra dois padrões que condicionam as premissas dos modelos. O primeiro é a relação monotônica, mas não linear, com `lead_time`. O segundo é o efeito quase determinístico de `deposit_type = Non Refund` (99,4% de cancelamento). Esse padrão é contraintuitivo e conhecido na base: reflete bloqueios de inventário feitos por operadoras, não o comportamento de um hóspede individual.

![](../results/figures/01_target_overview.png)
<p class="caption">Figura 1 - Taxa de cancelamento por mês (com os cortes treino | validação | teste), log(1+lead_time) por classe e taxa por tipo de depósito.</p>

### 1.4 Métricas e baselines

* **Seleção de modelos:** ROC-AUC na validação. A métrica é invariante à prevalência, o que importa porque a prevalência muda entre as partições, e mede a qualidade da ordenação de $\hat\eta$.
* **Relato:** PR-AUC (sensível à classe positiva); Brier, log-loss e ECE (*expected calibration error*, 10 bins) para a qualidade probabilística; e **custo esperado por reserva** sob a matriz de perdas, que é a métrica de negócio.
* **Baselines:** (i) classificador de prior (prevê sempre $\hat\eta=\bar y$; ROC-AUC 0,5); (ii) logística ingênua com $C=1$, sem tuning, sobre o mesmo pré-processamento; (iii) a política "nunca fazer overbooking", com custo esperado igual à taxa de cancelamento (0,406 no teste).

## 2. Formalismo teórico e premissas dos modelos

### 2.1 Regressão logística regularizada (GLM)

**Modelo.** $Y\mid X=x\sim\text{Bernoulli}\big(\sigma(\beta_0+\beta^\top\phi(x))\big)$, em que $\phi$ aplica *log1p* às contagens e à diária, padroniza os numéricos e faz *one-hot* dos categóricos (níveis com menos de 100 ocorrências são agrupados). O estimador maximiza a log-verossimilhança penalizada

$$\hat\beta=\arg\min_\beta\;-\sum_i\big[y_i\log\sigma(\beta^\top\phi_i)+(1-y_i)\log(1-\sigma(\beta^\top\phi_i))\big]+\lambda\,\Omega(\beta),\quad C=1/\lambda.$$

**Interpretação bayesiana.** Com $\Omega=\tfrac12\|\beta\|_2^2$, $\hat\beta$ é o estimador MAP sob a priori $\beta\sim\mathcal N(0,\lambda^{-1}I)$ (Ridge). Com $\Omega=\|\beta\|_1$, é o MAP sob priori de Laplace, cuja massa concentrada em zero induz esparsidade (Lasso). **Premissas:** (i) o log-odds é *linear e aditivo* em $\phi(x)$, sem interações, a menos que elas sejam incluídas em $\phi$; (ii) as observações são condicionalmente independentes; (iii) a ligação logit está correta. A função de perda é a própria verossimilhança. Se o modelo estiver bem especificado, as probabilidades saem calibradas.

**Adequação.** Esperamos efeitos monotônicos e saturantes (o risco cresce com `lead_time` e cai com o número de pedidos especiais), bem capturados após *log1p*. Há colinearidade entre `market_segment`, `distribution_channel` e `agent`, que codificam em parte a mesma informação, e a penalização controla a instabilidade de $\hat\beta$ que isso gera. Interações plausíveis, como depósito × país ou segmento × hotel, não são representadas. Com $N\approx 78$ mil e $p=158$, a variância de estimação deve ser pequena: o modelo é de alto viés e baixa variância.

### 2.2 Árvores de decisão (CART)

**Modelo.** $\hat\eta(x)=\sum_{m=1}^{J}\hat p_m\,\mathbb 1\{x\in R_m\}$: uma função constante por partes sobre retângulos obtidos por divisões ortogonais e gulosas. Com entropia, cada divisão maximiza o ganho de log-verossimilhança Bernoulli (a verossimilhança de perfil, com $\hat p_m$ igual à frequência na folha). O índice de Gini é a aproximação quadrática desse critério. A poda por custo-complexidade ($\alpha|T|$) e `min_samples_leaf` controlam a capacidade.

**Premissas e adequação.** Não há premissa distributiva sobre $X$. As árvores capturam interações e limiares naturalmente, mas aproximam mal relações suaves (aparecem degraus) e são **instáveis**: pequenas perturbações dos dados mudam as divisões do topo, e por isso a variância é alta. Os categóricos entram como códigos ordinais com cardinalidade integral. A ordem é arbitrária, o que custa divisões extras, e o grande número de pontos de corte favorece atributos de alta cardinalidade no MDI (Seção 5.4).

### 2.3 SVM com kernel RBF

**Modelo.** $\min_{f\in\mathcal H_k}\;\sum_i\max(0,1-\tilde y_i f(x_i))+\tfrac{1}{2C}\|f\|_{\mathcal H_k}^2$, com $\tilde y\in\{-1,+1\}$ e $k(x,x')=\exp(-\gamma\|x-x'\|^2)$. A perda *hinge* é uma cota convexa da perda 0-1 e opera **fora da verossimilhança**. O minimizador populacional da hinge é $\text{sign}(2\eta(x)-1)$, não $\eta(x)$. A margem $f(x)$ não é probabilidade: é preciso calibrar *a posteriori* com Platt, $\hat\eta=\sigma(af+b)$. O princípio da margem máxima depende só dos vetores de suporte, ou seja, de pontos perto da fronteira de decisão em 0,5. Para nós, que precisamos da fronteira em 2/3, isso é uma desvantagem conceitual. **Premissas:** suavidade da fronteira na métrica euclidiana, o que exige atributos padronizados. O custo de treino é $O(n^2)$ a $O(n^3)$, então treinamos numa subamostra estratificada de 15.000 reservas. Isso aumenta a variância do SVM e é uma limitação declarada.

### 2.4 Ensembles: o que a teoria prevê

**Bagging e Random Forest.** Para $M$ estimadores identicamente distribuídos, cada um com variância $\sigma^2(x)$ e correlação par a par $\rho(x)$,

$$\operatorname{Var}\Big[\tfrac1M\textstyle\sum_m T_m(x)\Big]=\rho\,\sigma^2+\tfrac{1-\rho}{M}\,\sigma^2,$$

enquanto o viés é o de uma árvore individual. A amostragem *bootstrap* reduz $\rho$, e a amostragem aleatória de atributos (`max_features`) do RF reduz $\rho$ ainda mais, à custa de algum viés extra. O agregado é útil quando o erro da árvore é dominado por variância.

**Boosting.** O gradient boosting faz descida de gradiente no espaço de funções: $F_m=F_{m-1}+\eta\,h_m$, em que $h_m$ é uma árvore ajustada ao gradiente negativo da log-loss, $y_i-\sigma(F_{m-1}(x_i))$. Cada passo **reduz o viés** do preditor aditivo. A taxa $\eta$ (*shrinkage*), o número de iterações $M$ e o tamanho das árvores regulam o *trade-off*. Uma árvore com $J$ folhas representa interações de ordem até $J-1$; com $J=2$ (tocos), o modelo é **aditivo** no log-odds, o mesmo espaço de hipóteses de um GAM. O AdaBoost (SAMME) minimiza a perda exponencial. Sua estimativa de probabilidade vem de uma transformação das margens, que tende a ser comprimida e mal calibrada.

### 2.5 Registro prévio de hipótese e critério de falseamento

O registro abaixo foi feito com base nas Seções 1–2 e nos modelos base, antes dos experimentos de ensemble.

* **Hipótese de decomposição de erro (H).** O erro é dominado por **viés de aproximação e ruído irredutível**, não por variância amostral. Os argumentos são três. Primeiro, $N_{\text{treino}}=78$ mil é grande diante de $d=25$, então modelos regularizados têm variância pequena. Segundo, o cancelamento depende de fatores não observados (mudança de planos, preços de concorrentes, clima), o que garante um erro de Bayes apreciável. Terceiro, interações plausíveis não estão no modelo linear.
* **Previsões observáveis.** (P1) A logística será um baseline forte e terá a menor variância. (P2) Bagging e RF reduzirão drasticamente a variância da árvore profunda, mas **não** superarão a logística por margem relevante, porque o piso de viés de árvores médias sobre códigos ordinais não é menor. (P3) O **boosting** com árvores rasas terá o maior ganho, por redução de viés via interações de baixa ordem.
* **Critérios de falseamento.** (F1) Se o RF superar o LightGBM com IC pareado de ΔAUC excluindo zero, o problema é de variância e H é refutada. (F2) Se o IC pareado de ΔAUC(LightGBM − logística) contiver zero, a fronteira de Bayes é essencialmente plana no logit e P3 é refutada. (F3) Se o LightGBM com tocos (2 folhas, sem interações) igualar o melhor LightGBM, o ganho não vem de interações e o mecanismo proposto em P3 é refutado.

**Hipótese a priori sobre o melhor modelo.** Gradient boosting com árvores rasas, com a logística muito próxima. Esperávamos o SVM abaixo de ambos, por usar menos dados e por mirar a fronteira errada.

## 3. Protocolo experimental e validação estatística

**Particionamento temporal.** Ordenamos pela data de chegada. O treino vai de 01/07/2015 a 31/12/2016 ($n=78.054$), a validação de 01/01/2017 a 30/04/2017 ($n=18.373$) e o teste de 01/05/2017 a 31/08/2017 ($n=22.136$). A divisão reproduz o uso real: o modelo é treinado com o passado e usado em chegadas futuras, o que evita *lookahead bias*. Uma divisão aleatória misturaria reservas da mesma semana e do mesmo grupo entre as partições e superestimaria o desempenho. A prevalência de 36–41% dispensa estratificação; o split temporal já preserva a estrutura de dependência. Usamos um *holdout* temporal único em vez de validação cruzada aninhada, porque k-fold aleatório violaria a ordem temporal. Os custos são a dependência de uma única janela de validação e o fato de o treino não incluir o inverno de 2017.

**Garantia contra vazamento.** (i) Toda imputação, transformação, padronização e codificação está dentro de um `Pipeline` do scikit-learn ajustado **apenas no treino** e só aplicado à validação e ao teste. Categorias novas no teste vão para "infrequente" ou recebem código −1. Os atributos derivados linha a linha (seno e cosseno do mês, dia da semana, `has_company`) não usam estatística ajustada. (ii) Removemos cinco atributos que não existem, ou não têm o mesmo significado, no momento da reserva:

| Atributo removido | Motivo |
|---|---|
| `reservation_status` | é o próprio desfecho (Canceled / Check-Out / No-Show) |
| `reservation_status_date` | data do desfecho |
| `assigned_room_type` | atribuído no check-in; reservas com quarto trocado cancelam 5,4% contra 41,6% |
| `booking_changes` | contador atualizado até o check-in ou o cancelamento |
| `required_car_parking_spaces` | 0,0% de cancelamento quando > 0 (7.416 casos): registrado na chegada |

Também removemos `arrival_date_year`, para não extrapolar uma tendência para fora do suporte, além do número da semana e do dia do mês, que são redundantes ou sem plausibilidade causal.

**Otimização de hiperparâmetros.** Fizemos *random search* com semente fixa: cada configuração é ajustada no treino e avaliada por ROC-AUC na validação. Os hiperparâmetros críticos são os que controlam o *trade-off* viés-variância de cada família:

| Modelo | Espaço de busca (nº de configurações) | Escolhido |
|---|---|---|
| Logística L2 | $C\sim$ log-U$[10^{-3},10^{2}]$ (12) | $C=0{,}075$ |
| Logística L1 | $C\sim$ log-U$[10^{-3},10]$ (5) | $C=0{,}25$ (24 de 158 β zerados) |
| CART | profundidade, `min_samples_leaf`, $\alpha$ de poda, critério (30) | prof. 10, folha ≥ 190, Gini |
| SVM RBF | $C\in\{0{,}3,1,3,10\}$, $\gamma\in\{\text{scale},0{,}003,0{,}01,0{,}03\}$ (8) | $C=10$, $\gamma=0{,}003$ |
| Bagging (100 árvores) | `min_samples_leaf`, `max_samples` (4) | folha ≥ 5, 50% da amostra |
| Random Forest (200) | `max_features`, `min_samples_leaf`, profundidade (8) | $\sqrt d$, folha ≥ 10, prof. 20 |
| AdaBoost | profundidade da base, $M$, $\eta$ (6) | prof. 3, $M=400$, $\eta=0{,}1$ |
| LightGBM | $\eta$, folhas, `min_child_samples`, *subsample*, *colsample*, $\lambda_2$ (16), $M$ por *early stopping* (100 rodadas) | $\eta=0{,}02$, 127 folhas, $M=181$ |

A calibração (Platt para o SVM, isotônica para o campeão) e o limiar empírico também são ajustados **na validação**. O teste foi usado uma única vez, para a tabela final. Todas as sementes são fixas (`SEED = 42`); o pipeline completo roda em cerca de 30 minutos num notebook.

## 4. Modelagem, teste de ensembles e decomposição de erro

### 4.1 Modelos base: ajuste e diagnóstico de sobre/subajuste

A Fig. 2 resume o diagnóstico. A **logística** satura com cerca de 10 mil exemplos: o AUC de validação vai de 0,870 com $n=1.000$ a 0,888 com 10 mil e 0,890 com 78 mil. A distância entre treino e validação é pequena e estável (cerca de 0,02) e a curva de validação em $C$ é plana entre $10^{-2}$ e $10^{2}$. Esse é o retrato de um modelo **limitado por viés**: mais dados ou menos regularização não ajudam. O **CART** mostra o *trade-off* clássico. Até a profundidade 10 o AUC de validação sobe (0,655 → 0,878), indicando subajuste. Depois, o treino vai a 1,000 enquanto a validação cai para 0,721 na árvore sem limite (8.379 folhas): sobreajuste por variância. O **SVM** (0,882 na validação) fica abaixo da logística, coerente com usar 19% dos dados.

![](../results/figures/03_learning_validation.png)
<p class="caption">Figura 2 — Curvas de aprendizado (ROC-AUC; tracejado = treino) e curvas de validação do CART (profundidade) e da logística L2 (C).</p>

### 4.2 Decomposição viés-variância empírica

Para medir os termos da Lição 8 diretamente, sorteamos $R=12$ conjuntos de treino disjuntos em distribuição (subamostras de 15 mil reservas do treino), ajustamos cada modelo com seus hiperparâmetros finais e avaliamos 8.000 reservas fixas da validação. Para a perda quadrática da probabilidade (Brier),

$$\mathbb E_{D}\big[(\hat p_D(x)-y)^2\big]=\underbrace{(\bar p(x)-y)^2}_{\text{viés}^2+\text{ruído}}+\underbrace{\operatorname{Var}_D[\hat p_D(x)]}_{\text{variância}},\qquad \bar p(x)=\mathbb E_D[\hat p_D(x)].$$

Para os ensembles medimos também a variância $\sigma^2$ de **uma** árvore componente e invertemos a fórmula da Seção 2.4 para estimar $\hat\rho$. Para a perda 0-1 usamos a decomposição de Domingos, em que a variância é a fração de vezes que a predição discorda da predição principal (a moda entre os $R$ treinos).

| Modelo | Brier esperado | viés²+ruído | variância (% do total) | var. 0-1 | AUC (média ± dp) | $\sigma^2$ árvore | $\hat\rho$ |
|---|---|---|---|---|---|---|---|
| Logística L2 | 0,1299 | 0,1296 | 0,0004 (0,3%) | 0,016 | 0,890 ± 0,001 | – | – |
| CART profunda | 0,2418 | 0,1382 | 0,1036 (42,8%) | 0,155 | 0,729 ± 0,008 | – | – |
| CART podada | 0,1423 | 0,1386 | 0,0037 (2,6%) | 0,020 | 0,863 ± 0,004 | – | – |
| Bagging (M=50, profunda) | 0,1376 | 0,1293 | 0,0083 (6,0%) | 0,064 | 0,869 ± 0,003 | 0,108 | 0,058 |
| Random Forest (M=100) | 0,1329 | 0,1319 | 0,0010 (0,8%) | 0,014 | 0,883 ± 0,002 | 0,031 | 0,023 |
| AdaBoost | 0,1628 | 0,1626 | 0,0001 (0,1%) | 0,014 | 0,879 ± 0,002 | – | – |
| **LightGBM** | **0,1291** | **0,1277** | 0,0013 (1,0%) | 0,023 | **0,895 ± 0,002** | – | – |

![](../results/figures/04_bias_variance.png)
<p class="caption">Figura 3 — Decomposição do Brier esperado em viés² + ruído e variância, sobre 12 conjuntos de treino.</p>

**Leitura mecanística.**

1. **O Bagging funcionou exatamente como a teoria prevê, mas resolveu o problema errado.** A árvore profunda tem 43% do erro em variância. O bootstrap leva a correlação entre árvores a $\hat\rho=0{,}058$, e a variância cai de 0,104 para 0,008 (≈ $\rho\sigma^2+(1-\rho)\sigma^2/50$). O termo de viés²+ruído (0,129), porém, já está no patamar da logística. Sobra variância residual porque cada árvore memoriza o treino ($\sigma^2=0{,}108$).
2. **O Random Forest troca variância por viés.** A amostragem de atributos ($\sqrt{25}=5$ por divisão) e folhas ≥ 10 reduzem $\sigma^2$ para 0,031 e $\hat\rho$ para 0,023: a variância cai a 0,001, 99% abaixo da árvore profunda. Em troca, o termo de viés²+ruído sobe para 0,132, acima do Bagging e da logística. O erro esperado (0,133) fica abaixo do Bagging, mas não alcança a logística. **P2 confirmada.**
3. **O boosting é o único que desce o termo de viés.** O LightGBM tem o menor viés²+ruído (0,1277 contra 0,1296 da logística) com variância pequena (0,0013). O mecanismo é o da descida de gradiente funcional: cada árvore corrige o resíduo $y-\hat p$ do modelo aditivo. **P3 confirmada.**
4. **AdaBoost**: variância desprezível, mas Brier alto. O problema não é de ordenação (AUC 0,879) e sim de probabilidade: a estimativa SAMME comprime as saídas perto de 0,5 (ECE 0,144 na validação), um efeito da perda exponencial, que não é uma perda própria para $\eta$.

Como a variância de todos os modelos regularizados fica abaixo de 3% do erro, o que separa os modelos é o termo de viés²+ruído, o que confirma a hipótese H. As diferenças nesse termo (0,1277 a 0,1386) são pequenas diante do seu tamanho, o que indica que a maior parte dele é ruído irredutível com os atributos observados.

### 4.3 Sensibilidade aos hiperparâmetros dos ensembles

![](../results/figures/05_ensemble_sensitivity.png)
<p class="caption">Figura 4 — RF: AUC de validação × número de árvores M e × profundidade (M=100). LightGBM: log-loss por iteração para η ∈ {0,3; 0,1; 0,03} (tracejado = treino) e AUC × número de folhas da árvore base (η=0,05, early stopping).</p>

* **RF, número de árvores $M$.** O AUC sobe de 0,847 ($M=1$) para 0,886 ($M=50$) e estabiliza: 0,887 com $M=300$. É a assinatura do termo $(1-\rho)\sigma^2/M$, que some rápido, enquanto $\rho\sigma^2$ e o viés não dependem de $M$. Mais árvores não causam sobreajuste.
* **RF, profundidade.** O melhor valor é 12 (0,889), e árvores sem limite ficam ligeiramente piores (0,886). Até a profundidade 6 o RF está subajustado (0,796 com profundidade 2), pois a média não remove viés.
* **LightGBM, taxa $\eta$.** Com $\eta=0{,}3$ a log-loss de validação atinge o mínimo (0,388) em 21 iterações e depois explode para 0,92, enquanto o treino tende a zero: o boosting **sobreajusta com $M$**, ao contrário do RF. Com $\eta=0{,}03$ o mínimo é mais baixo (0,383, em 168 iterações) e a degradação é lenta. O *shrinkage* funciona como regularização, e $M$ precisa ser escolhido por *early stopping*.
* **LightGBM, tamanho da árvore base (teste de F3).** Com **2 folhas** (tocos, modelo aditivo) o AUC de validação é **0,888, igual ao da logística (0,890)**. Com 4 a 8 folhas, que permitem interações de ordem 3 a 7, o AUC sobe para **0,902–0,904**. Árvores maiores (128–256 folhas) aumentam o AUC de treino de 0,95 para 0,97 sem ganho na validação (0,900). Duas conclusões saem daí. Primeiro, não-linearidades marginais, que um modelo aditivo flexível captaria, não adicionam nada à logística com *log1p* e *one-hot*. Segundo, o ganho do boosting vem de **interações de baixa ordem**. F3 não se verifica: o mecanismo proposto se sustenta.

## 5. Resultados, calibração, teoria de decisão e trade-offs

### 5.1 Avaliação no teste (mai–ago/2017)

Os intervalos de 95% vêm de bootstrap não paramétrico (500 reamostras). A última coluna é o IC **pareado** (mesmas reamostras) de ΔAUC = AUC(LightGBM) − AUC(modelo).

| Modelo | AUC val. | ROC-AUC teste [IC 95%] | PR-AUC | Brier | ECE | Acur. (t=0,5) | F1 | ΔAUC vs. LightGBM [IC 95%] |
|---|---|---|---|---|---|---|---|---|
| Prior (sem atributos) | 0,500 | 0,500 | 0,406 | 0,243 | 0,042 | 0,594 | 0,000 | – |
| Logística ingênua (C=1) | 0,888 | 0,854 [0,848; 0,859] | 0,813 | 0,159 | 0,072 | 0,756 | 0,643 | [+0,006; +0,011] |
| Logística L2 | 0,890 | 0,853 [0,848; 0,858] | 0,812 | 0,159 | 0,070 | 0,754 | 0,642 | [+0,006; +0,011] |
| Logística L1 | 0,890 | 0,854 [0,849; 0,859] | 0,813 | 0,159 | 0,072 | 0,755 | 0,643 | [+0,005; +0,010] |
| CART | 0,883 | 0,835 [0,830; 0,840] | 0,779 | 0,170 | 0,098 | 0,761 | 0,658 | [+0,024; +0,030] |
| SVM RBF + Platt | 0,882 | 0,842 [0,837; 0,848] | 0,805 | 0,159 | 0,047 | 0,766 | 0,679 | [+0,017; +0,023] |
| Bagging | 0,880 | 0,834 [0,828; 0,839] | 0,796 | 0,172 | 0,098 | 0,757 | 0,644 | [+0,026; +0,031] |
| Random Forest | 0,887 | 0,839 [0,834; 0,844] | 0,801 | 0,166 | 0,084 | 0,759 | 0,644 | [+0,021; +0,025] |
| AdaBoost | 0,881 | 0,829 [0,823; 0,834] | 0,786 | 0,181 | 0,103 | 0,735 | 0,593 | [+0,031; +0,036] |
| **LightGBM** | **0,901** | **0,862 [0,858; 0,867]** | **0,819** | 0,158 | 0,088 | 0,762 | 0,648 | – |
| **LightGBM + isotônica** | – | 0,862 [0,857; 0,866] | 0,807 | **0,148** | **0,034** | **0,785** | **0,727** | – |

![](../results/figures/07_roc_pr_test.png)
<p class="caption">Figura 5 — Curvas ROC e Precision-Recall no teste.</p>

O LightGBM é o campeão, e todos os ICs pareados excluem zero, então F1 e F2 não se verificam. A ordem de grandeza importa, porém: o ganho sobre a logística é de **+0,009 de AUC**, enquanto o ganho sobre RF e Bagging é de 0,02 a 0,03. Todos os modelos perdem de 0,035 a 0,052 de AUC entre validação e teste. É uma deriva temporal: a prevalência sobe para 40,6% e o teste cobre o pico de verão, com outra composição de mercados. Ela é comum a todos os modelos e não muda o ranking. A logística ingênua e a tunada são indistinguíveis, o que confirma de novo que a regularização mexe pouco num modelo limitado por viés com $N$ grande.

### 5.2 Calibração

![](../results/figures/08_calibration.png)
<p class="caption">Figura 6 — Diagramas de confiabilidade no teste (bins por quantil) e distribuição das probabilidades previstas.</p>

* **Na validação** (sem deriva), a ECE da logística é 0,053, a do RF 0,043 e a do LightGBM 0,064. A do AdaBoost é 0,144: suas probabilidades são comprimidas, como a Seção 2.4 antecipou. O LightGBM, mesmo otimizando log-loss, fica um pouco descalibrado. Duas causas contribuem: o *early stopping* foi feito por AUC, não por log-loss, e a combinação de muitas folhas (127) com $\lambda_2$ baixo deixa as folhas extremas superconfiantes.
* **No teste**, todos os modelos pioram: a ECE da logística vai a 0,070 e a do LightGBM a 0,088. O diagrama mostra **subestimação sistemática** de $\eta$, consistente com o *prior shift* de 36,6% para 40,6%.
* **SVM.** A margem não é probabilidade, então ajustamos Platt na validação: $\hat\eta=\sigma(1{,}53\,f+0{,}38)$. Com só dois parâmetros, o SVM fica com ECE de 0,047 no teste, a melhor entre os modelos não recalibrados. Isso mostra que a calibração *a posteriori* corrige bem a escala de um classificador sem verossimilhança.
* **Campeão recalibrado.** A regressão isotônica (monotônica, não paramétrica), ajustada na validação, reduz a ECE do LightGBM de 0,088 para **0,034** e o Brier de 0,158 para **0,148**, sem alterar o AUC, pois é monotônica. Corrige inclusive parte do viés de prevalência. Só o modelo calibrado é usado na regra de Bayes.

### 5.3 Limiar de decisão por minimização do risco de Bayes

Com $c_{FP}=2$ e $c_{FN}=1$, o limiar ótimo é $t^*=2/3$, mais conservador que 0,5. Só se revende um quarto quando há pelo menos 2 chances em 3 de cancelamento. O risco empírico $\hat R(t)=\frac1n\sum_i[c_{FP}\mathbb 1\{\hat p_i\ge t,y_i=0\}+c_{FN}\mathbb 1\{\hat p_i<t,y_i=1\}]$ no teste:

| Modelo / regra | Limiar | Custo esperado por reserva | % sinalizadas | Precisão | Recall |
|---|---|---|---|---|---|
| Nunca fazer overbooking | – | 0,406 | 0% | – | 0% |
| LightGBM + isotônica, t = 0,5 | 0,50 | 0,310 | 38,1% | 0,751 | 0,704 |
| **LightGBM + isotônica, t\* de Bayes** | **0,667** | **0,297** | 22,2% | 0,832 | 0,453 |
| LightGBM + isotônica, t ótimo na validação | 0,67 | 0,296 | 22,1% | 0,833 | 0,453 |
| Logística L2, t\* de Bayes | 0,667 | 0,299 | 16,0% | 0,890 | 0,351 |
| LightGBM sem calibração, t = 0,5 | 0,50 | 0,290 | 27,1% | 0,811 | 0,540 |

![](../results/figures/09_cost_curves.png){: style="max-width:55%"}
<p class="caption">Figura 7 — Custo esperado por reserva em função do limiar, no teste.</p>

**Leitura.** (i) A política de Bayes reduz o custo esperado de 0,406 para 0,297 por reserva (−27%), e reduz 4% frente ao limiar ingênuo de 0,5 com o mesmo modelo. (ii) O limiar que minimiza o risco **empírico** na validação, buscado numa grade de 0,01 a 0,99, foi **0,67**, praticamente igual ao $t^*=0{,}667$ teórico. É o que a teoria prevê quando as probabilidades estão calibradas: o *plug-in* $\hat\eta>t^*$ é ótimo e dispensa ajustar o limiar por tentativa e erro. (iii) Há uma ressalva honesta. O LightGBM **sem** calibração, com $t=0{,}5$, tem custo de 0,290 no teste, um pouco menor. Isso acontece porque suas probabilidades estão deslocadas para baixo, e $t=0{,}5$ na escala crua equivale a um limiar calibrado intermediário que, por acaso, serve melhor ao teste, que teve mais cancelamentos. A diferença (0,007 por reserva) está dentro do que se espera de deriva temporal, e escolher esse limiar exigiria olhar o teste. (iv) **Sensibilidade à razão de custos** $r=c_{FP}/c_{FN}$ (modelo calibrado, teste): o ganho de $t^*$ sobre 0,5 cresce com a assimetria. Com $r=1$ os dois coincidem (0,215); com $r=3$ o custo cai de 0,405 para 0,318; com $r=5$, de 0,594 para 0,315. Com $r=0{,}5$ ($t^*=1/3$) o custo cai de 0,168 para 0,161. Quanto mais assimétricos os custos, mais caro é ignorar a teoria de decisão.

### 5.4 Interpretabilidade do campeão

![](../results/figures/10_importances.png)
<p class="caption">Figura 8 — MDI (impureza/ganho, no treino) × MDA (queda de ROC-AUC ao permutar a coluna, 6.000 reservas do teste) para RF e LightGBM, e |β| máximo por atributo na logística L2 (variáveis padronizadas).</p>

**MDI × MDA.** As ordenações concordam só em parte: a correlação de Spearman entre os rankings é 0,71 no RF e 0,75 no LightGBM. As divergências seguem os vieses conhecidos do MDI:

* **`adr`**, contínuo com 6.972 valores distintos, é o 8º atributo pelo MDI do RF (0,049), mas sua permutação custa só 0,006 de AUC (0,004 no LightGBM). Muitos pontos de corte permitem ganhos de impureza no treino que não se generalizam.
* **`previous_cancellations`** tem MDI de 0,094 (RF) e MDA de 0,002. O atributo é muito informativo para os poucos hóspedes com histórico, que as árvores isolam no treino, mas quase todos os valores no teste são 0, então permutá-lo mexe em pouquíssimas predições.
* **Sazonalidade** (`month_sin`, `month_cos`): MDI de cerca de 0,016 cada, MDA **negativa**. Com o split temporal, o padrão sazonal aprendido em 2015–2016 não se repete em 2017, e corromper o atributo chega a ajudar levemente. Só um split temporal revela isso.
* **`deposit_type`** lidera o MDI (0,19) e cai para a 4ª posição no MDA (0,043). A informação é redundante com `country`, `agent` e `market_segment`: os bloqueios *Non Refund* vêm de operadoras específicas, e quando a coluna é permutada os atributos correlacionados compensam.

O MDA confirma, como variáveis que realmente degradam o erro fora da amostra, **`country`** (ΔAUC 0,083), **`agent`** (0,063), **`total_of_special_requests`** (0,053), **`deposit_type`** (0,044) e **`lead_time`** (0,037).

**PDP (LightGBM).** Para `total_of_special_requests`, a probabilidade parcial de cancelamento cai de 0,48 (nenhum pedido) para 0,25 (um pedido) e depois **satura** em cerca de 0,23. É um degrau, não uma reta: quem faz um pedido especial já está comprometido com a viagem. Para `lead_time`, a curva sobe rápido de 0,18 (reserva feita na véspera) para 0,34 por volta de 50 dias, forma um **platô** entre 50 e 200 dias e volta a subir (0,40 perto de 300 dias). A relação é monotônica por partes e côncava no início, o que o *log1p* da logística aproxima bem. O PDP de `country` vai de 0,24 (Áustria, Bélgica) a 0,43 (Portugal). Portugal concentra os bloqueios de grupo e, segundo os autores da base, recebe país padrão nas reservas canceladas antes da confirmação do hóspede (ver Limitações).

![](../results/figures/11_pdp.png)
<p class="caption">Figura 9 — Dependência parcial (Friedman) do LightGBM para os atributos mais influentes pelo MDA.</p>

**Contraste com os coeficientes lineares.** O ranking do MDA do LightGBM tem Spearman de 0,68 com o $|\beta|$ da logística e de **0,88** com o MDA da própria logística. Os dois modelos "olham" para as mesmas variáveis, o que é coerente com a diferença pequena de AUC. As discrepâncias são informativas. `previous_cancellations` tem o 4º maior $|\beta|$ (1,17) e MDA quase nula nos dois modelos: um efeito grande, mas raro. O $|\beta|$ mede efeito por unidade, enquanto o MDA mede efeito × prevalência. `market_segment` tem MDA de 0,018 no LightGBM contra 0,002 na logística: o segmento importa **em interação** (com hotel e tipo de depósito), algo que a logística aditiva não representa. Esse é o tipo de interação de baixa ordem que a Seção 4.3 identificou como fonte do ganho do boosting. O Lasso zerou 24 de 158 coeficientes, quase todos dummies de agentes e países raros, sem perda de AUC.

### 5.5 Trade-offs práticos

* **Desempenho × interpretabilidade.** O LightGBM ganha 0,009 de AUC e cerca de 0,002 por reserva no custo esperado (no $t^*$, contra a logística). Como a unidade de custo é a receita de uma reserva, num hotel com 40 mil reservas por ano isso equivale à receita de cerca de 90 reservas por ano. É pouco diante da transparência da logística, cujos $\beta$ e *odds ratios* podem ser auditados por um gestor de receita. Recomendamos o LightGBM calibrado em produção, com a logística como modelo-sombra para monitorar a deriva. Se a exigência regulatória ou de negócio for explicabilidade estrita, a logística perde pouco.
* **Custo computacional.** O treino com tuning levou de 14 s (logística L2) a 76 s (LightGBM, 16 configurações), 83 s (RF), 170 s (SVM, com apenas 15 mil exemplos) e 258 s (AdaBoost). A latência de inferência, em ms por 1.000 reservas, foi 4 na logística, 12 no RF, 14 no LightGBM, 29 no Bagging, 71 no AdaBoost e **521 no SVM**. O SVM é cerca de 40 vezes mais lento por depender de milhares de vetores de suporte, e é o menos adequado a produção. Todos os outros atendem com folga uma decisão por reserva em tempo real.

## 6. Conclusão e diagnóstico crítico

**Síntese.** O **LightGBM calibrado por regressão isotônica**, com decisão pelo limiar de Bayes $t^*=2/3$, é a melhor solução: ROC-AUC 0,862 no teste, Brier 0,148, ECE 0,034 e custo esperado 27% menor que a política sem overbooking. A hipótese registrada na Seção 2.5 foi **confirmada nos três pontos**. (P1) A logística é um baseline forte, com variância quase nula e saturação com cerca de 10 mil exemplos. (P2) Bagging e RF reduzem a variância da árvore profunda em 92% e 99% ($\hat\rho$ de 0,058 e 0,023), mas ficam abaixo da logística no teste, porque o problema não é de variância. (P3) Só o boosting reduz o termo de viés, e o experimento com tocos mostra que o ganho vem de interações de baixa ordem. O que aprendemos com a magnitude: a fronteira de Bayes é **quase plana no logit** depois de transformações simples. A distância entre o melhor modelo linear e o melhor ensemble (+0,009 de AUC) é menor que a perda causada pela deriva temporal (−0,04). Na prática, isso significa que monitoramento e recalibração frequentes valem mais do que capacidade extra de modelo.

**Limitações.** (i) São só dois hotéis, em Portugal, de 2015 a 2017, então a generalização para outros mercados não é garantida. (ii) Há deriva temporal: o teste tem prevalência diferente e cobre só o verão, e um único holdout temporal não mede a variabilidade entre janelas. (iii) Há *proxies* suspeitos. `country = PRT` pode ser em parte artefato de registro (o país só é confirmado no check-in), e *Non Refund* com 99% de cancelamento reflete bloqueios de operadoras. Ambos podem inflar o desempenho de todos os modelos. (iv) Faltam confundidores importantes: preço de concorrentes, eventos na cidade, mudanças de tarifa após a reserva e canal de pagamento. (v) Não há identificador de reserva ou de cliente, o que impede validação agrupada por hóspede. (vi) O SVM foi treinado em subamostra. (vii) A matriz de perdas é constante; na prática, o custo depende de `adr` × noites.

**Trabalhos futuros.** (1) Validação *rolling-origin* (várias janelas temporais) para medir a estabilidade do ranking. (2) Ablação sem `country` e `deposit_type`, para medir quanto do desempenho vem desses possíveis artefatos. (3) Matriz de perdas dependente do exemplo ($c_{FN}=\text{adr}\times\text{noites}$), com limiar individual $t_i^*$. (4) Correção de *prior shift* (reponderação EM de Saerens et al.) e recalibração periódica. (5) Um GAM com interações par a par escolhidas (EBM/GA²M), que poderia reproduzir o ganho do boosting mantendo a interpretabilidade.

## Referências

* Antonio, N., Almeida, A., Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. Dados obtidos de Kaggle: *jessemostipak/hotel-booking-demand*.
* Breiman, L. (1996). Bagging predictors. *Machine Learning*, 24, 123–140; Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32.
* Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232.
* Ke, G. et al. (2017). LightGBM: a highly efficient gradient boosting decision tree. *NeurIPS*.
* Platt, J. (1999). Probabilistic outputs for support vector machines. *Advances in Large Margin Classifiers*.
* Domingos, P. (2000). A unified bias-variance decomposition. *ICML*.
* Strobl, C. et al. (2007). Bias in random forest variable importance measures. *BMC Bioinformatics*, 8, 25.
* Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*, 2ª ed. Springer.
* Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *JMLR*, 12, 2825–2830.

**Ferramentas.** Python 3.12, uv, scikit-learn, LightGBM, pandas, NumPy, SciPy, matplotlib e kagglehub. O código e a redação contaram com apoio de um assistente de IA (Kiro), e as análises foram revisadas pela equipe. O código está no pacote entregue; todos os números e figuras deste relatório são gerados por `uv run python src/main.py` (ver `README.md`).
