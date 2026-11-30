# Previsão de cancelamento de reservas hoteleiras — Projeto Final MC886

Projeto final de Aprendizado de Máquina Supervisionado (UNICAMP, Prof. Marcos M. Raimundo).
O objetivo é estimar $P(\text{cancelar} \mid \text{atributos da reserva})$ no momento da reserva
e transformar essa probabilidade numa política de overbooking que minimiza o risco de Bayes
sob custos assimétricos (quarto vazio x hóspede realocado).

- **Dados:** [Hotel Booking Demand (Kaggle)](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand),
  originalmente de Antonio, Almeida & Nunes (2019), *Data in Brief* 22:41–49. 119.390 reservas de
  dois hotéis em Portugal (jul/2015 a ago/2017). O download é automático via `kagglehub`
  (dataset público, não exige credencial). Se o Kaggle falhar, o script usa o espelho
  TidyTuesday do mesmo arquivo.
- **Relatório:** `report/Relatorio_219950_230555.pdf` (fonte em `report/relatorio.md`).

## Reprodução

```bash
# 1. Sincronizar o ambiente com o lockfile determinístico (Python 3.12, ver .python-version)
uv sync

# 2. Executar o pipeline principal (baixa os dados, treina, avalia, gera figuras/tabelas)
uv run python src/main.py          # ~15-25 min em um notebook comum

# 3. (Opcional) Regenerar o PDF do relatório a partir do Markdown (usa Chrome/Edge headless)
uv run --group report python src/build_report.py

# 4. (Opcional) Notebooks de apoio
uv run --with jupyter jupyter lab
```

Todas as sementes estão fixadas em `src/hotelml/config.py` (`SEED = 42`). Os números do relatório
saem de `results/summary.json` e `results/tables/*.csv`; as figuras de `results/figures/`.

## Estrutura

```
pyproject.toml / uv.lock / .python-version   ambiente uv
src/main.py                 orquestra o pipeline completo
src/hotelml/config.py       caminhos, semente, cortes temporais, matriz de perdas
src/hotelml/data.py         download, checagens de sanidade, limpeza, remoção de vazamento, split temporal
src/hotelml/features.py     pré-processadores (ajustados só no treino, dentro do Pipeline)
src/hotelml/models.py       famílias de modelos, espaços de busca, random search em holdout temporal
src/hotelml/evaluation.py   métricas, bootstrap, ECE, risco de Bayes
src/hotelml/experiments.py  curvas de aprendizado/validação, viés-variância, sensibilidade dos ensembles
src/hotelml/interpret.py    MDI x MDA, PDP, coeficientes lineares
src/hotelml/plots.py        figuras
results/                    saídas (tabelas, figuras, summary.json)
report/                     relatório
```

## Protocolo em uma linha

Split temporal pela data de chegada: treino jul/2015–dez/2016, validação jan–abr/2017, teste
mai–ago/2017. Hiperparâmetros escolhidos por ROC-AUC na validação; calibração (Platt/isotônica) e
limiar de decisão também escolhidos na validação; o teste é usado uma única vez.

## Uso de ferramentas

Bibliotecas: scikit-learn, LightGBM, pandas, NumPy, SciPy, matplotlib, kagglehub. O código e o
texto foram desenvolvidos com apoio de um assistente de IA.
