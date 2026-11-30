"""Configuração central: caminhos, sementes, partição temporal e matriz de perdas."""
from pathlib import Path

SEED = 42
N_JOBS = 2  # mantido baixo de propósito para caber em máquinas modestas

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "hotel_bookings.csv"
RESULTS = ROOT / "results"
FIG = RESULTS / "figures"
TAB = RESULTS / "tables"

KAGGLE_DATASET = "jessemostipak/hotel-booking-demand"
# Espelho público do mesmo arquivo (TidyTuesday 2020-02-11), usado só se o Kaggle falhar.
FALLBACK_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/master/"
    "data/2020/2020-02-11/hotels.csv"
)

# Partição temporal pela data de chegada (evita lookahead bias)
TRAIN_END = "2016-12-31"  # treino: jul/2015 a dez/2016
VAL_END = "2017-04-30"    # validação: jan/2017 a abr/2017 ; teste: mai/2017 a ago/2017

TARGET = "is_canceled"

# Matriz de perdas (unidade = receita de uma reserva).
#   FN: previu "vai comparecer", cancelou -> quarto vazio, perde-se a receita (1 unidade)
#   FP: previu "vai cancelar" e revendeu o quarto (overbooking), hóspede compareceu ->
#       realocação em outro hotel + compensação + dano reputacional (2 unidades)
COST_FN = 1.0
COST_FP = 2.0
