"""Download, checagens de sanidade, limpeza e partição temporal."""
from __future__ import annotations

import hashlib
import shutil
import urllib.request

import numpy as np
import pandas as pd

from . import config as C

MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}

# Colunas removidas por vazamento: só são conhecidas (ou atualizadas) depois do desfecho.
LEAKY = {
    "reservation_status": "é o próprio desfecho (Canceled / Check-Out / No-Show)",
    "reservation_status_date": "data do desfecho (cancelamento ou check-out)",
    "assigned_room_type": "quarto atribuído no check-in; só existe para quem compareceu",
    "booking_changes": "contagem atualizada até o check-in/cancelamento",
    "required_car_parking_spaces": "0% de cancelamento quando > 0: registrado na chegada",
}
# Colunas removidas por outros motivos
DROPPED = {
    "company": "94% faltante; substituída pelo indicador has_company",
    "arrival_date_year": "tendência temporal; extrapolaria para fora do suporte do treino",
    "arrival_date_week_number": "redundante com o mês (codificado de forma cíclica)",
    "arrival_date_day_of_month": "sem plausibilidade causal; usada só para montar a data",
}

NUMERIC = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children",
    "babies", "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "days_in_waiting_list", "adr", "total_of_special_requests", "has_company",
    "month_sin", "month_cos", "arrival_weekday",
]
CATEGORICAL = [
    "hotel", "meal", "country", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type", "agent",
]
FEATURES = NUMERIC + CATEGORICAL


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download() -> None:
    C.DATA_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
        path = kagglehub.dataset_download(C.KAGGLE_DATASET)
        shutil.copy(f"{path}/hotel_bookings.csv", C.RAW_CSV)
        print(f"[data] baixado do Kaggle ({C.KAGGLE_DATASET})")
    except Exception as exc:  # pragma: no cover - rede
        print(f"[data] Kaggle indisponível ({exc}); usando espelho TidyTuesday")
        urllib.request.urlretrieve(C.FALLBACK_URL, C.RAW_CSV)


def load_raw() -> pd.DataFrame:
    if not C.RAW_CSV.exists():
        download()
    print(f"[data] sha256={_sha256(C.RAW_CSV)}")
    return pd.read_csv(C.RAW_CSV)


def sanity_report(df: pd.DataFrame) -> dict:
    """Resumo das checagens de sanidade feitas sobre a base bruta."""
    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    return {
        "n_raw": int(len(df)),
        "d_raw": int(df.shape[1] - 1),
        "missing": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "exact_duplicates": int(df.duplicated().sum()),
        "zero_guests": int((guests == 0).sum()),
        "zero_nights": int((nights == 0).sum()),
        "adr_negative": int((df["adr"] < 0).sum()),
        "adr_gt_1000": int((df["adr"] > 1000).sum()),
        "cancel_rate": float(df[C.TARGET].mean()),
        "cancel_rate_parking_gt0": float(df.loc[df["required_car_parking_spaces"] > 0, C.TARGET].mean()),
        "cancel_rate_non_refund": float(df.loc[df["deposit_type"] == "Non Refund", C.TARGET].mean()),
        "cancel_rate_by_hotel": df.groupby("hotel")[C.TARGET].mean().round(4).to_dict(),
        "lead_time_skew": float(df["lead_time"].skew()),
        "adr_skew": float(df["adr"].skew()),
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove anomalias e cria atributos derivados linha a linha (sem estatísticas ajustadas,
    portanto sem risco de vazamento entre partições)."""
    log = {"n_in": len(df)}
    df = df.copy()
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_date_month"].map(MONTHS),
        day=df["arrival_date_day_of_month"]))

    guests = df["adults"] + df["children"].fillna(0) + df["babies"]
    nights = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
    bad = (guests == 0) | (nights == 0) | (df["adr"] < 0) | (df["adr"] > 1000)
    log["removed_anomalies"] = int(bad.sum())
    df = df.loc[~bad].reset_index(drop=True)

    month = df["arrival_date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)
    df["arrival_weekday"] = df["arrival_date"].dt.weekday
    df["has_company"] = df["company"].notna().astype(int)
    # agente ausente = reserva direta (ausência estrutural, não aleatória)
    df["agent"] = df["agent"].map(lambda a: "none" if pd.isna(a) else str(int(a)))
    # country faltante fica como NaN e é imputado com constante dentro do pipeline

    df = df.drop(columns=list(LEAKY) + list(DROPPED))
    log["n_out"] = len(df)
    log["d_features"] = len(FEATURES)
    return df, log


def temporal_split(df: pd.DataFrame):
    tr = df["arrival_date"] <= C.TRAIN_END
    va = (df["arrival_date"] > C.TRAIN_END) & (df["arrival_date"] <= C.VAL_END)
    te = df["arrival_date"] > C.VAL_END
    parts = {}
    for name, m in [("train", tr), ("val", va), ("test", te)]:
        part = df.loc[m]
        parts[name] = (part[FEATURES].copy(), part[C.TARGET].to_numpy())
    return parts
