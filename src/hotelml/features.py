"""Pré-processadores. Todos são ajustados apenas no treino (dentro do Pipeline)."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from .data import CATEGORICAL, NUMERIC

# atributos de contagem/monetários com cauda longa à direita -> log1p antes de padronizar
SKEWED = ["lead_time", "days_in_waiting_list", "previous_cancellations",
          "previous_bookings_not_canceled", "adr", "stays_in_week_nights",
          "stays_in_weekend_nights"]
OTHER_NUM = [c for c in NUMERIC if c not in SKEWED]


def linear_preprocessor() -> ColumnTransformer:
    """Para GLM e SVM: log1p + padronização + one-hot (categorias raras agrupadas)."""
    skew = make_pipeline(SimpleImputer(strategy="median"),
                         FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                         StandardScaler())
    num = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                        OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100,
                                      sparse_output=False))
    return ColumnTransformer([("skew", skew, SKEWED), ("num", num, OTHER_NUM),
                              ("cat", cat, CATEGORICAL)], verbose_feature_names_out=False)


def tree_preprocessor() -> ColumnTransformer:
    """Para árvores e ensembles: numéricos crus + códigos ordinais (cardinalidade integral,
    o que expõe o viés do MDI para atributos de alta cardinalidade como country e agent)."""
    num = SimpleImputer(strategy="median")
    cat = make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"),
                        OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)],
                             verbose_feature_names_out=False)
