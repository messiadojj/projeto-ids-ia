"""Etapa 2 - Treinamento dos modelos.

O que este script faz:
1. le a base e separa os atributos (X) da variavel-alvo (y);
2. exclui o session_id (e um identificador, nao um padrao de ataque);
3. cria um "pipeline" que trata valores ausentes, padroniza numeros e
   transforma texto em colunas 0/1 (one-hot encoding);
4. divide os dados em treino (80%) e teste (20%) de forma estratificada
   e com semente fixa, para o experimento ser reproduzivel;
5. roda uma validacao cruzada (3 pastas) APENAS no treino, para comparar
   os modelos sem tocar no conjunto de teste;
6. treina e salva os dois modelos: Regressao Logistica (baseline) e
   Random Forest (modelo principal).

Tudo o que "aprende" dos dados (mediana, moda, escala, categorias) fica
dentro do Pipeline. Assim nada do conjunto de teste vaza para o treino.

Uso: python src/treinamento.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------
# Caminhos e constantes
# ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "cybersecurity_intrusion_data.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
MODELS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)

TARGET = "attack_detected"
SEED = 42          # semente: garante que todos obtenham o mesmo resultado
TEST_SIZE = 0.20   # 20% dos dados ficam para o teste final

# ---------------------------------------------------------------
# 1. Carregar e separar X / y
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(
        f"Coluna-alvo {TARGET!r} nao encontrada. Confira o cabecalho do CSV."
    )

# Removemos apenas linhas sem rotulo (nesta base nao existe nenhuma).
df = df.dropna(subset=[TARGET]).copy()

y = df[TARGET].astype(int)
X = df.drop(columns=[TARGET])

# O session_id e um identificador unico de cada sessao. Se ficase no
# modelo, ele poderia "memorizar" o numero da linha em vez de aprender
# padroes de ataque. Por isso e removido dos atributos.
session_ids = X["session_id"].copy()
X = X.drop(columns=["session_id"], errors="ignore")

# A coluna encryption_used tem 1.966 ausentes (20,6% da base). Ausencia
# aqui provavelmente significa "nao registrado", e nao "sem criptografia".
# Criamos a categoria explicita "Desconhecido" em vez de inventar AES/DES.
# Isso NAO e vazamento: e uma regra fixa, nao uma estatistica aprendida.
X["encryption_used"] = X["encryption_used"].fillna("Desconhecido")

# ---------------------------------------------------------------
# 2. Pre-processamento
# ---------------------------------------------------------------
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(exclude=["number"]).columns.tolist()

print("Colunas numericas:  ", numeric_cols)
print("Colunas categoricas:", categorical_cols)

numeric_pipe = Pipeline([
    # mediana no lugar de ausentes (robusta a valores extremos)
    ("imputer", SimpleImputer(strategy="median")),
    # deixa todas as variaveis na mesma escala (importante para a Regressao)
    ("scaler", StandardScaler()),
])

categorical_pipe = Pipeline([
    # moda no lugar de ausentes (rede de seguranca; ja tratamos encryption)
    ("imputer", SimpleImputer(strategy="most_frequent")),
    # transforma cada categoria em uma coluna 0/1
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipe, numeric_cols),
    ("cat", categorical_pipe, categorical_cols),
])

# ---------------------------------------------------------------
# 3. Divisao treino / teste
# ---------------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y,   # mantem a mesma proporcao de ataques nas duas partes
)

print(f"\nTreino: {X_train.shape[0]} linhas | Teste: {X_test.shape[0]} linhas")
print(f"Proporcao de ataques no treino: {y_train.mean():.2%}")

# ---------------------------------------------------------------
# 4. Modelos
# ---------------------------------------------------------------
modelos = {
    "logistic_regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced",  # da mais peso a classe minoritaria
    ),
    "random_forest": RandomForestClassifier(
        n_estimators=300,
        random_state=SEED,
        class_weight="balanced",
        n_jobs=-1,
    ),
}

# Validacao cruzada: divide o TREINO em 3 partes, treina em 2 e testa em 1,
# repetindo 3 vezes. Serve para saber se o resultado e estavel.
cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
metricas_cv = []

# ---------------------------------------------------------------
# 5. Treinar, validar e salvar
# ---------------------------------------------------------------
for nome, estimador in modelos.items():
    pipeline = Pipeline([
        ("preprocess", preprocessor),
        ("model", estimador),
    ])

    scores = cross_validate(
        pipeline, X_train, y_train, cv=cv,
        scoring=["accuracy", "precision", "recall", "f1"],
        n_jobs=-1,
    )

    linha = {"modelo": nome}
    for metrica in ["accuracy", "precision", "recall", "f1"]:
        valores = scores[f"test_{metrica}"]
        linha[f"{metrica}_media"] = round(float(np.mean(valores)), 4)
        linha[f"{metrica}_desvio"] = round(float(np.std(valores)), 4)
    metricas_cv.append(linha)

    print(f"\nValidacao cruzada (3 pastas) - {nome}:")
    print(
        f"  acuracia={linha['accuracy_media']:.4f}  "
        f"precisao={linha['precision_media']:.4f}  "
        f"recall={linha['recall_media']:.4f}  "
        f"f1={linha['f1_media']:.4f}"
    )

    # Treina no conjunto de treino completo e salva o modelo pronto
    pipeline.fit(X_train, y_train)
    caminho_modelo = MODELS / f"{nome}.joblib"
    joblib.dump(pipeline, caminho_modelo)
    print(f"  Modelo salvo em: models/{caminho_modelo.name}")

# ---------------------------------------------------------------
# 6. Salvar a particao de teste (a avaliacao usa exatamente estas linhas)
# ---------------------------------------------------------------
test_data = X_test.copy()
test_data.insert(0, "session_id", session_ids.loc[X_test.index].values)
test_data[TARGET] = y_test
test_data.to_csv(RESULTS / "test_data.csv", index=False)

# ---------------------------------------------------------------
# 7. Salvar metricas da validacao cruzada, versoes e configuracao
# ---------------------------------------------------------------
pd.DataFrame(metricas_cv).to_csv(RESULTS / "metricas_validacao.csv", index=False)

versoes = {
    "python": sys.version.split()[0],
    "pandas": pd.__version__,
    "numpy": np.__version__,
    "scikit-learn": sklearn.__version__,
    "joblib": joblib.__version__,
}
with open(RESULTS / "versoes.json", "w", encoding="utf-8") as f:
    json.dump(versoes, f, indent=2, ensure_ascii=False)

configuracao = {
    "base": DATA_PATH.name,
    "linhas": int(df.shape[0]),
    "colunas_usadas": numeric_cols + categorical_cols,
    "coluna_removida": "session_id",
    "variavel_alvo": TARGET,
    "divisao": {"treino": 1 - TEST_SIZE, "teste": TEST_SIZE, "estratificada": True},
    "semente": SEED,
    "limiar_de_decisao": 0.5,
    "tratamento_ausentes": {
        "numericas": "mediana (dentro do pipeline)",
        "categoricas": "moda (dentro do pipeline)",
        "encryption_used": "categoria explicita 'Desconhecido'",
    },
    "hiperparametros": {
        "logistic_regression": {"max_iter": 1000, "class_weight": "balanced"},
        "random_forest": {
            "n_estimators": 300,
            "class_weight": "balanced",
            "random_state": SEED,
        },
    },
    "versoes": versoes,
}
with open(RESULTS / "configuracao_treino.json", "w", encoding="utf-8") as f:
    json.dump(configuracao, f, indent=2, ensure_ascii=False)

print("\nTreinamento concluido.")
print(f"Arquivos gerados em: {RESULTS}")
