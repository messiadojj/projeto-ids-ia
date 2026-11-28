"""Etapa 1 - Analise Exploratoria dos Dados (EDA).

Antes de treinar qualquer modelo precisamos conhecer a base:
quantas linhas e colunas existem, quais sao os tipos, onde faltam
valores e como as classes (0 = normal, 1 = ataque) estao distribuidas.

Uso: python src/analise_dados.py
"""

import os
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------
# Caminhos: usamos a localizacao DESTE arquivo para achar a raiz do
# projeto. Assim o script funciona mesmo rodando de outra pasta.
# ---------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "dataset" / "cybersecurity_intrusion_data.csv"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

TARGET = "attack_detected"

# ---------------------------------------------------------------
# 1. Carregar a base
# ---------------------------------------------------------------
df = pd.read_csv(DATA_PATH)

print("\nDimensoes (linhas, colunas):", df.shape)
print("\nAmostra (5 primeiras linhas):")
print(df.head())

print("\nTipos de dados e valores nao nulos:")
df.info()

# ---------------------------------------------------------------
# 2. Valores ausentes
# ---------------------------------------------------------------
ausentes = df.isna().sum().sort_values(ascending=False)
print("\nValores ausentes por coluna:")
print(ausentes)

# ---------------------------------------------------------------
# 3. Distribuicao da variavel-alvo
# ---------------------------------------------------------------
print("\nDistribuicao da classe (0 = normal, 1 = ataque):")
print(df[TARGET].value_counts(dropna=False))

print("\nProporcao da classe:")
print(df[TARGET].value_counts(normalize=True, dropna=False).round(4))

# ---------------------------------------------------------------
# 4. Estatisticas descritivas das colunas numericas
# ---------------------------------------------------------------
print("\nResumo estatistico das colunas numericas:")
print(df.select_dtypes(include=["number"]).describe().T.round(3))

# ---------------------------------------------------------------
# 5. Grafico 1: quantidade de conexoes normais x ataques
# ---------------------------------------------------------------
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x=TARGET)
plt.title("Distribuicao de conexoes normais e ataques")
plt.xlabel("attack_detected (0 = normal, 1 = ataque)")
plt.ylabel("Quantidade")
plt.tight_layout()
plt.savefig(RESULTS / "distribuicao_classes.png", dpi=150)
if os.environ.get("IDS_SHOW") != "0":
    plt.show()
plt.close()

# ---------------------------------------------------------------
# 6. Grafico 2: colunas com valores ausentes
# ---------------------------------------------------------------
com_ausentes = ausentes[ausentes > 0]
if not com_ausentes.empty:
    plt.figure(figsize=(7, max(2.5, 0.5 * len(com_ausentes))))
    sns.barplot(x=com_ausentes.values, y=com_ausentes.index, orient="h")
    plt.title("Valores ausentes por coluna")
    plt.xlabel("Quantidade de ausentes")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(RESULTS / "valores_ausentes.png", dpi=150)
    if os.environ.get("IDS_SHOW") != "0":
        plt.show()
    plt.close()
    print(f"\nGraficos salvos em: {RESULTS}")
else:
    print("\nNao ha valores ausentes para graficar.")

print("\nAnalise exploratoria concluida.")
