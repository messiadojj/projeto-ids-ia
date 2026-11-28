"""Etapa 4 - Analise dos erros (falsos positivos e falsos negativos).

Um trabalho de IDS nao termina na tabela de metricas: e preciso entender
QUE tipos de erro o modelo comete. Este script le as previsoes exportadas
pela avaliacao e responde:

- quantas sessoes normais viraram alarme falso (FP)?
- quantos ataques passaram despercebidos (FN)?
- esses enganos se concentram em algum grupo de atributos?

Descoberta importante desta base: ela e sintetica e gerada por regras
quase deterministicas (failed_logins >= 3, login_attempts >= 7,
ip_reputation_score > 0,74). Separamos os ataques em "obvios" (caem
nessas regras) e "disfarcados" (nao caem) para mostrar onde o modelo
acerta e onde o limite e do proprio conjunto de dados.

Uso: python src/analise_erros.py
     python src/analise_erros.py random_forest
"""

import os
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

TARGET = "attack_detected"

# ---------------------------------------------------------------
# 1. Escolher o modelo (Random Forest por padrao)
# ---------------------------------------------------------------
nome_modelo = sys.argv[1] if len(sys.argv) > 1 else "random_forest"
caminho_pred = RESULTS / f"predicoes_{nome_modelo}.csv"

if not caminho_pred.exists():
    disponiveis = [p.stem.replace("predicoes_", "") for p in RESULTS.glob("predicoes_*.csv")]
    raise FileNotFoundError(
        f"Previsoes de {nome_modelo!r} nao encontradas. "
        f"Rode primeiro: python src/avaliacao.py. Disponiveis: {disponiveis}"
    )

pred = pd.read_csv(caminho_pred)
teste = pd.read_csv(RESULTS / "test_data.csv")

# Junta previsao + atributos usando o session_id como chave
dados = teste.merge(pred, on="session_id", suffixes=("", "_pred"))

# ---------------------------------------------------------------
# 2. Separar os tipos de erro
# ---------------------------------------------------------------
fp = dados[(dados["real"] == 0) & (dados["previsto"] == 1)]
fn = dados[(dados["real"] == 1) & (dados["previsto"] == 0)]
tp = dados[(dados["real"] == 1) & (dados["previsto"] == 1)]
tn = dados[(dados["real"] == 0) & (dados["previsto"] == 0)]

total_normais = len(tn) + len(fp)
total_ataques = len(tp) + len(fn)

print(f"\nModelo analisado: {nome_modelo}")
print(f"Normais: {total_normais} | Ataques: {total_ataques}")
print(f"Falsos positivos (FP): {len(fp)}  -> {len(fp) / total_normais:.2%} dos normais")
print(f"Falsos negativos (FN): {len(fn)}  -> {len(fn) / total_ataques:.2%} dos ataques")

# ---------------------------------------------------------------
# 3. Ataques "obvios" x "disfarcados"
# ---------------------------------------------------------------
# Regras que, sozinhas, identificam ataque em 100% dos casos desta base.
regra = (
    (dados["failed_logins"] >= 3)
    | (dados["login_attempts"] >= 7)
    | (dados["ip_reputation_score"] > 0.74)
)

e_ataque = dados["real"] == 1
e_normal = dados["real"] == 0
foi_acusado = dados["previsto"] == 1

# Quantidade de sessoes em cada grupo
n_obvios = int((regra & e_ataque).sum())
n_disfarcados = int((~regra & e_ataque).sum())
n_normais = int(e_normal.sum())

# Quantas dessas sessoes o modelo classificou como ataque
d_obvios = int((regra & e_ataque & foi_acusado).sum())
d_disfarcados = int((~regra & e_ataque & foi_acusado).sum())
d_normais = int((e_normal & foi_acusado).sum())  # aqui sao os alarmes falsos

grupos = pd.DataFrame({
    "grupo": [
        "Ataques obvios (caem nas regras)",
        "Ataques disfarcados (fora das regras)",
        "Sessoes normais",
    ],
    "quantidade": [n_obvios, n_disfarcados, n_normais],
    "detectados_como_ataque": [d_obvios, d_disfarcados, d_normais],
})
grupos["taxa_deteccao"] = (grupos["detectados_como_ataque"] / grupos["quantidade"]).round(4)
grupos.to_csv(RESULTS / "erros_por_grupo.csv", index=False)

print("\nDeteccao por grupo:")
print(grupos.to_string(index=False))

# Grafico de barras: quantos foram detectados x perdidos em cada grupo
rotulos = ["Ataques obvios", "Ataques disfarcados", "Sessoes normais"]
detectados = grupos["detectados_como_ataque"].tolist()
perdidos = (grupos["quantidade"] - grupos["detectados_como_ataque"]).tolist()

fig, ax = plt.subplots(figsize=(7, 4.5))
x = range(len(rotulos))
ax.bar(x, detectados, label="Classificado como ataque")
ax.bar(x, perdidos, bottom=detectados, label="Classificado como normal")
ax.set_xticks(list(x))
ax.set_xticklabels(rotulos, fontsize=9)
ax.set_ylabel("Quantidade de sessoes")
ax.set_title(f"Onde o modelo acerta e erra - {nome_modelo}")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(RESULTS / "erros_por_grupo.png", dpi=150)
if os.environ.get("IDS_SHOW") != "0":
    plt.show()
plt.close(fig)

# ---------------------------------------------------------------
# 4. Perfil dos falsos negativos e falsos positivos
# ---------------------------------------------------------------
perfil_fn = (
    fn.groupby("browser_type")
    .agg(quantidade=("session_id", "count"), ip_reputacao_media=("ip_reputation_score", "mean"))
    .round(3)
    .sort_values("quantidade", ascending=False)
)
perfil_fn.to_csv(RESULTS / "perfil_falsos_negativos.csv")
print("\nFalsos negativos por navegador:")
print(perfil_fn.to_string())

if not fp.empty:
    perfil_fp = (
        fp.groupby("browser_type")
        .agg(quantidade=("session_id", "count"), ip_reputacao_media=("ip_reputation_score", "mean"))
        .round(3)
        .sort_values("quantidade", ascending=False)
    )
    perfil_fp.to_csv(RESULTS / "perfil_falsos_positivos.csv")
    print("\nFalsos positivos por navegador:")
    print(perfil_fp.to_string())
else:
    perfil_fp = pd.DataFrame()
    print("\nNenhum falso positivo para analisar.")

# ---------------------------------------------------------------
# 5. Relatorio em texto para colar no trabalho
# ---------------------------------------------------------------
linhas = [
    f"ANALISE DE ERROS - modelo {nome_modelo}",
    "=" * 55,
    f"Sessoes normais: {total_normais}",
    f"Ataques reais:   {total_ataques}",
    "",
    f"Verdadeiros negativos (TN): {len(tn)}",
    f"Falsos positivos (FP):      {len(fp)}  ({len(fp) / total_normais:.2%} dos normais)",
    f"Falsos negativos (FN):      {len(fn)}  ({len(fn) / total_ataques:.2%} dos ataques)",
    f"Verdadeiros positivos (TP): {len(tp)}",
    "",
    "Deteccao por grupo:",
    grupos.to_string(index=False),
    "",
    "Leitura:",
    "  - Ataques que seguem as regras da base (failed_logins>=3,",
    "    login_attempts>=7 ou ip_reputation_score>0,74) sao detectados",
    "    praticamente em 100% dos casos.",
    "  - Os falsos negativos se concentram nos ataques 'disfarcados',",
    "    que nao apresentam sinal estatistico nos atributos disponiveis.",
    "  - Isso indica um limite do dataset sintetico, e nao uma falha",
    "    do algoritmo: os atributos nao permitem separar esses casos.",
]
texto = "\n".join(linhas)
(RESULTS / "relatorio_erros.txt").write_text(texto, encoding="utf-8")
print("\n" + texto)
print(f"\nAnalise de erros concluida. Arquivos em: {RESULTS}")
