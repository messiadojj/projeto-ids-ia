"""Etapa 3 - Avaliacao dos modelos no conjunto de teste.

Para cada modelo salvo em models/, este script:
1. carrega as mesmas linhas de teste usadas no treinamento (results/test_data.csv);
2. gera as previsoes;
3. calcula acuracia, precisao, recall, F1 e taxa de falsos positivos (FPR);
4. monta a matriz de confusao (em numero e em imagem);
5. exporta as metricas e as previsoes para planilha.

FPR = FP / (FP + TN)
    = entre as sessoes NORMAIS, quantas foram acusadas por engano.

Uso: python src/avaliacao.py
"""

import os
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
TEST_PATH = ROOT / "results" / "test_data.csv"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

TARGET = "attack_detected"
COLUNAS_IGNORADAS = ["session_id", TARGET]  # nao sao atributos do modelo

if not TEST_PATH.exists():
    raise FileNotFoundError(
        "results/test_data.csv nao encontrado. Rode primeiro: python src/treinamento.py"
    )

# ---------------------------------------------------------------
# 1. Carregar a particao de teste
# ---------------------------------------------------------------
test_df = pd.read_csv(TEST_PATH)
y_test = test_df[TARGET].astype(int)

atributos = [c for c in test_df.columns if c not in COLUNAS_IGNORADAS]
X_test = test_df[atributos]

print(f"Linhas de teste: {len(test_df)}")
print(f"Colunas usadas como atributos: {atributos}")

# ---------------------------------------------------------------
# 2. Avaliar cada modelo salvo
# ---------------------------------------------------------------
arquivos = sorted(MODELS.glob("*.joblib"))
if not arquivos:
    raise FileNotFoundError(
        "Nenhum modelo encontrado em models/. Rode primeiro: python src/treinamento.py"
    )

linhas_metricas = []

for arquivo in arquivos:
    nome = arquivo.stem
    modelo = joblib.load(arquivo)

    y_pred = modelo.predict(X_test)
    y_prob = modelo.predict_proba(X_test)[:, 1]  # probabilidade de ser ataque

    # Matriz de confusao: [[TN, FP], [FN, TP]]
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    linha = {
        "modelo": nome,
        "acuracia": round(accuracy_score(y_test, y_pred), 4),
        "precisao": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "fpr": round(fpr, 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    linhas_metricas.append(linha)

    print(f"\n================ Modelo: {nome} ================")
    print(f"Acuracia: {linha['acuracia']:.4f}")
    print(f"Precisao: {linha['precisao']:.4f}")
    print(f"Recall:   {linha['recall']:.4f}")
    print(f"F1-score: {linha['f1']:.4f}")
    print(f"FPR:      {linha['fpr']:.4f}  ({fp} alarmes falsos em {fp + tn} normais)")
    print(f"Matriz de confusao [[TN, FP], [FN, TP]]: [[{tn}, {fp}], [{fn}, {tp}]]")

    # Grafico da matriz de confusao (usar no slide 6)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=["Normal (0)", "Ataque (1)"],
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"Matriz de confusao - {nome}")
    ax.set_xlabel("Previsto pelo modelo")
    ax.set_ylabel("Valor real")
    fig.tight_layout()
    fig.savefig(RESULTS / f"matriz_confusao_{nome}.png", dpi=150)
    if os.environ.get("IDS_SHOW") != "0":
        plt.show()
    plt.close(fig)

    # Importancia das variaveis (apenas modelos de arvore possuem)
    if hasattr(modelo.named_steps["model"], "feature_importances_"):
        nomes = modelo.named_steps["preprocess"].get_feature_names_out()
        importancias = modelo.named_steps["model"].feature_importances_
        tabela = (
            pd.DataFrame({"variavel": nomes, "importancia": importancias})
            .sort_values("importancia", ascending=False)
            .head(10)
        )
        tabela.to_csv(RESULTS / f"importancia_{nome}.csv", index=False)

        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.barh(tabela["variavel"][::-1], tabela["importancia"][::-1])
        ax.set_xlabel("Importancia")
        ax.set_title(f"10 variaveis mais importantes - {nome}")
        fig.tight_layout()
        fig.savefig(RESULTS / f"importancia_{nome}.png", dpi=150)
        if os.environ.get("IDS_SHOW") != "0":
            plt.show()
        plt.close(fig)

        print("\nVariaveis mais importantes:")
        for _, r in tabela.head(5).iterrows():
            print(f"  {r['variavel']}: {r['importancia']:.3f}")

    # Exportar previsoes linha a linha (para a analise de erros)
    pd.DataFrame({
        "session_id": test_df["session_id"],
        "real": y_test.values,
        "previsto": y_pred,
        "probabilidade_ataque": y_prob.round(4),
    }).to_csv(RESULTS / f"predicoes_{nome}.csv", index=False)

# ---------------------------------------------------------------
# 3. Tabela comparativa final
# ---------------------------------------------------------------
metricas = pd.DataFrame(linhas_metricas).sort_values("f1", ascending=False)
metricas.to_csv(RESULTS / "metricas.csv", index=False)

print("\n================ Tabela comparativa ================")
print(
    metricas[["modelo", "acuracia", "precisao", "recall", "f1", "fpr"]]
    .to_string(index=False)
)

melhor = metricas.iloc[0]["modelo"]
print(f"\nMelhor F1-score: {melhor}")
print("\nAvaliacao concluida.")
print(f"Arquivos salvos em: {RESULTS}")
