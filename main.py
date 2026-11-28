"""Executa o projeto inteiro, na ordem correta, com um unico comando.

    python main.py

Ordem:
    1. analise_dados.py  -> conhecer a base
    2. treinamento.py    -> treinar e salvar os modelos
    3. avaliacao.py      -> medir o desempenho no teste
    4. analise_erros.py  -> investigar falsos positivos e negativos

Se alguma etapa falhar, o script para e mostra o erro.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ETAPAS = [
    ("1/4 - Analise exploratoria", "src/analise_dados.py"),
    ("2/4 - Treinamento dos modelos", "src/treinamento.py"),
    ("3/4 - Avaliacao no conjunto de teste", "src/avaliacao.py"),
    ("4/4 - Analise dos erros", "src/analise_erros.py"),
]

# IDS_SHOW=0 evita abrir janelas de grafico durante a execucao em lote.
# Os graficos continuam sendo salvos como PNG na pasta results/.
ambiente = os.environ.copy()
ambiente["IDS_SHOW"] = "0"
ambiente.setdefault("PYTHONIOENCODING", "utf-8")

for titulo, script in ETAPAS:
    print("\n" + "=" * 70)
    print(f">>> {titulo}  ({script})")
    print("=" * 70)

    resultado = subprocess.run(
        [sys.executable, str(ROOT / script)],
        cwd=ROOT,
        env=ambiente,
    )

    if resultado.returncode != 0:
        print(f"\nA etapa {script} falhou. Corrija o erro acima e rode de novo.")
        sys.exit(resultado.returncode)

print("\n" + "=" * 70)
print(">>> Projeto concluido com sucesso!")
print(f">>> Graficos, metricas e previsoes estao em: {ROOT / 'results'}")
print("=" * 70)
