# Projeto IDS — Detecção de Intrusão em Redes

Experimento acadêmico de **classificação binária** de sessões de rede:

- `0` = sessão normal
- `1` = ataque

O modelo aprende com uma tabela histórica (CSV) e tenta prever se uma sessão
é normal ou ataque. **Não é um antivírus e não captura tráfego em tempo real** —
é um estudo offline, usando dados sintéticos do Kaggle.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/messiadojj/projeto-ids-ia/blob/main/notebook.ipynb)

> **Notebook executável:** `notebook.ipynb` — abre no Colab e roda o projeto
> inteiro com **Runtime → Run all** em 1–2 minutos, sem baixar nada.

---

## 1. O que é necessário

- Windows 10/11
- Python 3.11 ou superior (testado no Python 3.14)
- VS Code (opcional, mas recomendado)

Confira o Python no terminal:

```powershell
python --version
```

---

## 2. Primeira configuração (só uma vez)

Abra o terminal **dentro da pasta `projeto_ids`** e execute:

```powershell
# 1. criar o ambiente virtual
python -m venv .venv

# 2. ativar o ambiente virtual
.venv\Scripts\Activate.ps1

# 3. instalar as bibliotecas
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

> **Se aparecer erro de "execução de scripts desabilitada" no PowerShell:**
> rode o comando abaixo e ative o ambiente de novo.
>
> ```powershell
> Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
> .venv\Scripts\Activate.ps1
> ```

Quando o ambiente está ativo, o terminal mostra `(.venv)` no começo da linha.

No VS Code: `Ctrl + Shift + P` → **Python: Select Interpreter** → escolha o
interpretador que está dentro de `.venv`.

---

## 3. Como rodar

Com o ambiente ativo, rode tudo de uma vez:

```powershell
python main.py
```

Ou uma etapa por vez (útil para entender cada parte):

```powershell
python src/analise_dados.py
python src/treinamento.py
python src/avaliacao.py
python src/analise_erros.py
```

> A ordem importa: o treinamento gera os modelos e a partição de teste que a
> avaliação utiliza. Se rodar a avaliação antes, aparece uma mensagem pedindo
> para rodar o treinamento primeiro.

Para ver os gráficos na tela em vez de só salvar em `results/`:

```powershell
$env:IDS_SHOW = "1"
python src/analise_dados.py
```

### 3.1 Notebook no Google Colab

O `notebook.ipynb` é a versão executável do projeto: lê a base direto deste
repositório, treina os dois modelos e mostra métricas, matrizes de confusão e
análise de erros. Não depende dos arquivos em `models/`.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/messiadojj/projeto-ids-ia/blob/main/notebook.ipynb)

No Colab: **Runtime → Run all**. Tempo aproximado: 1–2 minutos.

> **Versões:** as saídas salvas no repositório foram geradas com Python 3.14.4
> e scikit-learn 1.9.1. No Colab (Python 3.13.18, scikit-learn 1.6.1), o Random
> Forest varia alguns décimos (acurácia 88,26% → 88,36%; FPR 0,95% → 0,57%);
> a Regressão Logística permanece idêntica. A conclusão não muda.

---

## 4. Estrutura do projeto

```
projeto_ids/
├── dataset/
│   └── cybersecurity_intrusion_data.csv   # base (9.537 linhas, 11 colunas)
├── src/
│   ├── analise_dados.py                   # etapa 1: análise exploratória
│   ├── treinamento.py                     # etapa 2: pipelines + modelos
│   ├── avaliacao.py                       # etapa 3: métricas e gráficos
│   └── analise_erros.py                   # etapa 4: FP e FN
├── models/                                # modelos treinados (.joblib)
├── results/                               # métricas, gráficos e previsões
├── main.py                                # roda as 4 etapas em ordem
├── notebook.ipynb                         # versão executável no Colab
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. O que cada etapa faz

### Etapa 1 — Análise exploratória (`analise_dados.py`)

Mostra dimensões da base, tipos, valores ausentes e o equilíbrio entre as
classes. Gera:

- `results/distribuicao_classes.png`
- `results/valores_ausentes.png`

### Etapa 2 — Treinamento (`treinamento.py`)

- Divide os dados em **treino (80%)** e **teste (20%)**, de forma
  estratificada e com semente fixa (`random_state=42`).
- Remove `session_id` dos atributos (é identificador, não padrão de ataque).
- Trata ausentes e codifica variáveis **dentro de um Pipeline**, para não
  vazar informação do teste para o treino.
- Cria a categoria `Desconhecido` para os 1.966 registros sem informação de
  criptografia (em vez de inventar AES/DES).
- Treina **Regressão Logística** (baseline simples) e **Random Forest**
  (modelo principal), com validação cruzada de 3 pastas **apenas no treino**.
- Salva os modelos (`models/*.joblib`), a partição de teste
  (`results/test_data.csv`), as versões das bibliotecas
  (`results/versoes.json`) e a configuração do experimento
  (`results/configuracao_treino.json`).

### Etapa 3 — Avaliação (`avaliacao.py`)

Calcula, no conjunto de teste:

| Métrica | O que significa |
|---|---|
| Acurácia | % de acertos no total |
| Precisão | dos alertas emitidos, quantos eram ataques de verdade |
| Recall | dos ataques reais, quantos foram detectados |
| F1-score | equilíbrio entre precisão e recall |
| FPR | % de sessões normais acusadas por engano = FP / (FP + TN) |

Gera `results/metricas.csv`, as matrizes de confusão em PNG, a importância
das variáveis e um arquivo de previsões linha a linha.

### Etapa 4 — Análise de erros (`analise_erros.py`)

Investiga **falsos positivos** (alarme falso) e **falsos negativos** (ataque
que passou). Separa os ataques em "óbvios" (caem nas regras da base) e
"disfarçados", mostrando onde o modelo acerta e onde o limite é do dataset.
Gera `results/relatorio_erros.txt`, `erros_por_grupo.csv` e
`perfil_falsos_negativos.csv`.

---

## 6. Resultados esperados (semente 42)

| Modelo | Acurácia | Precisão | Recall | F1 | FPR |
|---|---|---|---|---|---|
| Regressão Logística | 0,7170 | 0,6764 | 0,7034 | 0,6897 | 27,20% |
| Random Forest | 0,8826 | 0,9846 | 0,7491 | 0,8509 | 0,95% |

> Estes valores podem variar na terceira casa decimal se as versões das
> bibliotecas forem diferentes das fixadas em `requirements.txt`. Eles também
> são ligeiramente diferentes dos que aparecem no guia porque tratamos os
> 1.966 ausentes de `encryption_used` como a categoria `Desconhecido`, em vez
> de preenchê-los com a moda (AES/DES). Essa escolha é intencional e está
> explicada no código e na seção de limitações.

O Random Forest é o modelo escolhido: erra pouco ao acusar (precisão 98,5%) e
quase não gera alarme falso (FPR 0,95%). Em troca, deixa passar cerca de 1 em
cada 4 ataques (recall 74,9%) — um equilíbrio típico de IDS.

---

## 7. Limitações (importante para a apresentação)

- A base é **sintética**. Resultado alto aqui **não garante** desempenho em
  redes reais.
- O rótulo é **binário**: não é possível afirmar que o modelo distingue DDoS,
  brute force ou outras famílias de ataque.
- A base foi gerada por regras quase determinísticas
  (`failed_logins >= 3`, `login_attempts >= 7`, `ip_reputation_score > 0,74`).
  O modelo aprende essas regras; os ataques "disfarçados" não têm sinal nos
  atributos disponíveis, o que explica os falsos negativos.
- Não há captura de pacotes nem operação em tempo real.

---

## 8. Problemas comuns

| Erro | Solução |
|---|---|
| `Activate.ps1 não pode ser carregado` | Rode `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` e ative de novo |
| `ModuleNotFoundError: sklearn` | O `.venv` não está ativo ou as dependências não foram instaladas |
| `results/test_data.csv nao encontrado` | Rode `python src/treinamento.py` antes da avaliação |
| `Coluna-alvo 'attack_detected' nao encontrada` | O CSV não está em `dataset/` ou está com outro nome |
| Gráfico não abre | Rode com `$env:IDS_SHOW = "1"` ou abra o PNG em `results/` |

---

## 9. Trabalho em equipe (Git)

```powershell
git pull
# ... alterações ...
git status
git add .
git commit -m "Membro X: descricao da alteracao"
git push
```

**Nunca** envie para o GitHub: `.venv/`, `models/*.joblib` e
`results/test_data.csv` (já estão no `.gitignore`). Cada integrante roda o
projeto na própria máquina para gerar esses arquivos.
