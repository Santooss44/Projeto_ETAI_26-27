# Projeto_ETAI_26-27
# Tópicos Exploratórios em Inteligência Artificial, 2026/27 (Grupo 24)

## Everything & Then Some, Ltd.

### Enquadramento do projeto

O projeto desenvolve uma solução de aprendizagem automática para prever o comportamento de compra dos clientes de uma empresa grossista. Para cada compra nova de um cliente, a solução responde a duas perguntas:

- **Classificação:** o cliente volta a comprar nos 90 dias seguintes (`repeat_purchase_90d`)?
- **Regressão:** se voltar, quanto gasta nesses 90 dias (`spend_next_90d`, em euros)?

A regressão só é aplicada às compras que o classificador prevê como regresso.

### Estrutura do projeto

| Diretório ou ficheiro | Descrição |
|---|---|
| `data/raw/` | Conjuntos de dados originais (não incluídos no repositório) |
| `notebooks/01_data_exploration.ipynb` | Análise exploratória e decisões de limpeza |
| `notebooks/02_classification.ipynb` | Validação temporal, modelos de base, verificações de fuga de informação, pré-processamento e feature engineering |
| `notebooks/03_tuning.ipynb` | Seleção de variáveis, afinação dos sete algoritmos de classificação e limiar de decisão |
| `notebooks/04_regression.ipynb` | Regressão do gasto: alvo, escala do alvo, cinco algoritmos, seleção, afinação, modelo final e coerência com a classificação |
| `notebooks/05_explainability.ipynb` | SHAP e LIME dos dois modelos; objetivo extra: erros por tipo de cliente e calibração (secção 4) |
| `notebooks/06_final_evaluation.ipynb` | Avaliação final no último período, reservado durante a afinação |
| `tests/` | Testes unitários (limpeza, validação temporal, variáveis, ausência de fuga de informação, histórico da interface e previsões) |
| `src/` | Código da solução (limpeza, variáveis, pré-processamento, modelos, validação, afinação, explicabilidade) |
| `main.py` | Treino dos dois modelos finais, dos dados originais aos modelos gravados |
| `predict.py` | Previsão em lote (por omissão, `test.csv`) |
| `client.py` | Interface de cliente: previsão para uma compra nova |
| `examples/` | Duas compras de exemplo para a interface (cliente existente e cliente novo) |
| `models/` | Modelos treinados, criados pelo `main.py` |
| `outputs/` | Previsões, criadas pelo `predict.py` |
| `config.yaml` | Todas as escolhas que podem mudar sem alterar o código |
| `DECISIONS.md` | Registo das decisões metodológicas e da respetiva evidência |
| `requirements.txt`, `Pipfile` | Dependências do projeto |

### Instalação

O projeto foi desenvolvido em Python 3.12. Os comandos seguintes correm na pasta do projeto, depois de clonar o repositório.

**Mac (Terminal)**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

No Windows, se o PowerShell bloquear a ativação, pode correr-se antes `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, ou usar a Linha de Comandos com `.venv\Scripts\activate.bat`.

### Dados

Os quatro ficheiros fornecidos na unidade curricular são colocados em `data/raw/`, sem alterações:

- `train.csv`
- `test.csv`
- `clientes.csv`
- `sample_submission.csv`

### Como correr

Com o ambiente ativado, na pasta do projeto (os comandos são iguais em Mac e Windows):

```bash
python main.py
python predict.py
python client.py examples/returning_customer.json
python client.py examples/new_customer.json
```

1. `python main.py` limpa os dados de treino, treina o classificador e o modelo do gasto com as escolhas da secção `final` do `config.yaml` e grava-os em `models/`.
2. `python predict.py` carrega os modelos gravados, sem voltar a treinar, e prevê `test.csv`. Escreve a submissão do Kaggle em `outputs/submission.csv` (`ID`, `repeat_purchase_90d`) e o gasto das compras com regresso previsto em `outputs/regression_predictions.csv` (`ID`, `repeat_purchase_90d`, `spend_next_90d`). Pode receber outro ficheiro com as colunas de `test.csv`: `python predict.py compras.csv`.
3. `python client.py` é a interface para uma compra nova. Recebe os dados da própria compra (cliente, data, valores, pagamento, transporte, armazém, vendedor), num ficheiro JSON como os de `examples/` ou, sem argumento, perguntados no terminal. O histórico do cliente nessa data é calculado a partir das suas compras anteriores no treino; um cliente sem compras anteriores é tratado como cliente novo. A interface devolve a probabilidade de regresso, a decisão e o gasto previsto nos 90 dias seguintes.

Os testes correm com `python -m unittest discover -s tests`.

Os notebooks documentam as experiências que levaram às escolhas finais. Correm por ordem, com o mesmo ambiente; os notebooks 03 e 04 demoram cerca de 8 minutos cada. O `main.py` demora cerca de 2 minutos.

### Solução final

| Tarefa | Modelo | Validação temporal (4 folds, intervalo de 90 dias) |
|---|---|---|
| Classificação | XGBoost afinado com o Optuna, limiar de decisão 0,40 | AUC 0,791; F1 0,755 |
| Regressão | Regressão linear sobre o gasto do último ano (`spend_365d`), corrigida por um Gradient Boosting afinado com o Optuna e treinado com os erros da reta | RMSE 1 934 €; MAE 1 228 €; R² 0,440 |

No último período, reservado durante a afinação (notebook 06): AUC 0,811 e F1 0,785 na classificação; RMSE 2 246 €, MAE 1 225 € e R² 0,523 na regressão. No Kaggle (score público), F1 0,804.

### Convenções de desenvolvimento

A documentação, os apontamentos metodológicos e a interpretação dos resultados são redigidos em português de Portugal, com linguagem académica. Os nomes dos ficheiros, das variáveis, das funções e os comentários técnicos do código são mantidos em inglês.
