# Everything & Then Some: regresso e gasto dos clientes

**Tópicos Exploratórios em Inteligência Artificial, 2026/27 · NOVA IMS · Grupo 24**

| Nome | Número |
|---|---|
| Duarte Santos | 20260564 |
| João Tomás Prata Rocha | 20260600 |
| José Cabeças | 20260659 |

## Enquadramento

O projeto desenvolve uma solução de aprendizagem automática para prever o comportamento de compra dos clientes de uma empresa grossista. Para cada compra nova de um cliente, a solução responde a duas perguntas:

- **Classificação:** o cliente volta a comprar nos 90 dias seguintes (`repeat_purchase_90d`)?
- **Regressão:** se voltar, quanto gasta nesses 90 dias (`spend_next_90d`, em euros)?

O gasto só é previsto para as compras que o classificador prevê como regresso.

## Abordagem

Os dados são limpos com as regras do notebook 01, aplicadas da mesma forma ao treino, ao teste e a cada compra nova: os valores impossíveis passam a vazio, o valor médio das compras é recalculado e, só no treino, removem-se as 65 linhas vazias e recuperam-se 125 gastos em falta. Como o teste é posterior ao treino, toda a avaliação usa uma validação temporal com quatro blocos e 90 dias de intervalo entre treino e validação, e o pré-processamento, as variáveis novas e a seleção de variáveis ficam dentro do pipeline. Na classificação comparam-se sete algoritmos afinados com o Optuna, com a `random_noise` como referência na seleção, e o limiar de decisão é escolhido para o F1 da competição. Na regressão, nenhum algoritmo afinado bate uma reta sobre o gasto do último ano, pelo que o modelo final é essa reta corrigida por um Gradient Boosting treinado com os seus erros. O notebook 06 repete a afinação sem o último período e avalia-o uma única vez. Cada decisão e a respetiva evidência estão no `DECISIONS.md`.

## Resultados

| Tarefa | Modelo | Validação temporal (4 folds, intervalo de 90 dias) |
|---|---|---|
| Classificação | XGBoost afinado com o Optuna, limiar de decisão 0,40 | AUC 0,791; F1 0,755 |
| Regressão | Regressão linear sobre `spend_365d`, corrigida por um Gradient Boosting treinado com os erros da reta | RMSE 1 934 €; MAE 1 228 €; R² 0,440 |

No último período, avaliado uma única vez (notebook 06): AUC 0,811 e F1 0,785 na classificação; RMSE 2 246 €, MAE 1 225 € e R² 0,523 na regressão. No Kaggle (equipa `ATI_Group_24`, score público): F1 0,804.

## Conclusões

O que mais prevê o regresso é a frequência de compra no último ano: nas previsões de validação, regressam 27% dos clientes sem compras no último ano e 98% dos que compraram 12 ou mais vezes. O modelo acrescenta mais informação nos clientes com 3 a 11 compras no último ano, onde o regresso é incerto e onde uma ação comercial pode fazer diferença. O gasto dos 90 dias seguintes acompanha sobretudo o gasto do último ano; como o erro cresce com o tamanho do cliente, a previsão do gasto deve ser lida como uma ordem de grandeza. As probabilidades estão calibradas e podem ser usadas como tal. A discussão completa está no notebook 05, secção 6.

## Estrutura do projeto

| Diretório ou ficheiro | Descrição |
|---|---|
| `data/raw/` | Os quatro ficheiros fornecidos, sem alterações |
| `notebooks/01_data_exploration.ipynb` | Análise exploratória e decisões de limpeza |
| `notebooks/02_classification.ipynb` | Validação temporal, modelos de referência, verificações de fuga de informação, pré-processamento e variáveis novas |
| `notebooks/03_tuning.ipynb` | Seleção de variáveis, afinação dos sete algoritmos de classificação e limiar de decisão |
| `notebooks/04_regression.ipynb` | Regressão do gasto: escala do alvo, cinco algoritmos, seleção, afinação, modelo final e coerência com a classificação |
| `notebooks/05_explainability.ipynb` | SHAP e LIME dos dois modelos; objetivo extra: erros por tipo de cliente e calibração (secção 4); discussão para o negócio (secção 6) |
| `notebooks/06_final_evaluation.ipynb` | Avaliação final no último período |
| `src/` | Código da solução (limpeza, variáveis, pré-processamento, modelos, validação, afinação, explicabilidade) |
| `tests/` | Testes unitários (limpeza, validação temporal, variáveis, ausência de fuga de informação, histórico da interface e previsões) |
| `main.py` | Treino dos dois modelos finais, dos dados originais aos modelos gravados |
| `predict.py` | Previsão em lote (por omissão, `test.csv`) |
| `client.py` | Interface de cliente: previsão para uma compra nova |
| `examples/` | Duas compras de exemplo para a interface (cliente existente e cliente novo) |
| `models/`, `outputs/` | Modelos e previsões, criados pelo `main.py` e pelo `predict.py` |
| `config.yaml` | Todas as escolhas que podem mudar sem alterar o código |
| `DECISIONS.md` | Registo das decisões metodológicas e da respetiva evidência |
| `requirements.txt`, `Pipfile`, `Pipfile.lock` | Dependências do projeto |

## Instalação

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

No Windows, se o PowerShell bloquear a ativação, pode correr-se antes `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, ou usar a Linha de Comandos com `.venv\Scripts\activate.bat`. Em alternativa, com o pipenv: `pipenv install` e `pipenv shell`.

## Como correr

Com o ambiente ativado, na pasta do projeto (os comandos são iguais em Mac e Windows):

```bash
python main.py
python predict.py
python client.py examples/returning_customer.json
python client.py examples/new_customer.json
```

1. `python main.py` limpa os dados de treino, treina os dois modelos com as escolhas da secção `final` do `config.yaml` e grava-os em `models/` (menos de 10 segundos).
2. `python predict.py` carrega os modelos, sem treinar, e prevê `test.csv`. Escreve a submissão do Kaggle em `outputs/submission.csv` (`ID`, `repeat_purchase_90d`) e o gasto das compras com regresso previsto em `outputs/regression_predictions.csv` (`ID`, `repeat_purchase_90d`, `spend_next_90d`). Aceita outro ficheiro com as colunas de `test.csv`: `python predict.py compras.csv`. Com a semente fixa do `config.yaml`, reproduz exatamente a submissão enviada ao Kaggle.
3. `python client.py` é a interface para uma compra nova. Recebe os dados da própria compra num ficheiro JSON como os de `examples/` ou, sem argumento, perguntados no terminal. O histórico do cliente é calculado a partir das suas compras anteriores no treino; um cliente sem compras anteriores é tratado como novo. Devolve a probabilidade de regresso, a decisão e o gasto previsto nos 90 dias seguintes.

Os testes correm com `python -m unittest discover -s tests`. Os notebooks documentam as experiências que levaram às escolhas finais e correm por ordem, com o mesmo ambiente; os notebooks 02, 03, 04 e 06 demoram entre 3 e 8 minutos cada.

## Convenções

A documentação e a interpretação dos resultados estão em português de Portugal; os nomes dos ficheiros, das variáveis e das funções e os comentários do código estão em inglês.

## Utilização de ferramentas de IA

Neste projeto foi utilizado um assistente de IA (Claude, da Anthropic) na escrita de algumas partes do código. As decisões metodológicas, registadas no `DECISIONS.md`, foram tomadas pelos autores com base nos resultados das experiências. Todos os resultados foram verificados ao correr o código, que os autores reveram e sabem explicar.
