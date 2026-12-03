# Projeto_ETAI_26-27
# Tópicos Exploratórios em Inteligência Artificial — 2026/27

## Everything & Then Some, Ltd.

### Enquadramento do projeto

O presente projeto tem como objetivo o desenvolvimento de uma solução de aprendizagem automática (Machine Learning) destinada à previsão do comportamento de compra dos clientes de uma empresa grossista.

A solução contempla dois problemas de modelação preditiva:

- **Classificação:** previsão da ocorrência de uma nova compra nos 90 dias subsequentes à transação atual.
- **Regressão:** estimação do montante total que o cliente irá despender nesse período, caso volte a efetuar compras.

### Estrutura do projeto

| Diretório ou ficheiro | Descrição |
|---|---|
| `data/raw/` | Conjuntos de dados originais |
| `data/processed/` | Conjuntos de dados após tratamento |
| `notebooks/` | Análise exploratória e experiências de modelação |
| `src/` | Código-fonte da solução |
| `models/` | Modelos treinados |
| `outputs/` | Resultados e previsões |
| `tests/` | Testes de validação do código |
| `config.yaml` | Configuração centralizada do projeto |
| `DECISIONS.md` | Registo das decisões metodológicas |
| `requirements.txt` | Dependências do projeto |
| `Pipfile` | Configuração do ambiente Pipenv |
| `Pipfile.lock` | Versões das dependências |

### Configuração do ambiente

O projeto está a ser desenvolvido em Python 3.12.

Após clonar o repositório, deverão ser instaladas as dependências através de um dos seguintes métodos:

**Opção 1 — Pipenv**

`pipenv sync`

**Opção 2 — Ambiente virtual Python**

`python -m pip install -r requirements.txt`

### Conjuntos de dados

Por motivos de organização e separação entre código e dados, os ficheiros CSV originais não são armazenados no repositório.

Cada elemento deverá criar, se necessário, o diretório `data/raw/` e colocar nele os quatro ficheiros disponibilizados no âmbito da unidade curricular:

- `train.csv`
- `test.csv`
- `clientes.csv`
- `sample_submission.csv`

Os ficheiros originais não deverão ser modificados diretamente.

### Estado atual do projeto

- [x] Configuração do ambiente de desenvolvimento
- [x] Criação da estrutura do projeto
- [x] Configuração das dependências
- [x] Configuração centralizada do projeto
- [x] Carregamento dos conjuntos de dados
- [x] Caracterização dimensional dos conjuntos de dados
- [x] Inspeção inicial dos dados
- [x] Identificação e caracterização das variáveis
- [ ] Caracterização semântica das variáveis
- [ ] Avaliação da qualidade dos dados
- [ ] Análise estatística descritiva
- [ ] Análise das variáveis-alvo
- [ ] Análise temporal
- [ ] Limpeza e pré-processamento dos dados
- [ ] Criação e seleção de variáveis
- [ ] Desenvolvimento do modelo de classificação
- [ ] Desenvolvimento do modelo de regressão
- [ ] Otimização dos modelos
- [ ] Explicabilidade dos modelos
- [ ] Integração e disponibilização da solução
- [ ] Submissão final na plataforma Kaggle

### Próxima etapa

Prosseguir com a secção 4 — Caracterização semântica das variáveis, no notebook `notebooks/01_data_exploration.ipynb`.

### Convenções de desenvolvimento

A documentação, os apontamentos metodológicos e a interpretação dos resultados deverão ser redigidos em português de Portugal, com linguagem académica.

Os nomes dos ficheiros, das variáveis, das funções e os comentários técnicos do código deverão ser mantidos em inglês.
