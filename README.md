# Classificador de Similaridade Contextualizada

Sistema de classificação contextualizada de similaridade entre códigos C de alunos, utilizando LLM (Groq API) para inferir a dificuldade dos exercícios e aplicar regras de decisão contextualizadas.

## Visão Geral

Este sistema analisa pares de códigos similares e classifica cada par como:

- **Normal**: Similaridade esperada para o nível de dificuldade
- **Similar**: Similaridade suspeita que requer atenção
- **Equivalente**: Códigos praticamente idênticos

A classificação é contextualizada pela dificuldade do exercício, determinada automaticamente via LLM (llama-3.3-70b-versatile).

### Diferenciais

- **Classificação automática de dificuldade** via LLM com few-shot learning
- **Inferência contextualizada** usando 5 regras que consideram a dificuldade
- **Thresholds ajustáveis** por nível de dificuldade
- **Cache inteligente** para evitar chamadas repetidas à API
- **Pipeline completo** com logging detalhado e barra de progresso

## Instalação

### Pré-requisitos

- Python 3.8 ou superior
- Conta na Groq API (https://console.groq.com)

### Passo a passo

1. Clone o repositório:
```bash
cd classificador-similaridade
```

2. Crie e ative o ambiente virtual:
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

4. Configure a API key:
```bash
cp config/.env.example config/.env
```

Edite `config/.env` e adicione sua chave da Groq:
```
GROQ_API_KEY=sua_chave_aqui
LOG_LEVEL=INFO
```

## Como Usar

### PASSO 1: Preparar Inputs

Você precisa de dois inputs:

**1. CSV de similaridades** com as seguintes colunas:
- `exercicio`: ID do exercício (ex: exercicio_01)
- `aluno1`: ID do primeiro aluno
- `aluno2`: ID do segundo aluno
- `similaridade`: Valor entre 0 e 1
- `z_score`: Z-score do par

**Nota:** O sistema aceita variações nos nomes das colunas (case-insensitive):
- `exercicio`, `Exercicio`, `ex`, `exercise`
- `aluno1`, `Matricula`, `matricula1`, `student1`
- `aluno2`, `Matricula2`, `matricula2`, `student2`
- `similaridade`, `Similaridade_Max`, `sim`, `similarity`
- `z_score`, `Z_Score`, `zscore`, `z`

Exemplo (`data/input/resultado_analise_similaridade.csv`):
```csv
exercicio|aluno1|aluno2|similaridade|z_score
exercicio_01|A001|A002|0.95|2.1
exercicio_01|A003|A004|0.87|1.5
exercicio_02|A001|A005|0.70|0.8
```

**2. Enunciados dos exercícios** (arquivos `.txt`):

Crie um arquivo `.txt` para cada exercício em `data/enunciados/`:
```
data/enunciados/exercicio_01.txt
data/enunciados/exercicio_02.txt
...
```

Cada arquivo deve conter o enunciado completo do exercício.

### PASSO 2: Executar Pipeline

Execute o pipeline principal:

```bash
python pipeline.py \
  --csv data/input/resultado_analise_similaridade.csv \
  --enunciados data/enunciados \
  --few-shot data/few_shot \
  --thresholds config/thresholds.json \
  --saida outputs
```

O sistema irá:
1. Carregar o CSV e os thresholds
2. Classificar cada exercício via LLM (com progresso em tempo real)
3. Aplicar inferência contextualizada
4. Salvar resultado em `outputs/resultado_classificacao_TIMESTAMP.csv`

### PASSO 3: Analisar Outputs

O CSV de saída contém as colunas originais mais 4 novas:

- `dificuldade`: Fácil, Médio ou Difícil
- `confianca_llm`: Confiança da LLM (0-100)
- `justificativa_llm`: Explicação da classificação
- `inferencia`: **Normal**, **Similar** ou **Equivalente**

Exemplo:
```csv
exercicio|aluno1|aluno2|similaridade|z_score|dificuldade|confianca_llm|justificativa_llm|inferencia
exercicio_01|A001|A002|0.95|2.1|Fácil|95|Operações básicas|Normal
exercicio_01|A003|A004|0.99|2.6|Fácil|95|Operações básicas|Equivalente
exercicio_02|A001|A005|0.87|1.6|Médio|85|Loops aninhados|Similar
```

**Logs detalhados** em: `outputs/logs/pipeline.log`

### PASSO 4: Interpretar Resultados

**Normal**: Não requer ação. Similaridade esperada para o nível.

**Similar**: Requer atenção. Verifique manualmente:
- Compare os códigos lado a lado
- Procure por padrões suspeitos
- Considere o contexto (aulas, materiais disponíveis)

**Equivalente**: Prioridade alta. Códigos praticamente idênticos:
- Revise imediatamente
- Considere aplicar políticas acadêmicas
- Documente as evidências

## Configuração Avançada

### Ajustar Thresholds

Edite `config/thresholds.json` para ajustar os limites por dificuldade:

```json
{
  "Facil": {
    "sim_equivalente": 0.98,  // Similaridade para "Equivalente"
    "sim_similar": 0.92,       // Similaridade para "Similar"
    "z_equivalente": 2.5,      // Z-score para "Equivalente"
    "z_similar": 1.8           // Z-score para "Similar"
  },
  ...
}
```

**Recomendações:**
- Valores mais **altos** = classificação mais **rigorosa**
- Valores mais **baixos** = classificação mais **sensível**
- Ajuste baseado no histórico de falsos positivos/negativos

### Adicionar Exemplos Few-Shot

Para melhorar a classificação da LLM, adicione exemplos em `data/few_shot/`:

1. Crie um arquivo JSON seguindo o padrão:
```json
{
  "enunciado": "Texto do exercício...",
  "dificuldade": "Médio",
  "justificativa": "Requer loops aninhados e arrays",
  "conceitos": ["arrays", "loops", "comparação"],
  "linhas_esperadas": 20,
  "complexidade_cognitiva": "média"
}
```

2. Nomeie o arquivo: `{dificuldade}_{numero}.json`
   - Exemplos: `medio_04.json`, `dificil_04.json`

3. Valide o exemplo:
```bash
pytest tests/test_few_shot_dataset.py -v
```

### Usar Outro Modelo

Para usar um modelo diferente do Groq:

```bash
python pipeline.py \
  --csv data/input/resultado.csv \
  --enunciados data/enunciados \
  --modelo llama-3.1-70b-versatile
```

Modelos disponíveis: https://console.groq.com/docs/models

## Regras de Classificação

O sistema aplica 5 regras em ordem de prioridade:

### REGRA 1: Similaridade Extremamente Alta
```
SE similaridade >= sim_equivalente
ENTÃO Equivalente
```
Códigos praticamente idênticos independente do z-score.

### REGRA 2: Outlier Estatístico
```
SE z_score >= z_equivalente
ENTÃO Equivalente
```
Par é um outlier estatístico significativo.

### REGRA 3: Ambos Indicadores Elevados
```
SE similaridade >= sim_similar E z_score >= z_similar
ENTÃO Similar
```
Ambos indicadores apontam suspeita.

### REGRA 4: Convergência em Exercícios Fáceis
```
SE dificuldade = Fácil E similaridade >= 0.85
ENTÃO Normal
```
Alta similaridade é esperada em exercícios simples (convergência natural).

### REGRA 5: Caso Padrão
```
SE nenhuma regra anterior aplicada
ENTÃO Normal
```
Similaridade dentro do esperado.

**Nota:** As regras são aplicadas na ordem acima. A primeira que for satisfeita define a classificação.

## Troubleshooting

### Erro: "GROQ_API_KEY não encontrada"

**Solução:**
1. Verifique se `config/.env` existe
2. Confirme que a chave está correta
3. Reinicie o terminal/ambiente virtual

### Erro: "Coluna obrigatória não encontrada"

**Solução:**
O sistema aceita variações nos nomes das colunas. Verifique se o CSV contém pelo menos uma das variações aceitas:
- **exercicio**: `exercicio`, `Exercicio`, `ex`, `exercise`
- **aluno1**: `aluno1`, `Matricula`, `matricula1`, `student1`
- **aluno2**: `aluno2`, `Matricula2`, `matricula2`, `student2`
- **similaridade**: `similaridade`, `Similaridade_Max`, `sim`, `similarity`
- **z_score**: `z_score`, `Z_Score`, `zscore`, `z`

A mensagem de erro mostrará as colunas disponíveis no seu CSV.

### Erro: "Enunciado não encontrado"

**Solução:**
1. Verifique se o arquivo existe em `data/enunciados/`
2. O nome deve ser: `{exercicio}.txt`
3. Exemplo: para `exercicio_01`, o arquivo deve ser `exercicio_01.txt`

### Pipeline falha ao classificar

**Soluções:**
1. Verifique os logs em `outputs/logs/pipeline.log`
2. Confirme que tem créditos na conta Groq
3. Verifique a conexão com internet
4. Tente novamente (o cache evita chamadas repetidas)

### Cache desatualizado

**Solução:**
Delete o cache para reprocessar:
```bash
rm outputs/cache_classificacoes.json
```

### Muitos falsos positivos

**Solução:**
Ajuste os thresholds em `config/thresholds.json`:
- Aumente `sim_equivalente` e `z_equivalente`
- Reduza a sensibilidade gradualmente

### Muitos falsos negativos

**Solução:**
Ajuste os thresholds em `config/thresholds.json`:
- Diminua `sim_similar` e `z_similar`
- Aumente a sensibilidade gradualmente

## Desenvolvimento

### Executar Testes

Executar todos os testes:
```bash
pytest -v
```

Executar testes específicos:
```bash
pytest tests/test_inferencia.py -v
pytest tests/test_pipeline.py -v
```

Executar com cobertura:
```bash
pytest --cov=src tests/
```

### Estrutura do Projeto

```
classificador-similaridade/
├── config/
│   ├── .env                    # Configurações (não versionado)
│   ├── .env.example           # Template de configuração
│   └── thresholds.json        # Thresholds de classificação
├── data/
│   ├── enunciados/            # Enunciados dos exercícios (.txt)
│   ├── few_shot/              # Exemplos few-shot (.json)
│   └── input/                 # CSVs de entrada (não versionado)
├── src/
│   ├── analysis/
│   │   └── inferencia.py      # Motor de decisão contextualizada
│   ├── llm/
│   │   ├── classificador.py   # Interface Groq API
│   │   └── prompt_templates.py # Templates de prompts
│   └── utils/
│       ├── file_handler.py    # Manipulação de arquivos
│       └── logger.py          # Sistema de logging
├── tests/                     # Testes automatizados
├── outputs/                   # Resultados e logs (não versionado)
├── pipeline.py                # Script principal
├── requirements.txt           # Dependências
└── README.md                  # Este arquivo
```

### Padrões de Código

- **Type hints obrigatórios** em todas as funções
- **Docstrings** no formato Google
- **Commits em português BR** sem emojis
- **Nomenclatura**: "Equivalente" e "Similar" (não "Cola" ou "Suspeito")

### Workflow de Desenvolvimento

1. Implementar funcionalidade
2. Escrever testes
3. Executar `pytest`
4. Se passar → commit
5. Formato do commit: `implementa {feature}`

Exemplo:
```bash
# Implementar
vim src/nova_feature.py

# Testar
pytest tests/test_nova_feature.py -v

# Se passar
git add .
git commit -m "implementa nova feature de validacao"
```

### Adicionar Nova Funcionalidade

1. Crie o módulo em `src/`
2. Adicione testes em `tests/test_{modulo}.py`
3. Execute testes: `pytest tests/test_{modulo}.py -v`
4. Atualize documentação se necessário
5. Commit seguindo os padrões

## Arquitetura

### Fluxo de Dados

```
CSV Entrada → Pipeline → LLM (Classificação) → Inferência → CSV Saída
                ↓           ↓                      ↓
            Thresholds   Few-Shot              5 Regras
```

### Componentes Principais

1. **file_handler.py**: Manipulação de arquivos (CSV, JSON, texto)
2. **logger.py**: Sistema de logging configurável
3. **prompt_templates.py**: Templates e parsing de prompts LLM
4. **classificador.py**: Interface com Groq API + cache + retry
5. **inferencia.py**: Motor de decisão com 5 regras contextualizadas
6. **pipeline.py**: Orquestração completa do fluxo

### Tecnologias

- **Python 3.8+**
- **Groq API** (llama-3.3-70b-versatile)
- **pandas** para manipulação de dados
- **pytest** para testes
- **tqdm** para barras de progresso

## Licença

Este projeto foi desenvolvido para fins acadêmicos.

## Suporte

Para reportar problemas ou sugerir melhorias, abra uma issue no repositório.

---

**Versão:** 1.0.0
**Última atualização:** 2025
