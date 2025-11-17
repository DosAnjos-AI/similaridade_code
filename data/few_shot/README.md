# Exemplos Few-Shot para Classificação

Este diretório contém exemplos de exercícios classificados que são usados para treinar o modelo LLM via few-shot learning.

## Estrutura dos Arquivos

Cada arquivo JSON deve seguir o seguinte formato:

```json
{
  "enunciado": "Texto completo do enunciado do exercício",
  "dificuldade": "Fácil|Médio|Difícil",
  "justificativa": "Explicação da classificação",
  "conceitos": ["conceito1", "conceito2", "conceito3"],
  "linhas_esperadas": 10,
  "complexidade_cognitiva": "baixa|média|alta"
}
```

## Campos Obrigatórios

- **enunciado**: Texto completo do enunciado do exercício
- **dificuldade**: Uma das três opções: "Fácil", "Médio" ou "Difícil"
- **justificativa**: Explicação breve e objetiva da classificação
- **conceitos**: Lista de conceitos de programação envolvidos
- **linhas_esperadas**: Número aproximado de linhas de código esperadas
- **complexidade_cognitiva**: "baixa", "média" ou "alta"

## Convenções de Nomenclatura

- Arquivos devem seguir o padrão: `{dificuldade}_{numero}.json`
- Exemplos: `facil_01.json`, `medio_01.json`, `dificil_01.json`
- Use numeração sequencial: 01, 02, 03, etc.

## Distribuição Recomendada

- Mínimo 3 exemplos por nível de dificuldade
- Variar conceitos e tipos de exercícios
- Manter justificativas consistentes com os critérios do sistema

## Como Adicionar Novos Exemplos

1. Crie um novo arquivo JSON seguindo a nomenclatura
2. Preencha todos os campos obrigatórios
3. Execute os testes de validação: `pytest tests/test_few_shot_dataset.py`
4. Se os testes passarem, o exemplo está válido
