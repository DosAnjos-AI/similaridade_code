import re
from typing import Dict, List, Optional


TEMPLATE_CLASSIFICACAO = """Você é um assistente especializado em classificar a dificuldade de exercícios de programação em C.

## NÍVEIS DE DIFICULDADE

**Fácil**: Exercícios que exigem apenas conceitos básicos de programação:
- Operações aritméticas simples
- Entrada e saída básica (scanf/printf)
- Estruturas condicionais simples (if/else)
- Loops simples (for/while com uma variável)

**Médio**: Exercícios que exigem raciocínio intermediário:
- Múltiplas estruturas condicionais aninhadas
- Loops aninhados ou com lógica mais complexa
- Manipulação de strings básica
- Vetores e operações simples com arrays
- Funções com lógica moderada

**Difícil**: Exercícios que exigem raciocínio avançado:
- Algoritmos complexos (ordenação, busca avançada)
- Manipulação complexa de strings
- Recursão
- Estruturas de dados avançadas (matrizes multidimensionais, ponteiros)
- Problemas que exigem otimização ou múltiplas etapas de processamento

## EXEMPLOS DE CLASSIFICAÇÃO

{exemplos_few_shot}

## EXERCÍCIO A CLASSIFICAR

{enunciado}

## INSTRUÇÕES

Analise o exercício acima e forneça sua classificação no formato exato abaixo:

DIFICULDADE: [Fácil|Médio|Difícil]
CONFIANCA: [0-100]
JUSTIFICATIVA: [Explicação breve da classificação em uma linha]

Importante:
- DIFICULDADE deve ser exatamente "Fácil", "Médio" ou "Difícil"
- CONFIANCA deve ser um número entre 0 e 100
- JUSTIFICATIVA deve ser concisa e objetiva
"""


def montar_prompt_classificacao(enunciado: str, exemplos: List[str] = None) -> str:
    """
    Monta o prompt de classificação de dificuldade com exemplos few-shot opcionais.

    Args:
        enunciado: Texto do enunciado do exercício a ser classificado
        exemplos: Lista de strings com exemplos de classificações anteriores

    Returns:
        Prompt completo formatado
    """
    if exemplos is None:
        exemplos = []

    # Formata os exemplos
    if exemplos:
        exemplos_formatados = "\n\n".join(exemplos)
    else:
        exemplos_formatados = "(Nenhum exemplo fornecido)"

    # Monta o prompt final
    prompt = TEMPLATE_CLASSIFICACAO.format(
        exemplos_few_shot=exemplos_formatados,
        enunciado=enunciado.strip()
    )

    return prompt


def parsear_resposta_llm(resposta: str) -> Optional[Dict[str, str]]:
    """
    Parseia a resposta do LLM extraindo dificuldade, confiança e justificativa.

    Args:
        resposta: Texto da resposta do LLM

    Returns:
        Dicionário com 'dificuldade', 'confianca' e 'justificativa', ou None se inválido
    """
    if not resposta or not isinstance(resposta, str):
        return None

    # Padrões de regex para extrair os campos
    pattern_dificuldade = r'DIFICULDADE:\s*(Fácil|Médio|Difícil)'
    pattern_confianca = r'CONFIANCA:\s*(\d+)'
    pattern_justificativa = r'JUSTIFICATIVA:\s*(.+?)(?:\n|$)'

    # Extrai os campos
    match_dificuldade = re.search(pattern_dificuldade, resposta, re.IGNORECASE)
    match_confianca = re.search(pattern_confianca, resposta, re.IGNORECASE)
    match_justificativa = re.search(pattern_justificativa, resposta, re.IGNORECASE)

    # Valida se todos os campos foram encontrados
    if not (match_dificuldade and match_confianca and match_justificativa):
        return None

    dificuldade = match_dificuldade.group(1)
    confianca_str = match_confianca.group(1)
    justificativa = match_justificativa.group(1).strip()

    # Valida confiança
    try:
        confianca_int = int(confianca_str)
        if not (0 <= confianca_int <= 100):
            return None
    except ValueError:
        return None

    # Valida dificuldade
    if dificuldade not in ["Fácil", "Médio", "Difícil"]:
        return None

    return {
        "dificuldade": dificuldade,
        "confianca": confianca_str,
        "justificativa": justificativa
    }
