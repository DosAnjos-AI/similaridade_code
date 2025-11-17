import pytest
from src.llm.prompt_templates import (
    TEMPLATE_CLASSIFICACAO,
    montar_prompt_classificacao,
    parsear_resposta_llm
)


class TestPromptTemplates:
    """Testes para templates de prompts da LLM."""

    def test_template_classificacao_existe(self) -> None:
        """Testa se o template de classificação existe e não está vazio."""
        assert TEMPLATE_CLASSIFICACAO is not None
        assert len(TEMPLATE_CLASSIFICACAO) > 0
        assert "{exemplos_few_shot}" in TEMPLATE_CLASSIFICACAO
        assert "{enunciado}" in TEMPLATE_CLASSIFICACAO

    def test_montar_prompt_sem_exemplos(self) -> None:
        """Testa montagem de prompt sem exemplos."""
        enunciado = "Faça um programa que leia dois números e imprima a soma."
        prompt = montar_prompt_classificacao(enunciado)

        assert enunciado in prompt
        assert "DIFICULDADE:" in prompt
        assert "CONFIANCA:" in prompt
        assert "JUSTIFICATIVA:" in prompt
        assert "Fácil" in prompt
        assert "Médio" in prompt
        assert "Difícil" in prompt

    def test_montar_prompt_com_exemplos(self) -> None:
        """Testa montagem de prompt com exemplos few-shot."""
        enunciado = "Implemente um algoritmo de ordenação."
        exemplos = [
            "Exemplo 1: Soma de dois números - Fácil",
            "Exemplo 2: Fibonacci recursivo - Difícil"
        ]

        prompt = montar_prompt_classificacao(enunciado, exemplos)

        assert enunciado in prompt
        assert exemplos[0] in prompt
        assert exemplos[1] in prompt

    def test_montar_prompt_com_lista_vazia(self) -> None:
        """Testa montagem de prompt com lista de exemplos vazia."""
        enunciado = "Calcule o fatorial de um número."
        prompt = montar_prompt_classificacao(enunciado, [])

        assert enunciado in prompt
        assert "(Nenhum exemplo fornecido)" in prompt

    def test_parsear_resposta_valida_facil(self) -> None:
        """Testa parse de resposta válida com dificuldade Fácil."""
        resposta = """DIFICULDADE: Fácil
CONFIANCA: 95
JUSTIFICATIVA: Exercício envolve apenas operações aritméticas básicas"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["dificuldade"] == "Fácil"
        assert resultado["confianca"] == "95"
        assert "operações aritméticas" in resultado["justificativa"]

    def test_parsear_resposta_valida_medio(self) -> None:
        """Testa parse de resposta válida com dificuldade Médio."""
        resposta = """DIFICULDADE: Médio
CONFIANCA: 80
JUSTIFICATIVA: Requer uso de loops aninhados e arrays"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["dificuldade"] == "Médio"
        assert resultado["confianca"] == "80"

    def test_parsear_resposta_valida_dificil(self) -> None:
        """Testa parse de resposta válida com dificuldade Difícil."""
        resposta = """DIFICULDADE: Difícil
CONFIANCA: 70
JUSTIFICATIVA: Algoritmo complexo com recursão e otimização"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["dificuldade"] == "Difícil"
        assert resultado["confianca"] == "70"

    def test_parsear_resposta_com_texto_extra(self) -> None:
        """Testa parse de resposta com texto adicional antes/depois."""
        resposta = """Analisando o exercício...

DIFICULDADE: Médio
CONFIANCA: 85
JUSTIFICATIVA: Usa estruturas condicionais aninhadas

Espero ter ajudado!"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["dificuldade"] == "Médio"
        assert resultado["confianca"] == "85"

    def test_parsear_resposta_confianca_limite_inferior(self) -> None:
        """Testa parse com confiança no limite inferior (0)."""
        resposta = """DIFICULDADE: Fácil
CONFIANCA: 0
JUSTIFICATIVA: Teste de limite"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["confianca"] == "0"

    def test_parsear_resposta_confianca_limite_superior(self) -> None:
        """Testa parse com confiança no limite superior (100)."""
        resposta = """DIFICULDADE: Difícil
CONFIANCA: 100
JUSTIFICATIVA: Teste de limite"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["confianca"] == "100"

    def test_parsear_resposta_campo_faltando(self) -> None:
        """Testa parse de resposta com campo faltando."""
        resposta = """DIFICULDADE: Fácil
CONFIANCA: 90"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is None

    def test_parsear_resposta_dificuldade_invalida(self) -> None:
        """Testa parse com dificuldade inválida."""
        resposta = """DIFICULDADE: MuitoFácil
CONFIANCA: 85
JUSTIFICATIVA: Teste inválido"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is None

    def test_parsear_resposta_confianca_negativa(self) -> None:
        """Testa parse com confiança negativa."""
        resposta = """DIFICULDADE: Médio
CONFIANCA: -10
JUSTIFICATIVA: Valor inválido"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is None

    def test_parsear_resposta_confianca_acima_100(self) -> None:
        """Testa parse com confiança acima de 100."""
        resposta = """DIFICULDADE: Difícil
CONFIANCA: 150
JUSTIFICATIVA: Valor inválido"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is None

    def test_parsear_resposta_confianca_nao_numerica(self) -> None:
        """Testa parse com confiança não numérica."""
        resposta = """DIFICULDADE: Fácil
CONFIANCA: alta
JUSTIFICATIVA: Valor inválido"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is None

    def test_parsear_resposta_vazia(self) -> None:
        """Testa parse de resposta vazia."""
        resultado = parsear_resposta_llm("")

        assert resultado is None

    def test_parsear_resposta_none(self) -> None:
        """Testa parse de resposta None."""
        resultado = parsear_resposta_llm(None)

        assert resultado is None

    def test_parsear_resposta_tipo_invalido(self) -> None:
        """Testa parse com tipo inválido (não string)."""
        resultado = parsear_resposta_llm(123)

        assert resultado is None

    def test_parsear_resposta_case_insensitive(self) -> None:
        """Testa parse com diferentes casos (maiúsculas/minúsculas)."""
        resposta = """dificuldade: Médio
confianca: 75
justificativa: Teste de case sensitivity"""

        resultado = parsear_resposta_llm(resposta)

        assert resultado is not None
        assert resultado["dificuldade"] == "Médio"
        assert resultado["confianca"] == "75"
