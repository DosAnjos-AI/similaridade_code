import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.llm.classificador import ClassificadorDificuldade


@pytest.fixture
def mock_groq_client():
    """Mock do cliente Groq."""
    with patch('src.llm.classificador.Groq') as mock_groq:
        mock_client = MagicMock()
        mock_groq.return_value = mock_client
        yield mock_client


@pytest.fixture
def mock_env():
    """Mock das variáveis de ambiente."""
    with patch.dict(os.environ, {'GROQ_API_KEY': 'test_api_key'}):
        yield


@pytest.fixture
def temp_cache_dir():
    """Diretório temporário para cache."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def classificador(mock_env, mock_groq_client, temp_cache_dir):
    """Fixture do classificador com mocks."""
    with patch('src.llm.classificador.load_dotenv'):
        clf = ClassificadorDificuldade()
        # Sobrescreve o cache_path para usar o diretório temporário
        clf.cache_path = Path(temp_cache_dir) / 'cache_classificacoes.json'
        clf.cache = {}
        return clf


class TestClassificadorDificuldade:
    """Testes para a classe ClassificadorDificuldade."""

    def test_init_sem_api_key(self, mock_groq_client) -> None:
        """Testa inicialização sem GROQ_API_KEY."""
        with patch.dict(os.environ, {}, clear=True):
            with patch('src.llm.classificador.load_dotenv'):
                with pytest.raises(ValueError, match="GROQ_API_KEY não encontrada"):
                    ClassificadorDificuldade()

    def test_init_com_api_key(self, mock_env, mock_groq_client) -> None:
        """Testa inicialização com GROQ_API_KEY."""
        with patch('src.llm.classificador.load_dotenv'):
            classificador = ClassificadorDificuldade()
            assert classificador.modelo == 'llama-3.3-70b-versatile'
            assert isinstance(classificador.exemplos_few_shot, list)
            assert len(classificador.exemplos_few_shot) == 0

    def test_init_com_modelo_customizado(self, mock_env, mock_groq_client) -> None:
        """Testa inicialização com modelo customizado."""
        with patch('src.llm.classificador.load_dotenv'):
            classificador = ClassificadorDificuldade(modelo='outro-modelo')
            assert classificador.modelo == 'outro-modelo'

    def test_gerar_hash_enunciado(self, classificador) -> None:
        """Testa geração de hash do enunciado."""
        enunciado1 = "Faça um programa que leia dois números"
        enunciado2 = "Faça um programa que leia dois números"
        enunciado3 = "Faça um programa diferente"

        hash1 = classificador._gerar_hash_enunciado(enunciado1)
        hash2 = classificador._gerar_hash_enunciado(enunciado2)
        hash3 = classificador._gerar_hash_enunciado(enunciado3)

        assert hash1 == hash2
        assert hash1 != hash3
        assert len(hash1) == 32  # MD5 tem 32 caracteres em hex

    def test_carregar_exemplos_few_shot(self, classificador) -> None:
        """Testa carregamento de exemplos few-shot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivos de exemplo
            exemplo1 = Path(tmpdir) / 'exemplo1.txt'
            exemplo2 = Path(tmpdir) / 'exemplo2.txt'

            exemplo1.write_text('Exemplo 1 de classificação', encoding='utf-8')
            exemplo2.write_text('Exemplo 2 de classificação', encoding='utf-8')

            classificador.carregar_exemplos_few_shot(tmpdir)

            assert len(classificador.exemplos_few_shot) == 2
            assert 'Exemplo 1 de classificação' in classificador.exemplos_few_shot
            assert 'Exemplo 2 de classificação' in classificador.exemplos_few_shot

    def test_carregar_exemplos_diretorio_inexistente(self, classificador) -> None:
        """Testa carregamento de exemplos de diretório inexistente."""
        classificador.carregar_exemplos_few_shot('/caminho/inexistente')
        assert len(classificador.exemplos_few_shot) == 0

    def test_chamar_groq_sucesso(self, classificador, mock_groq_client) -> None:
        """Testa chamada à API Groq com sucesso."""
        # Mock da resposta da API
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "DIFICULDADE: Fácil\nCONFIANCA: 90\nJUSTIFICATIVA: Teste"

        classificador.cliente.chat.completions.create = Mock(return_value=mock_response)

        resultado = classificador._chamar_groq("prompt de teste")

        assert resultado is not None
        assert "DIFICULDADE: Fácil" in resultado
        classificador.cliente.chat.completions.create.assert_called_once()

    def test_chamar_groq_retry(self, classificador, mock_groq_client) -> None:
        """Testa retry em caso de falha na API."""
        # Mock que falha 2 vezes e depois funciona
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "DIFICULDADE: Médio\nCONFIANCA: 85\nJUSTIFICATIVA: OK"

        classificador.cliente.chat.completions.create = Mock(
            side_effect=[
                Exception("Erro 1"),
                Exception("Erro 2"),
                mock_response
            ]
        )

        with patch('time.sleep'):  # Mock sleep para não esperar de verdade
            resultado = classificador._chamar_groq("prompt de teste", max_tentativas=3)

        assert resultado is not None
        assert "DIFICULDADE: Médio" in resultado
        assert classificador.cliente.chat.completions.create.call_count == 3

    def test_chamar_groq_falha_total(self, classificador, mock_groq_client) -> None:
        """Testa falha total após todas as tentativas."""
        classificador.cliente.chat.completions.create = Mock(
            side_effect=Exception("Erro persistente")
        )

        with patch('time.sleep'):
            resultado = classificador._chamar_groq("prompt de teste", max_tentativas=3)

        assert resultado is None
        assert classificador.cliente.chat.completions.create.call_count == 3

    def test_classificar_sem_cache(self, classificador, mock_groq_client) -> None:
        """Testa classificação sem usar cache."""
        # Mock da resposta da API
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """DIFICULDADE: Fácil
CONFIANCA: 95
JUSTIFICATIVA: Exercício envolve apenas operações básicas"""

        classificador.cliente.chat.completions.create = Mock(return_value=mock_response)

        enunciado = "Faça um programa que leia dois números e imprima a soma"
        resultado = classificador.classificar(enunciado, usar_cache=False)

        assert resultado is not None
        assert resultado['dificuldade'] == 'Fácil'
        assert resultado['confianca'] == '95'
        assert 'operações básicas' in resultado['justificativa']
        assert resultado['nome'] == 'Faça um programa que leia dois números e imprima a soma'

    def test_classificar_com_cache_hit(self, classificador) -> None:
        """Testa classificação usando cache (hit)."""
        enunciado = "Programa de teste"
        hash_enunciado = classificador._gerar_hash_enunciado(enunciado)

        # Adiciona resultado no cache (formato antigo sem "nome")
        classificador.cache[hash_enunciado] = {
            'dificuldade': 'Médio',
            'confianca': '80',
            'justificativa': 'Do cache'
        }

        resultado = classificador.classificar(enunciado, usar_cache=True)

        assert resultado is not None
        assert resultado['dificuldade'] == 'Médio'
        assert resultado['justificativa'] == 'Do cache'
        # Verifica que o campo "nome" foi adicionado automaticamente (retrocompatibilidade)
        assert resultado['nome'] == 'Programa de teste'

    def test_classificar_salva_no_cache(self, classificador, mock_groq_client) -> None:
        """Testa se classificação salva resultado no cache."""
        # Mock da resposta
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """DIFICULDADE: Difícil
CONFIANCA: 75
JUSTIFICATIVA: Algoritmo complexo"""

        classificador.cliente.chat.completions.create = Mock(return_value=mock_response)

        enunciado = "Implemente quicksort"
        hash_enunciado = classificador._gerar_hash_enunciado(enunciado)

        # Garante que não está no cache
        assert hash_enunciado not in classificador.cache

        resultado = classificador.classificar(enunciado, usar_cache=True)

        # Verifica se foi salvo no cache com campo "nome"
        assert hash_enunciado in classificador.cache
        assert classificador.cache[hash_enunciado]['dificuldade'] == 'Difícil'
        assert classificador.cache[hash_enunciado]['nome'] == 'Implemente quicksort'

    def test_classificar_resposta_invalida(self, classificador, mock_groq_client) -> None:
        """Testa classificação com resposta inválida da API."""
        # Mock com resposta mal formatada
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = "Resposta inválida sem formato correto"

        classificador.cliente.chat.completions.create = Mock(return_value=mock_response)

        resultado = classificador.classificar("Enunciado qualquer", usar_cache=False)

        assert resultado is None

    def test_classificar_api_falha(self, classificador, mock_groq_client) -> None:
        """Testa classificação quando API falha completamente."""
        classificador.cliente.chat.completions.create = Mock(
            side_effect=Exception("Erro de API")
        )

        with patch('time.sleep'):
            resultado = classificador.classificar("Enunciado qualquer", usar_cache=False)

        assert resultado is None

    def test_extrair_nome_enunciado_linha_unica(self, classificador) -> None:
        """Testa extração de nome de enunciado simples."""
        enunciado = "Faça um programa que calcule a soma"
        nome = classificador._extrair_nome_enunciado(enunciado)
        assert nome == "Faça um programa que calcule a soma"

    def test_extrair_nome_enunciado_multiplas_linhas(self, classificador) -> None:
        """Testa extração de nome de enunciado com múltiplas linhas."""
        enunciado = """Cálculo de média

Escreva um programa que leia notas e calcule a média."""
        nome = classificador._extrair_nome_enunciado(enunciado)
        assert nome == "Cálculo de média"

    def test_extrair_nome_enunciado_com_linhas_vazias(self, classificador) -> None:
        """Testa extração de nome ignorando linhas vazias iniciais."""
        enunciado = "\n\n\nPrograma de ordenação\nImplemente bubble sort"
        nome = classificador._extrair_nome_enunciado(enunciado)
        assert nome == "Programa de ordenação"

    def test_extrair_nome_enunciado_limite_80_chars(self, classificador) -> None:
        """Testa que o nome é limitado a 80 caracteres."""
        enunciado = "A" * 100
        nome = classificador._extrair_nome_enunciado(enunciado)
        assert len(nome) == 80
        assert nome == "A" * 80

    def test_extrair_nome_enunciado_vazio(self, classificador) -> None:
        """Testa extração de nome de enunciado vazio."""
        enunciado = "\n\n\n"
        nome = classificador._extrair_nome_enunciado(enunciado)
        assert nome == "Sem título"

    def test_classificar_com_nome_arquivo(self, classificador, mock_groq_client) -> None:
        """Testa classificação usando nome de arquivo como chave de cache."""
        # Mock da resposta
        mock_response = MagicMock()
        mock_response.choices = [MagicMock()]
        mock_response.choices[0].message.content = """DIFICULDADE: Médio
CONFIANCA: 85
JUSTIFICATIVA: Requer estruturas de dados"""

        classificador.cliente.chat.completions.create = Mock(return_value=mock_response)

        enunciado = "Implementar pilha"
        nome_arquivo = "exercicio_01.txt"

        # Garante que não está no cache
        assert nome_arquivo not in classificador.cache

        resultado = classificador.classificar(
            enunciado,
            usar_cache=True,
            nome_arquivo=nome_arquivo
        )

        # Verifica que foi salvo com o nome do arquivo como chave
        assert nome_arquivo in classificador.cache
        assert classificador.cache[nome_arquivo]['dificuldade'] == 'Médio'
        assert classificador.cache[nome_arquivo]['nome'] == 'Implementar pilha'

    def test_classificar_cache_hit_com_nome_arquivo(self, classificador) -> None:
        """Testa cache hit usando nome de arquivo."""
        enunciado = "Algoritmo de busca"
        nome_arquivo = "exercicio_02.txt"

        # Adiciona no cache usando nome de arquivo
        classificador.cache[nome_arquivo] = {
            'dificuldade': 'Difícil',
            'confianca': '70',
            'justificativa': 'Requer análise complexa',
            'nome': 'Busca binária'
        }

        resultado = classificador.classificar(
            enunciado,
            usar_cache=True,
            nome_arquivo=nome_arquivo
        )

        assert resultado is not None
        assert resultado['dificuldade'] == 'Difícil'
        assert resultado['nome'] == 'Busca binária'
