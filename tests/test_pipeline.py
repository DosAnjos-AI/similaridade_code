import pytest
import tempfile
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import pandas as pd

from pipeline import executar_pipeline, mapear_colunas, formatar_nome_enunciado
from src.utils.file_handler import salvar_csv, salvar_json


class TestFormatarNomeEnunciado:
    """Testes para formatação de nomes de arquivos de enunciados."""

    def test_numero_simples(self) -> None:
        """Testa formatação de número simples."""
        assert formatar_nome_enunciado("1") == "exercicio_01.txt"
        assert formatar_nome_enunciado("2") == "exercicio_02.txt"
        assert formatar_nome_enunciado("9") == "exercicio_09.txt"

    def test_numero_com_dois_digitos(self) -> None:
        """Testa formatação de número com dois dígitos."""
        assert formatar_nome_enunciado("10") == "exercicio_10.txt"
        assert formatar_nome_enunciado("15") == "exercicio_15.txt"
        assert formatar_nome_enunciado("99") == "exercicio_99.txt"

    def test_numero_com_zero_a_esquerda(self) -> None:
        """Testa que número com zero à esquerda mantém formatação."""
        assert formatar_nome_enunciado("01") == "exercicio_01.txt"
        assert formatar_nome_enunciado("05") == "exercicio_05.txt"
        assert formatar_nome_enunciado("09") == "exercicio_09.txt"

    def test_ja_formatado(self) -> None:
        """Testa que nome já formatado é mantido."""
        assert formatar_nome_enunciado("exercicio_01") == "exercicio_01.txt"
        assert formatar_nome_enunciado("exercicio_15") == "exercicio_15.txt"
        assert formatar_nome_enunciado("exercicio_99") == "exercicio_99.txt"

    def test_ja_formatado_com_extensao(self) -> None:
        """Testa que nome já formatado com .txt não duplica extensão."""
        assert formatar_nome_enunciado("exercicio_01.txt") == "exercicio_01.txt"
        assert formatar_nome_enunciado("exercicio_15.txt") == "exercicio_15.txt"

    def test_nome_customizado(self) -> None:
        """Testa nome customizado que não é número."""
        assert formatar_nome_enunciado("teste") == "teste.txt"
        assert formatar_nome_enunciado("meu_exercicio") == "meu_exercicio.txt"

    def test_nome_customizado_com_extensao(self) -> None:
        """Testa nome customizado com .txt não duplica extensão."""
        assert formatar_nome_enunciado("teste.txt") == "teste.txt"
        assert formatar_nome_enunciado("meu_exercicio.txt") == "meu_exercicio.txt"


class TestMapearColunas:
    """Testes para mapeamento flexível de colunas."""

    def test_colunas_padrao(self) -> None:
        """Testa mapeamento com colunas já no formato padrão."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns
        assert 'similaridade' in resultado.columns
        assert 'z_score' in resultado.columns

    def test_colunas_com_maiusculas(self) -> None:
        """Testa mapeamento com colunas em maiúsculas."""
        df = pd.DataFrame({
            'Exercicio': ['ex1'],
            'Matricula': ['A1'],
            'Matricula2': ['A2'],
            'Similaridade_Max': [0.95],
            'Z_Score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns
        assert 'similaridade' in resultado.columns
        assert 'z_score' in resultado.columns

    def test_colunas_abreviadas(self) -> None:
        """Testa mapeamento com colunas abreviadas."""
        df = pd.DataFrame({
            'ex': ['ex1'],
            'matricula1': ['A1'],
            'matricula2': ['A2'],
            'sim': [0.95],
            'z': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns
        assert 'similaridade' in resultado.columns
        assert 'z_score' in resultado.columns

    def test_colunas_com_espacos(self) -> None:
        """Testa mapeamento com colunas contendo espaços."""
        df = pd.DataFrame({
            ' Exercicio ': ['ex1'],
            'Aluno 1': ['A1'],
            'Aluno 2': ['A2'],
            'Similaridade Max': [0.95],
            'Z Score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns
        assert 'similaridade' in resultado.columns
        assert 'z_score' in resultado.columns

    def test_colunas_mistas(self) -> None:
        """Testa mapeamento com mix de formatos."""
        df = pd.DataFrame({
            'Exercicio': ['ex1'],
            'aluno1': ['A1'],
            'Student2': ['A2'],
            'Similaridade_Max': [0.95],
            'zscore': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns
        assert 'similaridade' in resultado.columns
        assert 'z_score' in resultado.columns

    def test_preserva_colunas_extras(self) -> None:
        """Testa que colunas extras são preservadas."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1],
            'coluna_extra': ['valor'],
            'outra_coluna': [123]
        })

        resultado = mapear_colunas(df)

        assert 'coluna_extra' in resultado.columns
        assert 'outra_coluna' in resultado.columns
        assert resultado.loc[0, 'coluna_extra'] == 'valor'
        assert resultado.loc[0, 'outra_coluna'] == 123

    def test_preserva_valores(self) -> None:
        """Testa que valores são preservados após mapeamento."""
        df = pd.DataFrame({
            'Exercicio': ['exercicio_01'],
            'Matricula': ['A001'],
            'Matricula2': ['A002'],
            'Similaridade_Max': [0.95],
            'Z_Score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert resultado.loc[0, 'exercicio'] == 'exercicio_01'
        assert resultado.loc[0, 'aluno1'] == 'A001'
        assert resultado.loc[0, 'aluno2'] == 'A002'
        assert resultado.loc[0, 'similaridade'] == 0.95
        assert resultado.loc[0, 'z_score'] == 2.1

    def test_erro_coluna_faltando_exercicio(self) -> None:
        """Testa erro quando coluna exercicio está faltando."""
        df = pd.DataFrame({
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        with pytest.raises(ValueError, match="Coluna obrigatória 'exercicio' não encontrada"):
            mapear_colunas(df)

    def test_erro_coluna_faltando_aluno1(self) -> None:
        """Testa erro quando coluna aluno1 está faltando."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno2': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        with pytest.raises(ValueError, match="Coluna obrigatória 'aluno1' não encontrada"):
            mapear_colunas(df)

    def test_erro_coluna_faltando_similaridade(self) -> None:
        """Testa erro quando coluna similaridade está faltando."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'z_score': [2.1]
        })

        with pytest.raises(ValueError, match="Coluna obrigatória 'similaridade' não encontrada"):
            mapear_colunas(df)

    def test_mensagem_erro_mostra_colunas_disponiveis(self) -> None:
        """Testa que mensagem de erro mostra colunas disponíveis."""
        df = pd.DataFrame({
            'coluna_errada': ['valor'],
            'outra_coluna': ['valor2']
        })

        with pytest.raises(ValueError) as excinfo:
            mapear_colunas(df)

        assert 'coluna_errada' in str(excinfo.value)
        assert 'outra_coluna' in str(excinfo.value)
        assert 'Colunas disponíveis' in str(excinfo.value)

    def test_colega_matricula_mapeia_para_aluno2(self) -> None:
        """Testa mapeamento de Colega_Matricula para aluno2."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'Colega_Matricula': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'aluno2' in resultado.columns
        assert resultado.loc[0, 'aluno2'] == 'A2'

    def test_nome_mapeia_para_nome_aluno1(self) -> None:
        """Testa mapeamento de Nome para nome_aluno1 (opcional)."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'Nome': ['João'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'nome_aluno1' in resultado.columns
        assert resultado.loc[0, 'nome_aluno1'] == 'João'

    def test_colega_nome_mapeia_para_nome_aluno2(self) -> None:
        """Testa mapeamento de Colega_Nome para nome_aluno2 (opcional)."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'Colega_Nome': ['Maria'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert 'nome_aluno2' in resultado.columns
        assert resultado.loc[0, 'nome_aluno2'] == 'Maria'

    def test_todos_campos_incluindo_opcionais(self) -> None:
        """Testa mapeamento com todos os campos incluindo opcionais."""
        df = pd.DataFrame({
            'Exercicio': ['exercicio_01'],
            'Matricula': ['A001'],
            'Colega_Matricula': ['A002'],
            'Nome': ['João Silva'],
            'Colega_Nome': ['Maria Santos'],
            'Similaridade_Max': [0.95],
            'Z_Score': [2.1]
        })

        resultado = mapear_colunas(df)

        assert resultado.loc[0, 'exercicio'] == 'exercicio_01'
        assert resultado.loc[0, 'aluno1'] == 'A001'
        assert resultado.loc[0, 'aluno2'] == 'A002'
        assert resultado.loc[0, 'nome_aluno1'] == 'João Silva'
        assert resultado.loc[0, 'nome_aluno2'] == 'Maria Santos'
        assert resultado.loc[0, 'similaridade'] == 0.95
        assert resultado.loc[0, 'z_score'] == 2.1

    def test_sem_campos_opcionais_nao_gera_erro(self) -> None:
        """Testa que ausência de campos opcionais não gera erro."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.95],
            'z_score': [2.1]
        })

        # Não deve lançar exceção
        resultado = mapear_colunas(df)

        # Campos opcionais não devem estar presentes
        assert 'nome_aluno1' not in resultado.columns
        assert 'nome_aluno2' not in resultado.columns

        # Campos obrigatórios devem estar presentes
        assert 'exercicio' in resultado.columns
        assert 'aluno1' in resultado.columns
        assert 'aluno2' in resultado.columns


@pytest.fixture
def temp_workspace():
    """Cria workspace temporário para testes de integração."""
    with tempfile.TemporaryDirectory() as tmpdir:
        workspace = Path(tmpdir)

        # Cria estrutura de diretórios
        (workspace / 'input').mkdir()
        (workspace / 'enunciados').mkdir()
        (workspace / 'few_shot').mkdir()
        (workspace / 'config').mkdir()
        (workspace / 'output').mkdir()

        yield workspace


@pytest.fixture
def csv_entrada_mock(temp_workspace):
    """Cria CSV de entrada de teste."""
    csv_path = temp_workspace / 'input' / 'test.csv'

    df = pd.DataFrame({
        'exercicio': ['exercicio_01', 'exercicio_01', 'exercicio_02'],
        'aluno1': ['A1', 'A2', 'A3'],
        'aluno2': ['A2', 'A3', 'A4'],
        'similaridade': [0.99, 0.87, 0.70],
        'z_score': [2.5, 1.6, 0.5]
    })

    salvar_csv(df, str(csv_path), separador='|')
    return str(csv_path)


@pytest.fixture
def enunciados_mock(temp_workspace):
    """Cria enunciados de teste."""
    enunciados_dir = temp_workspace / 'enunciados'

    # Exercício 1
    (enunciados_dir / 'exercicio_01.txt').write_text(
        'Faça um programa que calcule a média de dois números.',
        encoding='utf-8'
    )

    # Exercício 2
    (enunciados_dir / 'exercicio_02.txt').write_text(
        'Implemente o algoritmo QuickSort para ordenar um vetor.',
        encoding='utf-8'
    )

    return str(enunciados_dir)


@pytest.fixture
def few_shot_mock(temp_workspace):
    """Cria exemplos few-shot de teste."""
    few_shot_dir = temp_workspace / 'few_shot'

    exemplo = {
        "enunciado": "Exemplo de exercício fácil",
        "dificuldade": "Fácil",
        "justificativa": "Exercício básico",
        "conceitos": ["entrada/saída"],
        "linhas_esperadas": 10,
        "complexidade_cognitiva": "baixa"
    }

    salvar_json(exemplo, str(few_shot_dir / 'facil_01.json'))
    return str(few_shot_dir)


@pytest.fixture
def thresholds_mock(temp_workspace):
    """Cria arquivo de thresholds de teste."""
    thresholds_path = temp_workspace / 'config' / 'thresholds.json'

    thresholds = {
        "Facil": {
            "sim_equivalente": 0.98,
            "sim_similar": 0.92,
            "z_equivalente": 2.5,
            "z_similar": 1.8
        },
        "Medio": {
            "sim_equivalente": 0.95,
            "sim_similar": 0.85,
            "z_equivalente": 2.0,
            "z_similar": 1.5
        },
        "Dificil": {
            "sim_equivalente": 0.92,
            "sim_similar": 0.80,
            "z_equivalente": 1.8,
            "z_similar": 1.3
        }
    }

    salvar_json(thresholds, str(thresholds_path))
    return str(thresholds_path)


@pytest.fixture
def mock_groq_api():
    """Mock da API Groq para testes."""
    with patch('src.llm.classificador.Groq') as mock_groq:
        mock_client = MagicMock()

        def mock_create(*args, **kwargs):
            # Retorna resposta diferente baseado no prompt
            mock_response = MagicMock()
            mock_response.choices = [MagicMock()]

            # Simples heurística: se tem "QuickSort", é difícil, senão é fácil
            prompt = kwargs.get('messages', [{}])[0].get('content', '')

            if 'QuickSort' in prompt or 'ordenar' in prompt:
                mock_response.choices[0].message.content = """DIFICULDADE: Difícil
CONFIANCA: 85
JUSTIFICATIVA: Requer compreensão de recursão e algoritmos complexos"""
            else:
                mock_response.choices[0].message.content = """DIFICULDADE: Fácil
CONFIANCA: 95
JUSTIFICATIVA: Exercício básico com operações aritméticas simples"""

            return mock_response

        mock_client.chat.completions.create = MagicMock(side_effect=mock_create)
        mock_groq.return_value = mock_client

        yield mock_client


@pytest.fixture
def mock_env():
    """Mock das variáveis de ambiente."""
    with patch.dict(os.environ, {'GROQ_API_KEY': 'test_key'}):
        yield


class TestPipelineIntegracao:
    """Testes de integração do pipeline completo."""

    def test_executar_pipeline_completo(
        self,
        temp_workspace,
        csv_entrada_mock,
        enunciados_mock,
        few_shot_mock,
        thresholds_mock,
        mock_groq_api,
        mock_env
    ) -> None:
        """Testa execução completa do pipeline."""
        output_dir = str(temp_workspace / 'output')

        with patch('src.llm.classificador.load_dotenv'):
            resultado = executar_pipeline(
                csv_entrada=csv_entrada_mock,
                dir_enunciados=enunciados_mock,
                dir_few_shot=few_shot_mock,
                arquivo_thresholds=thresholds_mock,
                dir_saida=output_dir
            )

        # Verifica que retornou um caminho
        assert resultado is not None
        assert Path(resultado).exists()

        # Verifica que o arquivo foi criado no diretório correto
        assert str(output_dir) in resultado
        assert 'resultado_classificacao_' in resultado
        assert resultado.endswith('.csv')

        # Lê o resultado
        from src.utils.file_handler import ler_csv
        df_resultado = ler_csv(resultado)

        # Verifica estrutura do resultado
        assert len(df_resultado) == 3  # 3 linhas originais

        # Verifica colunas adicionadas
        colunas_esperadas = [
            'exercicio', 'aluno1', 'aluno2', 'similaridade', 'z_score',
            'dificuldade', 'confianca_llm', 'justificativa_llm', 'inferencia'
        ]
        for coluna in colunas_esperadas:
            assert coluna in df_resultado.columns

        # Verifica que classificações foram aplicadas
        assert all(df_resultado['dificuldade'] != '')
        assert all(df_resultado['confianca_llm'] > 0)
        assert all(df_resultado['inferencia'].isin(['Normal', 'Similar', 'Equivalente']))

    def test_executar_pipeline_csv_invalido(
        self,
        temp_workspace,
        enunciados_mock,
        few_shot_mock,
        thresholds_mock,
        mock_env
    ) -> None:
        """Testa pipeline com CSV inválido."""
        # CSV sem colunas necessárias
        csv_invalido = temp_workspace / 'input' / 'invalido.csv'
        df_invalido = pd.DataFrame({'coluna_errada': [1, 2, 3]})
        salvar_csv(df_invalido, str(csv_invalido))

        output_dir = str(temp_workspace / 'output')

        resultado = executar_pipeline(
            csv_entrada=str(csv_invalido),
            dir_enunciados=enunciados_mock,
            dir_few_shot=few_shot_mock,
            arquivo_thresholds=thresholds_mock,
            dir_saida=output_dir
        )

        # Deve retornar None em caso de erro
        assert resultado is None

    def test_executar_pipeline_sem_enunciados(
        self,
        temp_workspace,
        csv_entrada_mock,
        few_shot_mock,
        thresholds_mock,
        mock_groq_api,
        mock_env
    ) -> None:
        """Testa pipeline com diretório de enunciados vazio."""
        enunciados_vazio = str(temp_workspace / 'enunciados_vazio')
        Path(enunciados_vazio).mkdir()

        output_dir = str(temp_workspace / 'output')

        with patch('src.llm.classificador.load_dotenv'):
            resultado = executar_pipeline(
                csv_entrada=csv_entrada_mock,
                dir_enunciados=enunciados_vazio,
                dir_few_shot=few_shot_mock,
                arquivo_thresholds=thresholds_mock,
                dir_saida=output_dir
            )

        # Deve retornar None pois nenhum exercício foi classificado
        assert resultado is None

    def test_executar_pipeline_cria_diretorio_saida(
        self,
        temp_workspace,
        csv_entrada_mock,
        enunciados_mock,
        few_shot_mock,
        thresholds_mock,
        mock_groq_api,
        mock_env
    ) -> None:
        """Testa que pipeline cria diretório de saída se não existir."""
        output_dir = str(temp_workspace / 'output_novo' / 'subdir')

        # Garante que não existe
        assert not Path(output_dir).exists()

        with patch('src.llm.classificador.load_dotenv'):
            resultado = executar_pipeline(
                csv_entrada=csv_entrada_mock,
                dir_enunciados=enunciados_mock,
                dir_few_shot=few_shot_mock,
                arquivo_thresholds=thresholds_mock,
                dir_saida=output_dir
            )

        # Deve ter criado o diretório e salvo o arquivo
        assert resultado is not None
        assert Path(output_dir).exists()
        assert Path(resultado).parent == Path(output_dir)

    def test_executar_pipeline_preserva_separador_csv(
        self,
        temp_workspace,
        enunciados_mock,
        few_shot_mock,
        thresholds_mock,
        mock_groq_api,
        mock_env
    ) -> None:
        """Testa que pipeline preserva o separador do CSV original."""
        # CSV com vírgula
        csv_virgula = temp_workspace / 'input' / 'virgula.csv'
        df = pd.DataFrame({
            'exercicio': ['exercicio_01'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.99],
            'z_score': [2.5]
        })
        salvar_csv(df, str(csv_virgula), separador=',')

        output_dir = str(temp_workspace / 'output')

        with patch('src.llm.classificador.load_dotenv'):
            resultado = executar_pipeline(
                csv_entrada=str(csv_virgula),
                dir_enunciados=enunciados_mock,
                dir_few_shot=few_shot_mock,
                arquivo_thresholds=thresholds_mock,
                dir_saida=output_dir
            )

        assert resultado is not None

        # Lê o arquivo resultante e verifica separador
        conteudo = Path(resultado).read_text(encoding='utf-8')
        primeira_linha = conteudo.split('\n')[0]

        # Deve ter vírgula, não pipe
        assert ',' in primeira_linha
