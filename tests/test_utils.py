import pytest
import pandas as pd
from pathlib import Path
import tempfile
import os

from src.utils.file_handler import (
    ler_arquivo_texto,
    ler_json,
    salvar_json,
    ler_csv,
    salvar_csv
)


@pytest.fixture
def temp_dir():
    """Cria um diretório temporário para testes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


class TestFileHandler:
    """Testes para manipulação de arquivos."""

    def test_ler_arquivo_texto(self, temp_dir: str) -> None:
        """Testa leitura de arquivo de texto."""
        arquivo = Path(temp_dir) / "teste.txt"
        conteudo = "Teste de leitura de arquivo"
        arquivo.write_text(conteudo, encoding='utf-8')

        resultado = ler_arquivo_texto(str(arquivo))
        assert resultado == conteudo

    def test_ler_arquivo_texto_nao_encontrado(self) -> None:
        """Testa FileNotFoundError ao ler arquivo inexistente."""
        with pytest.raises(FileNotFoundError):
            ler_arquivo_texto("/caminho/inexistente/arquivo.txt")

    def test_ler_json(self, temp_dir: str) -> None:
        """Testa leitura de arquivo JSON."""
        arquivo = Path(temp_dir) / "teste.json"
        dados = {"chave": "valor", "numero": 42, "lista": [1, 2, 3]}

        salvar_json(dados, str(arquivo))
        resultado = ler_json(str(arquivo))

        assert resultado == dados

    def test_ler_json_nao_encontrado(self) -> None:
        """Testa FileNotFoundError ao ler JSON inexistente."""
        with pytest.raises(FileNotFoundError):
            ler_json("/caminho/inexistente/arquivo.json")

    def test_salvar_json(self, temp_dir: str) -> None:
        """Testa salvamento de arquivo JSON."""
        arquivo = Path(temp_dir) / "subdir" / "teste.json"
        dados = {"teste": "dados", "valor": 123}

        salvar_json(dados, str(arquivo))

        assert arquivo.exists()
        resultado = ler_json(str(arquivo))
        assert resultado == dados

    def test_ler_csv_com_virgula(self, temp_dir: str) -> None:
        """Testa leitura de CSV com separador vírgula."""
        arquivo = Path(temp_dir) / "teste.csv"
        df_original = pd.DataFrame({
            'coluna1': [1, 2, 3],
            'coluna2': ['a', 'b', 'c']
        })

        salvar_csv(df_original, str(arquivo), separador=',')
        df_lido = ler_csv(str(arquivo))

        pd.testing.assert_frame_equal(df_original, df_lido)

    def test_ler_csv_com_pipe(self, temp_dir: str) -> None:
        """Testa leitura de CSV com separador pipe (|)."""
        arquivo = Path(temp_dir) / "teste.csv"
        df_original = pd.DataFrame({
            'coluna1': [1, 2, 3],
            'coluna2': ['a', 'b', 'c']
        })

        salvar_csv(df_original, str(arquivo), separador='|')
        df_lido = ler_csv(str(arquivo))

        pd.testing.assert_frame_equal(df_original, df_lido)

    def test_ler_csv_deteccao_automatica_virgula(self, temp_dir: str) -> None:
        """Testa detecção automática do separador vírgula."""
        arquivo = Path(temp_dir) / "teste.csv"
        conteudo = "col1,col2,col3\n1,2,3\n4,5,6\n"
        arquivo.write_text(conteudo, encoding='utf-8')

        df = ler_csv(str(arquivo))

        assert list(df.columns) == ['col1', 'col2', 'col3']
        assert len(df) == 2

    def test_ler_csv_deteccao_automatica_pipe(self, temp_dir: str) -> None:
        """Testa detecção automática do separador pipe."""
        arquivo = Path(temp_dir) / "teste.csv"
        conteudo = "col1|col2|col3\n1|2|3\n4|5|6\n"
        arquivo.write_text(conteudo, encoding='utf-8')

        df = ler_csv(str(arquivo))

        assert list(df.columns) == ['col1', 'col2', 'col3']
        assert len(df) == 2

    def test_ler_csv_nao_encontrado(self) -> None:
        """Testa FileNotFoundError ao ler CSV inexistente."""
        with pytest.raises(FileNotFoundError):
            ler_csv("/caminho/inexistente/arquivo.csv")

    def test_salvar_csv(self, temp_dir: str) -> None:
        """Testa salvamento de CSV."""
        arquivo = Path(temp_dir) / "subdir" / "teste.csv"
        df = pd.DataFrame({
            'a': [1, 2, 3],
            'b': [4, 5, 6]
        })

        salvar_csv(df, str(arquivo))

        assert arquivo.exists()
        df_lido = ler_csv(str(arquivo))
        pd.testing.assert_frame_equal(df, df_lido)

    def test_salvar_csv_com_pipe(self, temp_dir: str) -> None:
        """Testa salvamento de CSV com separador pipe."""
        arquivo = Path(temp_dir) / "teste.csv"
        df = pd.DataFrame({
            'col1': ['a', 'b'],
            'col2': ['c', 'd']
        })

        salvar_csv(df, str(arquivo), separador='|')

        conteudo = arquivo.read_text(encoding='utf-8')
        assert '|' in conteudo
        assert ',' not in conteudo.split('\n')[0]  # Primeira linha não tem vírgula
