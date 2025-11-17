import pytest
import tempfile
from pathlib import Path

from src.utils.file_handler import buscar_enunciado


class TestBuscarEnunciado:
    """Testes para busca flexível de enunciados."""

    def test_busca_padrao_com_zero(self) -> None:
        """Testa busca do padrão exercicio_01.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivo no padrão esperado
            arquivo = Path(tmpdir) / 'exercicio_01.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'exercicio_01.txt' in resultado

    def test_busca_padrao_sem_zero(self) -> None:
        """Testa busca do padrão exercicio_1.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas exercicio_1.txt (sem zero)
            arquivo = Path(tmpdir) / 'exercicio_1.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'exercicio_1.txt' in resultado

    def test_busca_apenas_numero_com_zero(self) -> None:
        """Testa busca de arquivo apenas com número e zero (01.txt)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas 01.txt
            arquivo = Path(tmpdir) / '01.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert '01.txt' in resultado

    def test_busca_apenas_numero_sem_zero(self) -> None:
        """Testa busca de arquivo apenas com número (1.txt)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas 1.txt
            arquivo = Path(tmpdir) / '1.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert '1.txt' in resultado

    def test_prioridade_exercicio_com_zero(self) -> None:
        """Testa que exercicio_01.txt tem prioridade sobre outros."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria múltiplos arquivos
            (Path(tmpdir) / 'exercicio_01.txt').write_text('A')
            (Path(tmpdir) / 'exercicio_1.txt').write_text('B')
            (Path(tmpdir) / '01.txt').write_text('C')
            (Path(tmpdir) / '1.txt').write_text('D')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'exercicio_01.txt' in resultado

    def test_prioridade_exercicio_sem_zero(self) -> None:
        """Testa que exercicio_1.txt tem prioridade sobre 01.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria múltiplos arquivos (sem exercicio_01.txt)
            (Path(tmpdir) / 'exercicio_1.txt').write_text('A')
            (Path(tmpdir) / '01.txt').write_text('B')
            (Path(tmpdir) / '1.txt').write_text('C')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'exercicio_1.txt' in resultado

    def test_prioridade_numero_com_zero(self) -> None:
        """Testa que 01.txt tem prioridade sobre 1.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas arquivos numéricos
            (Path(tmpdir) / '01.txt').write_text('A')
            (Path(tmpdir) / '1.txt').write_text('B')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert '01.txt' in resultado

    def test_busca_com_exercicio_id_ja_formatado(self) -> None:
        """Testa busca quando exercicio_id já está formatado."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arquivo = Path(tmpdir) / 'exercicio_05.txt'
            arquivo.write_text('Enunciado do exercício 5')

            resultado = buscar_enunciado('exercicio_05', tmpdir)

            assert resultado is not None
            assert 'exercicio_05.txt' in resultado

    def test_busca_exercicio_dois_digitos(self) -> None:
        """Testa busca de exercício com dois dígitos."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arquivo = Path(tmpdir) / 'exercicio_15.txt'
            arquivo.write_text('Enunciado do exercício 15')

            resultado = buscar_enunciado('15', tmpdir)

            assert resultado is not None
            assert 'exercicio_15.txt' in resultado

    def test_busca_com_zero_a_esquerda_no_id(self) -> None:
        """Testa busca quando ID tem zero à esquerda."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arquivo = Path(tmpdir) / 'exercicio_03.txt'
            arquivo.write_text('Enunciado do exercício 3')

            # Busca com "03" deve encontrar
            resultado = buscar_enunciado('03', tmpdir)

            assert resultado is not None
            assert 'exercicio_03.txt' in resultado

    def test_busca_diretorio_inexistente(self) -> None:
        """Testa busca em diretório que não existe."""
        resultado = buscar_enunciado('1', '/caminho/inexistente')

        assert resultado is None

    def test_busca_sem_arquivo_correspondente(self) -> None:
        """Testa busca quando nenhum arquivo corresponde."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivos de outros exercícios
            (Path(tmpdir) / 'exercicio_02.txt').write_text('Ex 2')
            (Path(tmpdir) / 'exercicio_03.txt').write_text('Ex 3')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is None

    def test_busca_id_sem_numero(self) -> None:
        """Testa busca com ID que não contém número."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arquivo = Path(tmpdir) / 'teste.txt'
            arquivo.write_text('Teste')

            resultado = buscar_enunciado('abc', tmpdir)

            assert resultado is None

    def test_busca_ex_com_zero(self) -> None:
        """Testa busca de arquivo no formato ex01.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas ex01.txt
            arquivo = Path(tmpdir) / 'ex01.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'ex01.txt' in resultado

    def test_busca_ex_sem_zero(self) -> None:
        """Testa busca de arquivo no formato ex1.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas ex1.txt
            arquivo = Path(tmpdir) / 'ex1.txt'
            arquivo.write_text('Enunciado do exercício 1')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'ex1.txt' in resultado

    def test_prioridade_ex_apos_numero(self) -> None:
        """Testa que 1.txt tem prioridade sobre ex01.txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria ex01.txt e 1.txt
            (Path(tmpdir) / 'ex01.txt').write_text('A')
            (Path(tmpdir) / '1.txt').write_text('B')

            resultado = buscar_enunciado('1', tmpdir)

            # 1.txt deve ter prioridade sobre ex01.txt
            assert resultado is not None
            assert '1.txt' in resultado

    def test_busca_flexivel_nome_customizado(self) -> None:
        """Testa busca flexível com nome customizado que contém o número."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivo com nome não padrão mas que contém o número
            arquivo = Path(tmpdir) / 'lista_exercicio_01_resolvida.txt'
            arquivo.write_text('Enunciado')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            assert 'lista_exercicio_01_resolvida.txt' in resultado

    def test_nao_confunde_numeros_diferentes(self) -> None:
        """Testa que não confunde exercício 1 com 10, 11, etc."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria apenas exercícios 10, 11, 12
            (Path(tmpdir) / 'exercicio_10.txt').write_text('Ex 10')
            (Path(tmpdir) / 'exercicio_11.txt').write_text('Ex 11')
            (Path(tmpdir) / 'exercicio_12.txt').write_text('Ex 12')

            resultado = buscar_enunciado('1', tmpdir)

            # Não deve encontrar, pois 1 != 10, 11, 12
            assert resultado is None

    def test_retorna_caminho_absoluto(self) -> None:
        """Testa que retorna caminho absoluto."""
        with tempfile.TemporaryDirectory() as tmpdir:
            arquivo = Path(tmpdir) / 'exercicio_01.txt'
            arquivo.write_text('Enunciado')

            resultado = buscar_enunciado('1', tmpdir)

            assert resultado is not None
            # Verifica que é caminho absoluto
            assert Path(resultado).is_absolute()
            assert Path(resultado).exists()

    def test_ignora_arquivos_nao_txt(self) -> None:
        """Testa que ignora arquivos que não são .txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivos de outros tipos
            (Path(tmpdir) / 'exercicio_01.pdf').write_text('PDF')
            (Path(tmpdir) / 'exercicio_01.md').write_text('Markdown')
            (Path(tmpdir) / '1.docx').write_text('Word')

            resultado = buscar_enunciado('1', tmpdir)

            # Não deve encontrar nada
            assert resultado is None
