import pytest
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys
from io import StringIO

from run import (
    detectar_csv_entrada,
    contar_arquivos_txt,
    validar_inputs,
    exibir_configuracao
)


class TestDetectarCSVEntrada:
    """Testes para detecção de CSV de entrada."""

    def test_sem_diretorio(self, capsys) -> None:
        """Testa quando diretório não existe."""
        resultado = detectar_csv_entrada('/caminho/inexistente')

        assert resultado is None
        captured = capsys.readouterr()
        assert 'Diretório não encontrado' in captured.out

    def test_sem_csvs(self, capsys) -> None:
        """Testa quando diretório existe mas não tem CSVs."""
        with tempfile.TemporaryDirectory() as tmpdir:
            resultado = detectar_csv_entrada(tmpdir)

            assert resultado is None
            captured = capsys.readouterr()
            assert 'Nenhum arquivo CSV encontrado' in captured.out

    def test_um_csv(self, capsys) -> None:
        """Testa quando há apenas um CSV (seleção automática)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria um CSV
            csv_path = Path(tmpdir) / 'resultado.csv'
            csv_path.write_text('col1,col2\n1,2\n', encoding='utf-8')

            resultado = detectar_csv_entrada(tmpdir)

            assert resultado is not None
            assert 'resultado.csv' in resultado
            assert Path(resultado).exists()

            captured = capsys.readouterr()
            assert 'CSV encontrado' in captured.out

    def test_multiplos_csvs_escolha_padrao(self, capsys) -> None:
        """Testa seleção com múltiplos CSVs (escolha padrão = 1)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria múltiplos CSVs
            csv1 = Path(tmpdir) / 'primeiro.csv'
            csv2 = Path(tmpdir) / 'segundo.csv'
            csv1.write_text('col1\n1\n', encoding='utf-8')
            csv2.write_text('col1\n2\n', encoding='utf-8')

            # Simula usuário pressionando ENTER (escolhe padrão)
            with patch('builtins.input', return_value=''):
                resultado = detectar_csv_entrada(tmpdir)

            assert resultado is not None
            assert 'primeiro.csv' in resultado

            captured = capsys.readouterr()
            assert 'Múltiplos CSVs encontrados' in captured.out

    def test_multiplos_csvs_escolha_segunda_opcao(self, capsys) -> None:
        """Testa seleção do segundo CSV."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria múltiplos CSVs
            csv1 = Path(tmpdir) / 'primeiro.csv'
            csv2 = Path(tmpdir) / 'segundo.csv'
            csv1.write_text('col1\n1\n', encoding='utf-8')
            csv2.write_text('col1\n2\n', encoding='utf-8')

            # Simula usuário escolhendo 2
            with patch('builtins.input', return_value='2'):
                resultado = detectar_csv_entrada(tmpdir)

            assert resultado is not None
            assert 'segundo.csv' in resultado

    def test_multiplos_csvs_numero_invalido_depois_valido(self, capsys) -> None:
        """Testa entrada inválida seguida de válida."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria MÚLTIPLOS CSVs (pelo menos 2)
            csv1 = Path(tmpdir) / 'arquivo1.csv'
            csv2 = Path(tmpdir) / 'arquivo2.csv'
            csv1.write_text('col1\n1\n', encoding='utf-8')
            csv2.write_text('col1\n2\n', encoding='utf-8')

            # Simula: primeiro número inválido, depois válido
            with patch('builtins.input', side_effect=['99', '1']):
                resultado = detectar_csv_entrada(tmpdir)

            assert resultado is not None
            captured = capsys.readouterr()
            assert 'Número inválido' in captured.out

    def test_multiplos_csvs_texto_invalido_depois_valido(self, capsys) -> None:
        """Testa entrada de texto inválido seguida de válida."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria MÚLTIPLOS CSVs (pelo menos 2)
            csv1 = Path(tmpdir) / 'arquivo1.csv'
            csv2 = Path(tmpdir) / 'arquivo2.csv'
            csv1.write_text('col1\n1\n', encoding='utf-8')
            csv2.write_text('col1\n2\n', encoding='utf-8')

            # Simula: primeiro texto, depois número válido
            with patch('builtins.input', side_effect=['abc', '1']):
                resultado = detectar_csv_entrada(tmpdir)

            assert resultado is not None
            captured = capsys.readouterr()
            assert 'Digite um número válido' in captured.out

    def test_multiplos_csvs_ctrl_c(self, capsys) -> None:
        """Testa cancelamento com Ctrl+C."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria MÚLTIPLOS CSVs (pelo menos 2)
            csv1 = Path(tmpdir) / 'arquivo1.csv'
            csv2 = Path(tmpdir) / 'arquivo2.csv'
            csv1.write_text('col1\n1\n', encoding='utf-8')
            csv2.write_text('col1\n2\n', encoding='utf-8')

            # Simula Ctrl+C
            with patch('builtins.input', side_effect=KeyboardInterrupt):
                resultado = detectar_csv_entrada(tmpdir)

            assert resultado is None
            captured = capsys.readouterr()
            assert 'cancelada' in captured.out


class TestContarArquivosTxt:
    """Testes para contagem de arquivos .txt."""

    def test_diretorio_inexistente(self) -> None:
        """Testa com diretório inexistente."""
        assert contar_arquivos_txt('/caminho/inexistente') == 0

    def test_diretorio_vazio(self) -> None:
        """Testa com diretório vazio."""
        with tempfile.TemporaryDirectory() as tmpdir:
            assert contar_arquivos_txt(tmpdir) == 0

    def test_conta_apenas_txt(self) -> None:
        """Testa que conta apenas arquivos .txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria arquivos diversos
            (Path(tmpdir) / 'arquivo1.txt').write_text('conteudo')
            (Path(tmpdir) / 'arquivo2.txt').write_text('conteudo')
            (Path(tmpdir) / 'arquivo3.md').write_text('conteudo')
            (Path(tmpdir) / 'arquivo4.csv').write_text('conteudo')

            assert contar_arquivos_txt(tmpdir) == 2

    def test_conta_multiplos_txt(self) -> None:
        """Testa contagem de múltiplos .txt."""
        with tempfile.TemporaryDirectory() as tmpdir:
            for i in range(5):
                (Path(tmpdir) / f'arquivo{i}.txt').write_text('conteudo')

            assert contar_arquivos_txt(tmpdir) == 5


class TestValidarInputs:
    """Testes para validação de inputs."""

    def test_todos_inputs_validos(self, capsys) -> None:
        """Testa validação quando todos os inputs existem."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria estrutura necessária
            enunciados = Path(tmpdir) / 'data' / 'enunciados'
            config = Path(tmpdir) / 'config'
            enunciados.mkdir(parents=True)
            config.mkdir(parents=True)

            # Cria arquivo de enunciado
            (enunciados / 'ex1.txt').write_text('conteudo')

            # Cria thresholds
            (config / 'thresholds.json').write_text('{}')

            # Mock dos paths
            with patch('run.Path') as mock_path:
                def path_side_effect(arg):
                    if arg == 'data/enunciados':
                        return enunciados
                    elif arg == 'config/thresholds.json':
                        return config / 'thresholds.json'
                    return Path(arg)

                mock_path.side_effect = path_side_effect

                resultado = validar_inputs()

            assert resultado is True

    def test_diretorio_enunciados_faltando(self, capsys) -> None:
        """Testa validação quando diretório de enunciados não existe."""
        with patch('run.Path') as mock_path:
            mock_path.return_value.exists.return_value = False

            resultado = validar_inputs()

            assert resultado is False
            captured = capsys.readouterr()
            assert 'enunciados' in captured.out.lower()

    def test_thresholds_faltando(self, capsys) -> None:
        """Testa validação quando thresholds.json não existe."""
        with tempfile.TemporaryDirectory() as tmpdir:
            enunciados = Path(tmpdir) / 'data' / 'enunciados'
            enunciados.mkdir(parents=True)
            (enunciados / 'ex1.txt').write_text('conteudo')

            with patch('run.Path') as mock_path:
                def path_side_effect(arg):
                    if arg == 'data/enunciados':
                        return enunciados
                    elif arg == 'config/thresholds.json':
                        fake_path = MagicMock()
                        fake_path.exists.return_value = False
                        return fake_path
                    return Path(arg)

                mock_path.side_effect = path_side_effect

                resultado = validar_inputs()

            assert resultado is False
            captured = capsys.readouterr()
            assert 'thresholds.json' in captured.out


class TestExibirConfiguracao:
    """Testes para exibição de configuração."""

    def test_exibe_todas_informacoes(self, capsys) -> None:
        """Testa que exibe todas as informações necessárias."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Cria estrutura
            enunciados = Path(tmpdir) / 'enunciados'
            few_shot = Path(tmpdir) / 'few_shot'
            enunciados.mkdir()
            few_shot.mkdir()

            (enunciados / 'ex1.txt').write_text('conteudo')
            (few_shot / 'exemplo1.txt').write_text('conteudo')

            csv_path = str(Path(tmpdir) / 'resultado.csv')

            exibir_configuracao(
                csv_path=csv_path,
                dir_enunciados=str(enunciados),
                dir_few_shot=str(few_shot),
                thresholds='config/thresholds.json'
            )

            captured = capsys.readouterr()
            assert 'CONFIGURAÇÃO DETECTADA' in captured.out
            assert 'CSV de entrada' in captured.out
            assert 'Enunciados' in captured.out
            assert '1 arquivos .txt' in captured.out
            assert 'few-shot' in captured.out
            assert 'Thresholds' in captured.out
            assert 'Saída' in captured.out

    def test_sem_exemplos_few_shot(self, capsys) -> None:
        """Testa exibição quando não há exemplos few-shot."""
        with tempfile.TemporaryDirectory() as tmpdir:
            enunciados = Path(tmpdir) / 'enunciados'
            few_shot = Path(tmpdir) / 'few_shot'
            enunciados.mkdir()
            few_shot.mkdir()  # Vazio

            (enunciados / 'ex1.txt').write_text('conteudo')

            csv_path = str(Path(tmpdir) / 'resultado.csv')

            exibir_configuracao(
                csv_path=csv_path,
                dir_enunciados=str(enunciados),
                dir_few_shot=str(few_shot)
            )

            captured = capsys.readouterr()
            # Não deve mencionar few-shot se não há exemplos
            assert 'CONFIGURAÇÃO DETECTADA' in captured.out
