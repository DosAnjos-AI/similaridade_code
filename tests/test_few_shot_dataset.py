import pytest
from pathlib import Path
from src.utils.file_handler import ler_json


class TestFewShotDataset:
    """Testes para validação do dataset de exemplos few-shot."""

    @pytest.fixture
    def few_shot_dir(self) -> Path:
        """Retorna o diretório de exemplos few-shot."""
        return Path('data/few_shot')

    @pytest.fixture
    def arquivos_json(self, few_shot_dir: Path) -> list:
        """Retorna lista de arquivos JSON do diretório few-shot."""
        return sorted(few_shot_dir.glob('*.json'))

    def test_diretorio_existe(self, few_shot_dir: Path) -> None:
        """Testa se o diretório few_shot existe."""
        assert few_shot_dir.exists()
        assert few_shot_dir.is_dir()

    def test_arquivos_json_existem(self, arquivos_json: list) -> None:
        """Testa se existem arquivos JSON no diretório."""
        assert len(arquivos_json) > 0, "Nenhum arquivo JSON encontrado em data/few_shot"

    def test_quantidade_minima_exemplos(self, arquivos_json: list) -> None:
        """Testa se há pelo menos 9 exemplos (3 por dificuldade)."""
        assert len(arquivos_json) >= 9, f"Esperado mínimo 9 exemplos, encontrado {len(arquivos_json)}"

    def test_nomenclatura_arquivos(self, arquivos_json: list) -> None:
        """Testa se os arquivos seguem a nomenclatura correta."""
        dificuldades_validas = ['facil', 'medio', 'dificil']

        for arquivo in arquivos_json:
            nome = arquivo.stem  # Nome sem extensão
            partes = nome.split('_')

            assert len(partes) == 2, f"Nome inválido: {arquivo.name}"
            dificuldade, numero = partes

            assert dificuldade in dificuldades_validas, \
                f"Dificuldade inválida em {arquivo.name}: {dificuldade}"

            assert numero.isdigit(), \
                f"Número inválido em {arquivo.name}: {numero}"

    def test_estrutura_json_completa(self, arquivos_json: list) -> None:
        """Testa se todos os JSONs têm os campos obrigatórios."""
        campos_obrigatorios = [
            'enunciado',
            'dificuldade',
            'justificativa',
            'conceitos',
            'linhas_esperadas',
            'complexidade_cognitiva'
        ]

        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            for campo in campos_obrigatorios:
                assert campo in dados, \
                    f"Campo '{campo}' faltando em {arquivo.name}"

    def test_campo_enunciado_valido(self, arquivos_json: list) -> None:
        """Testa se o campo enunciado é válido."""
        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert isinstance(dados['enunciado'], str), \
                f"Enunciado deve ser string em {arquivo.name}"

            assert len(dados['enunciado']) > 0, \
                f"Enunciado não pode ser vazio em {arquivo.name}"

            assert len(dados['enunciado']) > 10, \
                f"Enunciado muito curto em {arquivo.name}"

    def test_campo_dificuldade_valido(self, arquivos_json: list) -> None:
        """Testa se o campo dificuldade é válido."""
        dificuldades_validas = ['Fácil', 'Médio', 'Difícil']

        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert dados['dificuldade'] in dificuldades_validas, \
                f"Dificuldade inválida em {arquivo.name}: {dados['dificuldade']}"

    def test_campo_justificativa_valido(self, arquivos_json: list) -> None:
        """Testa se o campo justificativa é válido."""
        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert isinstance(dados['justificativa'], str), \
                f"Justificativa deve ser string em {arquivo.name}"

            assert len(dados['justificativa']) > 0, \
                f"Justificativa não pode ser vazia em {arquivo.name}"

    def test_campo_conceitos_valido(self, arquivos_json: list) -> None:
        """Testa se o campo conceitos é válido."""
        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert isinstance(dados['conceitos'], list), \
                f"Conceitos deve ser lista em {arquivo.name}"

            assert len(dados['conceitos']) > 0, \
                f"Lista de conceitos não pode ser vazia em {arquivo.name}"

            for conceito in dados['conceitos']:
                assert isinstance(conceito, str), \
                    f"Todos os conceitos devem ser strings em {arquivo.name}"

    def test_campo_linhas_esperadas_valido(self, arquivos_json: list) -> None:
        """Testa se o campo linhas_esperadas é válido."""
        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert isinstance(dados['linhas_esperadas'], int), \
                f"linhas_esperadas deve ser inteiro em {arquivo.name}"

            assert dados['linhas_esperadas'] > 0, \
                f"linhas_esperadas deve ser positivo em {arquivo.name}"

    def test_campo_complexidade_cognitiva_valido(self, arquivos_json: list) -> None:
        """Testa se o campo complexidade_cognitiva é válido."""
        complexidades_validas = ['baixa', 'média', 'alta']

        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))

            assert dados['complexidade_cognitiva'] in complexidades_validas, \
                f"complexidade_cognitiva inválida em {arquivo.name}: {dados['complexidade_cognitiva']}"

    def test_consistencia_dificuldade_com_nome_arquivo(self, arquivos_json: list) -> None:
        """Testa se a dificuldade no JSON corresponde ao nome do arquivo."""
        mapeamento = {
            'facil': 'Fácil',
            'medio': 'Médio',
            'dificil': 'Difícil'
        }

        for arquivo in arquivos_json:
            nome = arquivo.stem
            dificuldade_nome = nome.split('_')[0]
            dados = ler_json(str(arquivo))

            dificuldade_esperada = mapeamento.get(dificuldade_nome)

            if dificuldade_esperada:
                assert dados['dificuldade'] == dificuldade_esperada, \
                    f"Inconsistência em {arquivo.name}: arquivo indica '{dificuldade_nome}' " \
                    f"mas JSON tem '{dados['dificuldade']}'"

    def test_distribuicao_por_dificuldade(self, arquivos_json: list) -> None:
        """Testa se há pelo menos 3 exemplos de cada dificuldade."""
        contagem = {'facil': 0, 'medio': 0, 'dificil': 0}

        for arquivo in arquivos_json:
            nome = arquivo.stem
            dificuldade = nome.split('_')[0]
            if dificuldade in contagem:
                contagem[dificuldade] += 1

        for dificuldade, quantidade in contagem.items():
            assert quantidade >= 3, \
                f"Esperado mínimo 3 exemplos de '{dificuldade}', encontrado {quantidade}"

    def test_complexidade_cognitiva_coerente_com_dificuldade(self, arquivos_json: list) -> None:
        """Testa se a complexidade cognitiva é coerente com a dificuldade."""
        mapeamento_esperado = {
            'Fácil': 'baixa',
            'Médio': 'média',
            'Difícil': 'alta'
        }

        for arquivo in arquivos_json:
            dados = ler_json(str(arquivo))
            dificuldade = dados['dificuldade']
            complexidade = dados['complexidade_cognitiva']

            complexidade_esperada = mapeamento_esperado.get(dificuldade)

            assert complexidade == complexidade_esperada, \
                f"Incoerência em {arquivo.name}: dificuldade '{dificuldade}' " \
                f"deveria ter complexidade '{complexidade_esperada}', mas tem '{complexidade}'"
