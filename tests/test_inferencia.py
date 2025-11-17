import pytest
import pandas as pd
import tempfile
from pathlib import Path

from src.analysis.inferencia import (
    carregar_thresholds,
    classificar_caso,
    processar_csv_completo
)
from src.utils.file_handler import salvar_json


@pytest.fixture
def thresholds_padrao():
    """Retorna thresholds padrão para testes."""
    return {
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


@pytest.fixture
def temp_thresholds_file(thresholds_padrao):
    """Cria arquivo temporário de thresholds."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        import json
        json.dump(thresholds_padrao, f)
        temp_path = f.name

    yield temp_path

    # Cleanup
    Path(temp_path).unlink()


class TestCarregarThresholds:
    """Testes para carregamento de thresholds."""

    def test_carregar_thresholds_sucesso(self, temp_thresholds_file: str) -> None:
        """Testa carregamento bem-sucedido de thresholds."""
        thresholds = carregar_thresholds(temp_thresholds_file)

        assert 'Facil' in thresholds
        assert 'Medio' in thresholds
        assert 'Dificil' in thresholds

        assert thresholds['Facil']['sim_equivalente'] == 0.98
        assert thresholds['Medio']['z_equivalente'] == 2.0

    def test_carregar_thresholds_arquivo_inexistente(self) -> None:
        """Testa erro ao carregar arquivo inexistente."""
        with pytest.raises(FileNotFoundError):
            carregar_thresholds('/caminho/inexistente/thresholds.json')

    def test_carregar_thresholds_arquivo_invalido(self) -> None:
        """Testa erro com arquivo JSON inválido."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            # JSON sem dificuldade "Facil"
            import json
            json.dump({"Medio": {"sim_equivalente": 0.95}}, f)
            temp_path = f.name

        try:
            with pytest.raises(ValueError, match="Dificuldade 'Facil' não encontrada"):
                carregar_thresholds(temp_path)
        finally:
            Path(temp_path).unlink()


class TestClassificarCaso:
    """Testes para classificação de casos individuais."""

    def test_regra_1_similaridade_equivalente(self, thresholds_padrao) -> None:
        """Testa REGRA 1: similaridade >= sim_equivalente → Equivalente."""
        resultado = classificar_caso(
            similaridade=0.99,  # >= 0.95 (Medio)
            z_score=1.0,
            dificuldade="Medio",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        assert resultado == "Equivalente"

    def test_regra_2_z_score_equivalente(self, thresholds_padrao) -> None:
        """Testa REGRA 2: z_score >= z_equivalente → Equivalente."""
        resultado = classificar_caso(
            similaridade=0.80,
            z_score=2.5,  # >= 2.0 (Medio)
            dificuldade="Medio",
            confianca_llm=85,
            thresholds=thresholds_padrao
        )

        assert resultado == "Equivalente"

    def test_regra_3_ambos_similar(self, thresholds_padrao) -> None:
        """Testa REGRA 3: similaridade >= sim_similar E z_score >= z_similar → Similar."""
        resultado = classificar_caso(
            similaridade=0.87,  # >= 0.85 (Medio)
            z_score=1.6,  # >= 1.5 (Medio)
            dificuldade="Medio",
            confianca_llm=80,
            thresholds=thresholds_padrao
        )

        assert resultado == "Similar"

    def test_regra_4_facil_convergencia(self, thresholds_padrao) -> None:
        """Testa REGRA 4: Facil E similaridade >= 0.85 → Normal (convergência)."""
        resultado = classificar_caso(
            similaridade=0.90,  # >= 0.85, mas < 0.98 (Facil)
            z_score=1.5,  # < 1.8 (z_similar Facil)
            dificuldade="Facil",
            confianca_llm=95,
            thresholds=thresholds_padrao
        )

        assert resultado == "Normal"

    def test_regra_5_caso_padrao(self, thresholds_padrao) -> None:
        """Testa REGRA 5: Nenhuma regra anterior → Normal."""
        resultado = classificar_caso(
            similaridade=0.70,
            z_score=0.8,
            dificuldade="Medio",
            confianca_llm=75,
            thresholds=thresholds_padrao
        )

        assert resultado == "Normal"

    def test_diferentes_dificuldades(self, thresholds_padrao) -> None:
        """Testa que diferentes dificuldades usam thresholds diferentes."""
        # Mesmo valor, dificuldades diferentes, resultados diferentes
        similaridade = 0.93
        z_score = 1.5

        # Facil: sim_similar=0.92, z_similar=1.8
        resultado_facil = classificar_caso(
            similaridade=similaridade,
            z_score=z_score,
            dificuldade="Facil",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        # Medio: sim_similar=0.85, z_similar=1.5
        resultado_medio = classificar_caso(
            similaridade=similaridade,
            z_score=z_score,
            dificuldade="Medio",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        # Com Facil: similaridade >= 0.92 mas z_score < 1.8 → cai na Regra 4 (Normal)
        # Com Medio: similaridade >= 0.85 E z_score >= 1.5 → Similar
        assert resultado_facil == "Normal"
        assert resultado_medio == "Similar"

    def test_normalizacao_dificuldade_com_acento(self, thresholds_padrao) -> None:
        """Testa normalização de dificuldades com acento."""
        resultado = classificar_caso(
            similaridade=0.99,
            z_score=1.0,
            dificuldade="Fácil",  # Com acento
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        assert resultado == "Equivalente"

    def test_dificuldade_inexistente_usa_medio(self, thresholds_padrao) -> None:
        """Testa fallback para Medio quando dificuldade não existe."""
        resultado = classificar_caso(
            similaridade=0.96,  # >= 0.95 (Medio)
            z_score=1.0,
            dificuldade="Inexistente",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        assert resultado == "Equivalente"

    def test_limite_exato_regra_1(self, thresholds_padrao) -> None:
        """Testa limite exato da REGRA 1."""
        resultado = classificar_caso(
            similaridade=0.95,  # Exatamente sim_equivalente (Medio)
            z_score=0.5,
            dificuldade="Medio",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        assert resultado == "Equivalente"

    def test_limite_exato_regra_3(self, thresholds_padrao) -> None:
        """Testa limite exato da REGRA 3."""
        resultado = classificar_caso(
            similaridade=0.85,  # Exatamente sim_similar (Medio)
            z_score=1.5,  # Exatamente z_similar (Medio)
            dificuldade="Medio",
            confianca_llm=80,
            thresholds=thresholds_padrao
        )

        assert resultado == "Similar"

    def test_prioridade_regra_1_sobre_regra_3(self, thresholds_padrao) -> None:
        """Testa que REGRA 1 tem prioridade sobre REGRA 3."""
        # Valores que satisfazem tanto regra 1 quanto regra 3
        resultado = classificar_caso(
            similaridade=0.96,  # >= 0.95 (regra 1) e >= 0.85 (regra 3)
            z_score=1.6,  # >= 1.5 (regra 3)
            dificuldade="Medio",
            confianca_llm=90,
            thresholds=thresholds_padrao
        )

        # Deve retornar Equivalente (regra 1), não Similar (regra 3)
        assert resultado == "Equivalente"


class TestProcessarCSVCompleto:
    """Testes para processamento completo de CSV."""

    def test_processar_csv_completo(self, thresholds_padrao) -> None:
        """Testa processamento completo de um DataFrame."""
        # Cria DataFrame de teste
        df = pd.DataFrame({
            'exercicio': ['ex1', 'ex1', 'ex2'],
            'aluno1': ['A1', 'A2', 'A3'],
            'aluno2': ['A2', 'A3', 'A4'],
            'similaridade': [0.99, 0.87, 0.70],
            'z_score': [2.5, 1.6, 0.5]
        })

        # Classificações dos exercícios
        classificacoes = {
            'ex1': {
                'dificuldade': 'Medio',
                'confianca': '85',
                'justificativa': 'Exercício de nível médio'
            },
            'ex2': {
                'dificuldade': 'Facil',
                'confianca': '90',
                'justificativa': 'Exercício básico'
            }
        }

        resultado = processar_csv_completo(df, classificacoes, thresholds_padrao)

        # Verifica que novas colunas foram adicionadas
        assert 'dificuldade' in resultado.columns
        assert 'confianca_llm' in resultado.columns
        assert 'justificativa_llm' in resultado.columns
        assert 'inferencia' in resultado.columns

        # Verifica primeira linha (ex1): similaridade 0.99 >= 0.95 → Equivalente
        assert resultado.loc[0, 'dificuldade'] == 'Medio'
        assert resultado.loc[0, 'confianca_llm'] == 85
        assert resultado.loc[0, 'inferencia'] == 'Equivalente'

        # Verifica segunda linha (ex1): sim=0.87 >= 0.85, z=1.6 >= 1.5 → Similar
        assert resultado.loc[1, 'inferencia'] == 'Similar'

        # Verifica terceira linha (ex2): valores baixos → Normal
        assert resultado.loc[2, 'dificuldade'] == 'Facil'
        assert resultado.loc[2, 'inferencia'] == 'Normal'

    def test_processar_csv_exercicio_nao_classificado(self, thresholds_padrao) -> None:
        """Testa processamento quando exercício não está nas classificações."""
        df = pd.DataFrame({
            'exercicio': ['ex_desconhecido'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.80],
            'z_score': [1.0]
        })

        classificacoes = {}  # Vazio

        resultado = processar_csv_completo(df, classificacoes, thresholds_padrao)

        # Deve usar valores padrão
        assert resultado.loc[0, 'dificuldade'] == 'Medio'
        assert resultado.loc[0, 'confianca_llm'] == 50
        assert resultado.loc[0, 'justificativa_llm'] == 'Classificação não disponível'

    def test_processar_csv_preserva_colunas_originais(self, thresholds_padrao) -> None:
        """Testa que colunas originais são preservadas."""
        df = pd.DataFrame({
            'exercicio': ['ex1'],
            'aluno1': ['A1'],
            'aluno2': ['A2'],
            'similaridade': [0.90],
            'z_score': [1.5],
            'coluna_extra': ['valor']
        })

        classificacoes = {
            'ex1': {
                'dificuldade': 'Medio',
                'confianca': '80',
                'justificativa': 'Teste'
            }
        }

        resultado = processar_csv_completo(df, classificacoes, thresholds_padrao)

        # Verifica que coluna original foi preservada
        assert 'coluna_extra' in resultado.columns
        assert resultado.loc[0, 'coluna_extra'] == 'valor'

        # Verifica que tem as novas colunas também
        assert len(resultado.columns) == len(df.columns) + 4
