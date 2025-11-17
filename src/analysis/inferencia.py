from typing import Dict, Any, Optional
import pandas as pd
from src.utils.file_handler import ler_json
from src.utils.logger import configurar_logger


logger = configurar_logger('inferencia')


def carregar_thresholds(caminho: str = 'config/thresholds.json') -> Dict[str, Dict[str, float]]:
    """
    Carrega os thresholds de classificação do arquivo JSON.

    Args:
        caminho: Caminho do arquivo de thresholds

    Returns:
        Dicionário com thresholds por dificuldade

    Raises:
        FileNotFoundError: Se o arquivo não existir
        ValueError: Se o formato do arquivo for inválido
    """
    try:
        thresholds = ler_json(caminho)

        # Valida se contém as dificuldades esperadas
        dificuldades_esperadas = ['Facil', 'Medio', 'Dificil']
        for dificuldade in dificuldades_esperadas:
            if dificuldade not in thresholds:
                raise ValueError(f"Dificuldade '{dificuldade}' não encontrada nos thresholds")

            # Valida campos obrigatórios
            campos_obrigatorios = ['sim_equivalente', 'sim_similar', 'z_equivalente', 'z_similar']
            for campo in campos_obrigatorios:
                if campo not in thresholds[dificuldade]:
                    raise ValueError(
                        f"Campo '{campo}' não encontrado em thresholds['{dificuldade}']"
                    )

        logger.info(f"Thresholds carregados de {caminho}")
        return thresholds

    except FileNotFoundError:
        logger.error(f"Arquivo de thresholds não encontrado: {caminho}")
        raise
    except Exception as e:
        logger.error(f"Erro ao carregar thresholds: {e}")
        raise


def classificar_caso(
    similaridade: float,
    z_score: float,
    dificuldade: str,
    confianca_llm: int,
    thresholds: Dict[str, Dict[str, float]]
) -> str:
    """
    Classifica um caso como Normal, Similar ou Equivalente usando regras contextualizadas.

    Regras aplicadas em ordem:
    1. similaridade >= sim_equivalente → Equivalente
    2. z_score >= z_equivalente → Equivalente
    3. similaridade >= sim_similar E z_score >= z_similar → Similar
    4. Fácil E similaridade >= 0.85 → Normal (convergência esperada)
    5. Caso contrário → Normal

    Args:
        similaridade: Valor de similaridade (0 a 1)
        z_score: Z-score do par
        dificuldade: Nível de dificuldade ("Facil", "Medio", "Dificil")
        confianca_llm: Confiança da LLM na classificação (0-100) - não usado nas regras atuais
        thresholds: Dicionário com thresholds por dificuldade

    Returns:
        Classificação: "Normal", "Similar" ou "Equivalente"
    """
    # Normaliza dificuldade (remove acentos se necessário)
    dificuldade_normalizada = dificuldade
    if dificuldade == "Fácil":
        dificuldade_normalizada = "Facil"
    elif dificuldade == "Médio":
        dificuldade_normalizada = "Medio"
    elif dificuldade == "Difícil":
        dificuldade_normalizada = "Dificil"

    # Garante que a dificuldade existe nos thresholds
    if dificuldade_normalizada not in thresholds:
        logger.warning(
            f"Dificuldade '{dificuldade}' não encontrada nos thresholds. Usando 'Medio'."
        )
        dificuldade_normalizada = "Medio"

    t = thresholds[dificuldade_normalizada]

    # REGRA 1: Similaridade extremamente alta → Equivalente
    if similaridade >= t['sim_equivalente']:
        logger.debug(
            f"REGRA 1: similaridade {similaridade:.3f} >= {t['sim_equivalente']} → Equivalente"
        )
        return "Equivalente"

    # REGRA 2: Z-score muito alto (outlier estatístico) → Equivalente
    if z_score >= t['z_equivalente']:
        logger.debug(
            f"REGRA 2: z_score {z_score:.3f} >= {t['z_equivalente']} → Equivalente"
        )
        return "Equivalente"

    # REGRA 3: Ambos os indicadores elevados → Similar
    if similaridade >= t['sim_similar'] and z_score >= t['z_similar']:
        logger.debug(
            f"REGRA 3: similaridade {similaridade:.3f} >= {t['sim_similar']} "
            f"E z_score {z_score:.3f} >= {t['z_similar']} → Similar"
        )
        return "Similar"

    # REGRA 4: Exercícios fáceis com alta similaridade são esperados (convergência)
    if dificuldade_normalizada == "Facil" and similaridade >= 0.85:
        logger.debug(
            f"REGRA 4: Facil E similaridade {similaridade:.3f} >= 0.85 → Normal (convergência)"
        )
        return "Normal"

    # REGRA 5: Caso padrão
    logger.debug(
        f"REGRA 5: Nenhuma regra anterior aplicada → Normal"
    )
    return "Normal"


def processar_csv_completo(
    df: pd.DataFrame,
    classificacoes: Dict[str, Dict[str, str]],
    thresholds: Dict[str, Dict[str, float]]
) -> pd.DataFrame:
    """
    Processa CSV completo aplicando inferência contextualizada.

    Args:
        df: DataFrame com colunas 'exercicio', 'aluno1', 'aluno2', 'similaridade', 'z_score'
        classificacoes: Dicionário {exercicio: {dificuldade, confianca, justificativa}}
        thresholds: Dicionário com thresholds por dificuldade

    Returns:
        DataFrame original com 4 novas colunas:
        - 'dificuldade': Nível de dificuldade do exercício
        - 'confianca_llm': Confiança da LLM (0-100)
        - 'justificativa_llm': Justificativa da classificação
        - 'inferencia': Classificação final (Normal/Similar/Equivalente)
    """
    df_resultado = df.copy()

    # Inicializa novas colunas
    df_resultado['dificuldade'] = ''
    df_resultado['confianca_llm'] = 0
    df_resultado['justificativa_llm'] = ''
    df_resultado['inferencia'] = ''

    logger.info(f"Processando {len(df_resultado)} linhas do CSV...")

    # Processa cada linha
    for idx, row in df_resultado.iterrows():
        exercicio = row['exercicio']

        # Obtém classificação do exercício
        if exercicio in classificacoes:
            classificacao = classificacoes[exercicio]
            dificuldade = classificacao.get('dificuldade', 'Medio')
            confianca = int(classificacao.get('confianca', 50))
            justificativa = classificacao.get('justificativa', '')
        else:
            # Fallback se exercício não foi classificado
            logger.warning(f"Exercício '{exercicio}' não encontrado nas classificações. Usando padrão.")
            dificuldade = 'Medio'
            confianca = 50
            justificativa = 'Classificação não disponível'

        # Preenche dados de classificação
        df_resultado.at[idx, 'dificuldade'] = dificuldade
        df_resultado.at[idx, 'confianca_llm'] = confianca
        df_resultado.at[idx, 'justificativa_llm'] = justificativa

        # Aplica inferência contextualizada
        similaridade = row['similaridade']
        z_score = row['z_score']

        inferencia = classificar_caso(
            similaridade=similaridade,
            z_score=z_score,
            dificuldade=dificuldade,
            confianca_llm=confianca,
            thresholds=thresholds
        )

        df_resultado.at[idx, 'inferencia'] = inferencia

    # Log de estatísticas
    contagem = df_resultado['inferencia'].value_counts()
    logger.info("Estatísticas de classificação:")
    for categoria, quantidade in contagem.items():
        percentual = (quantidade / len(df_resultado)) * 100
        logger.info(f"  {categoria}: {quantidade} ({percentual:.1f}%)")

    return df_resultado
