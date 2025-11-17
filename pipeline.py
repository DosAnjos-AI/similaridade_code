#!/usr/bin/env python3
"""
Pipeline completo de classificação contextualizada de similaridade.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional
from tqdm import tqdm

from src.utils.file_handler import ler_csv, salvar_csv, ler_arquivo_texto, buscar_enunciado
from src.utils.logger import configurar_logger
from src.llm.classificador import ClassificadorDificuldade
from src.analysis.inferencia import carregar_thresholds, processar_csv_completo
import pandas as pd


def mapear_colunas(df: pd.DataFrame) -> pd.DataFrame:
    """
    Mapeia nomes de colunas variados para o formato padrão esperado.

    Aceita diferentes variações de nomes de colunas e normaliza para:
    - 'exercicio' (obrigatória)
    - 'aluno1' (obrigatória)
    - 'aluno2' (obrigatória)
    - 'similaridade' (obrigatória)
    - 'z_score' (obrigatória)
    - 'nome_aluno1' (opcional)
    - 'nome_aluno2' (opcional)

    Args:
        df: DataFrame com colunas possivelmente não padronizadas

    Returns:
        DataFrame com colunas padronizadas

    Raises:
        ValueError: Se alguma coluna obrigatória não for encontrada
    """
    # Mapeamento flexível de colunas (case-insensitive)
    # Colunas obrigatórias
    mapeamento_obrigatorio = {
        'exercicio': ['exercicio', 'ex', 'exercise', 'exerc', 'tarefa'],
        'aluno1': ['aluno1', 'matricula', 'matricula1', 'student1', 'aluno_1'],
        'aluno2': ['aluno2', 'colega_matricula', 'matricula2', 'student2', 'aluno_2'],
        'similaridade': ['similaridade', 'similaridade_max', 'sim', 'similarity', 'score'],
        'z_score': ['z_score', 'zscore', 'z', 'z-score', 'z_escore']
    }

    # Colunas opcionais
    mapeamento_opcional = {
        'nome_aluno1': ['nome', 'nome_aluno1', 'student1_name', 'nome_1'],
        'nome_aluno2': ['colega_nome', 'nome_aluno2', 'student2_name', 'nome_2']
    }

    # Cria cópia do DataFrame
    df_resultado = df.copy()

    # Normaliza nomes das colunas (lowercase, remove espaços)
    colunas_normalizadas = {
        col: col.lower().strip().replace(' ', '_')
        for col in df_resultado.columns
    }

    # Para cada coluna padrão, tenta encontrar correspondência
    colunas_renomeadas = {}

    # Processa colunas obrigatórias
    for coluna_padrao, variacoes in mapeamento_obrigatorio.items():
        encontrada = False

        # Tenta encontrar a coluna no DataFrame
        for col_original, col_normalizada in colunas_normalizadas.items():
            if col_normalizada in [v.lower() for v in variacoes]:
                colunas_renomeadas[col_original] = coluna_padrao
                encontrada = True
                break

        if not encontrada:
            raise ValueError(
                f"Coluna obrigatória '{coluna_padrao}' não encontrada. "
                f"Esperado uma de: {', '.join(variacoes)}. "
                f"Colunas disponíveis: {', '.join(df.columns)}"
            )

    # Processa colunas opcionais (não gera erro se não encontrar)
    for coluna_padrao, variacoes in mapeamento_opcional.items():
        for col_original, col_normalizada in colunas_normalizadas.items():
            if col_normalizada in [v.lower() for v in variacoes]:
                colunas_renomeadas[col_original] = coluna_padrao
                break

    # Renomeia as colunas
    df_resultado = df_resultado.rename(columns=colunas_renomeadas)

    return df_resultado


def formatar_nome_enunciado(exercicio_id: str) -> str:
    """
    Formata o ID do exercício para o nome padrão do arquivo de enunciado.

    Args:
        exercicio_id: ID do exercício (pode ser "1", "01", "exercicio_01", etc.)

    Returns:
        Nome formatado como "exercicio_XX.txt" onde XX é o número com zero à esquerda

    Examples:
        >>> formatar_nome_enunciado("1")
        'exercicio_01.txt'
        >>> formatar_nome_enunciado("15")
        'exercicio_15.txt'
        >>> formatar_nome_enunciado("exercicio_03")
        'exercicio_03.txt'
    """
    # Remove extensão se existir
    exercicio_id = exercicio_id.replace('.txt', '')

    # Se já está no formato "exercicio_XX", apenas adiciona .txt
    if exercicio_id.startswith('exercicio_'):
        return f"{exercicio_id}.txt"

    # Se é apenas número, formata como "exercicio_XX.txt"
    try:
        numero = int(exercicio_id)
        return f"exercicio_{numero:02d}.txt"
    except ValueError:
        # Se não é número e não começa com "exercicio_", retorna com .txt
        return f"{exercicio_id}.txt"


def executar_pipeline(
    csv_entrada: str,
    dir_enunciados: str,
    dir_few_shot: str,
    arquivo_thresholds: str,
    dir_saida: str,
    modelo: str = 'llama-3.3-70b-versatile'
) -> Optional[str]:
    """
    Executa o pipeline completo de classificação contextualizada.

    Args:
        csv_entrada: Caminho do CSV de entrada com similaridades
        dir_enunciados: Diretório com arquivos de enunciados
        dir_few_shot: Diretório com exemplos few-shot
        arquivo_thresholds: Arquivo JSON com thresholds
        dir_saida: Diretório para salvar resultados
        modelo: Modelo Groq a utilizar

    Returns:
        Caminho do arquivo de saída gerado, ou None se houver erro
    """
    logger = configurar_logger(
        'pipeline',
        arquivo_log='outputs/logs/pipeline.log'
    )

    logger.info("=" * 80)
    logger.info("INICIANDO PIPELINE DE CLASSIFICAÇÃO CONTEXTUALIZADA")
    logger.info("=" * 80)

    try:
        # ========================================
        # ETAPA 1: Carregar CSV de entrada
        # ========================================
        logger.info(f"[1/6] Carregando CSV de entrada: {csv_entrada}")
        df = ler_csv(csv_entrada)
        logger.info(f"  > CSV carregado: {len(df)} pares de similaridade")

        # Mapeia colunas para formato padrão
        logger.info("  Mapeando colunas para formato padrão...")
        df = mapear_colunas(df)
        logger.info("  > Colunas mapeadas com sucesso")

        # ========================================
        # ETAPA 2: Carregar thresholds
        # ========================================
        logger.info(f"[2/6] Carregando thresholds: {arquivo_thresholds}")
        thresholds = carregar_thresholds(arquivo_thresholds)
        logger.info(f"  > Thresholds carregados para 3 níveis de dificuldade")

        # ========================================
        # ETAPA 3: Inicializar classificador LLM
        # ========================================
        logger.info(f"[3/6] Inicializando classificador LLM (modelo: {modelo})")
        classificador = ClassificadorDificuldade(modelo=modelo)

        # Carregar exemplos few-shot
        if Path(dir_few_shot).exists():
            logger.info(f"  Carregando exemplos few-shot de: {dir_few_shot}")
            classificador.carregar_exemplos_few_shot(dir_few_shot)
        else:
            logger.warning(f"  Diretório few-shot não encontrado: {dir_few_shot}")

        logger.info(f"  > Classificador inicializado")

        # ========================================
        # ETAPA 4: Classificar exercícios únicos
        # ========================================
        logger.info("[4/6] Classificando exercícios via LLM")

        # Identifica exercícios únicos
        exercicios_unicos = df['exercicio'].unique()
        logger.info(f"  Total de exercícios únicos: {len(exercicios_unicos)}")

        classificacoes: Dict[str, Dict[str, str]] = {}

        # Processa cada exercício com barra de progresso
        for exercicio in tqdm(exercicios_unicos, desc="  Classificando exercícios"):
            try:
                # Busca enunciado de forma flexível
                caminho_enunciado = buscar_enunciado(str(exercicio), dir_enunciados)

                if not caminho_enunciado:
                    logger.warning(f"    Enunciado não encontrado para exercício: {exercicio}")
                    continue

                # Extrai nome do arquivo para usar como chave de cache
                nome_arquivo = Path(caminho_enunciado).name

                enunciado = ler_arquivo_texto(caminho_enunciado)

                # Classifica via LLM (passa nome do arquivo para cache)
                resultado = classificador.classificar(
                    enunciado,
                    usar_cache=True,
                    nome_arquivo=nome_arquivo
                )

                if resultado:
                    classificacoes[exercicio] = resultado
                    logger.debug(
                        f"    {exercicio}: {resultado['dificuldade']} "
                        f"(confiança: {resultado['confianca']}%)"
                    )
                else:
                    logger.error(f"    Falha ao classificar {exercicio}")

            except Exception as e:
                logger.error(f"    Erro ao processar {exercicio}: {e}")
                continue

        logger.info(f"  > {len(classificacoes)}/{len(exercicios_unicos)} exercícios classificados")

        if not classificacoes:
            logger.error("  X Nenhum exercício foi classificado com sucesso!")
            return None

        # ========================================
        # ETAPA 5: Aplicar inferência contextualizada
        # ========================================
        logger.info("[5/6] Aplicando inferência contextualizada")
        df_resultado = processar_csv_completo(df, classificacoes, thresholds)
        logger.info(f"  > Inferência aplicada a {len(df_resultado)} linhas")

        # ========================================
        # ETAPA 6: Salvar resultado
        # ========================================
        logger.info(f"[6/6] Salvando resultado em: {dir_saida}")

        # Cria diretório de saída se não existir
        Path(dir_saida).mkdir(parents=True, exist_ok=True)

        # Gera nome do arquivo com timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        arquivo_saida = Path(dir_saida) / f"resultado_classificacao_{timestamp}.csv"

        # Salva CSV (detecta separador do original)
        separador = '|' if '|' in Path(csv_entrada).read_text(encoding='utf-8').split('\n')[0] else ','
        salvar_csv(df_resultado, str(arquivo_saida), separador=separador)

        logger.info(f"  > Resultado salvo: {arquivo_saida}")

        # ========================================
        # ESTATÍSTICAS FINAIS
        # ========================================
        logger.info("=" * 80)
        logger.info("ESTATÍSTICAS FINAIS")
        logger.info("=" * 80)

        # Estatísticas de dificuldade
        logger.info("Distribuição por dificuldade:")
        dist_dificuldade = df_resultado['dificuldade'].value_counts()
        for dificuldade, count in dist_dificuldade.items():
            percentual = (count / len(df_resultado)) * 100
            logger.info(f"  {dificuldade}: {count} ({percentual:.1f}%)")

        # Estatísticas de inferência
        logger.info("\nDistribuição por classificação:")
        dist_inferencia = df_resultado['inferencia'].value_counts()
        for inferencia, count in dist_inferencia.items():
            percentual = (count / len(df_resultado)) * 100
            logger.info(f"  {inferencia}: {count} ({percentual:.1f}%)")

        # Estatísticas cruzadas
        logger.info("\nDistribuição cruzada (dificuldade x classificação):")
        tabela_cruzada = df_resultado.groupby(['dificuldade', 'inferencia']).size()
        for (dificuldade, inferencia), count in tabela_cruzada.items():
            logger.info(f"  {dificuldade} + {inferencia}: {count}")

        logger.info("=" * 80)
        logger.info("PIPELINE CONCLUÍDO COM SUCESSO")
        logger.info("=" * 80)

        return str(arquivo_saida)

    except Exception as e:
        logger.error(f"Erro fatal no pipeline: {e}", exc_info=True)
        return None


def main() -> int:
    """
    Função principal para execução via linha de comando.

    Returns:
        Código de saída (0 = sucesso, 1 = erro)
    """
    parser = argparse.ArgumentParser(
        description='Pipeline de classificação contextualizada de similaridade',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplo de uso:
  python pipeline.py \\
    --csv data/input/resultado_analise_similaridade.csv \\
    --enunciados data/enunciados \\
    --few-shot data/few_shot \\
    --thresholds config/thresholds.json \\
    --saida outputs
        """
    )

    parser.add_argument(
        '--csv',
        required=True,
        help='Caminho do CSV de entrada com similaridades'
    )

    parser.add_argument(
        '--enunciados',
        required=True,
        help='Diretório com arquivos de enunciados (.txt)'
    )

    parser.add_argument(
        '--few-shot',
        default='data/few_shot',
        help='Diretório com exemplos few-shot (padrão: data/few_shot)'
    )

    parser.add_argument(
        '--thresholds',
        default='config/thresholds.json',
        help='Arquivo JSON com thresholds (padrão: config/thresholds.json)'
    )

    parser.add_argument(
        '--saida',
        default='outputs',
        help='Diretório de saída (padrão: outputs)'
    )

    parser.add_argument(
        '--modelo',
        default='llama-3.3-70b-versatile',
        help='Modelo Groq a utilizar (padrão: llama-3.3-70b-versatile)'
    )

    args = parser.parse_args()

    # Executa pipeline
    resultado = executar_pipeline(
        csv_entrada=args.csv,
        dir_enunciados=args.enunciados,
        dir_few_shot=args.few_shot,
        arquivo_thresholds=args.thresholds,
        dir_saida=args.saida,
        modelo=args.modelo
    )

    if resultado:
        print(f"\n> Pipeline concluído com sucesso!")
        print(f"  Resultado salvo em: {resultado}")
        return 0
    else:
        print(f"\nX Pipeline falhou. Verifique os logs em outputs/logs/pipeline.log")
        return 1


if __name__ == '__main__':
    sys.exit(main())
