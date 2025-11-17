#!/usr/bin/env python3
"""
Script simplificado para executar o pipeline sem parâmetros.
Detecta automaticamente os inputs e usa configuração padrão.
"""

import sys
from pathlib import Path
from typing import Optional

from pipeline import executar_pipeline


def detectar_csv_entrada(dir_input: str = 'data/input') -> Optional[str]:
    """
    Detecta arquivo CSV de entrada no diretório especificado.

    Args:
        dir_input: Diretório onde procurar CSVs

    Returns:
        Caminho do CSV selecionado ou None se não encontrado
    """
    dir_path = Path(dir_input)

    if not dir_path.exists():
        print(f"X Diretório não encontrado: {dir_input}")
        print(f"  Crie o diretório e coloque o CSV de similaridades lá.")
        return None

    # Lista todos os CSVs
    csvs = sorted(dir_path.glob('*.csv'))

    if not csvs:
        print(f"X Nenhum arquivo CSV encontrado em {dir_input}/")
        print(f"  Coloque o CSV de similaridades no diretório.")
        return None

    if len(csvs) == 1:
        # Apenas um CSV, usa automaticamente
        csv_path = csvs[0]
        print(f"> CSV encontrado: {csv_path.name}")
        return str(csv_path)

    # Múltiplos CSVs, pede para usuário escolher
    print(f"\nMúltiplos CSVs encontrados em {dir_input}/:")
    print()
    for i, csv in enumerate(csvs, 1):
        tamanho = csv.stat().st_size / 1024  # KB
        print(f"  {i}. {csv.name} ({tamanho:.1f} KB)")
    print()

    while True:
        try:
            escolha = input("Escolha o número do CSV [1]: ").strip()

            if not escolha:
                escolha = "1"

            idx = int(escolha) - 1

            if 0 <= idx < len(csvs):
                csv_path = csvs[idx]
                print(f"> CSV selecionado: {csv_path.name}")
                return str(csv_path)
            else:
                print(f"X Número inválido. Digite um número entre 1 e {len(csvs)}")
        except ValueError:
            print("X Digite um número válido")
        except KeyboardInterrupt:
            print("\n\nX Operação cancelada pelo usuário")
            return None


def contar_arquivos_txt(dir_path: str) -> int:
    """
    Conta arquivos .txt em um diretório.

    Args:
        dir_path: Caminho do diretório

    Returns:
        Número de arquivos .txt encontrados
    """
    path = Path(dir_path)
    if not path.exists():
        return 0
    return len(list(path.glob('*.txt')))


def validar_inputs() -> bool:
    """
    Valida se os diretórios e arquivos necessários existem.

    Returns:
        True se tudo OK, False caso contrário
    """
    erros = []

    # Valida diretório de enunciados
    if not Path('data/enunciados').exists():
        erros.append("X Diretório data/enunciados/ não encontrado")
    else:
        num_enunciados = contar_arquivos_txt('data/enunciados')
        if num_enunciados == 0:
            erros.append("X Nenhum enunciado (.txt) encontrado em data/enunciados/")

    # Valida arquivo de thresholds
    if not Path('config/thresholds.json').exists():
        erros.append("X Arquivo config/thresholds.json não encontrado")

    if erros:
        print("\nERROS DE CONFIGURAÇÃO:\n")
        for erro in erros:
            print(f"  {erro}")
        print()
        return False

    return True


def exibir_configuracao(
    csv_path: str,
    dir_enunciados: str = 'data/enunciados',
    dir_few_shot: str = 'data/few_shot',
    thresholds: str = 'config/thresholds.json'
) -> None:
    """
    Exibe configuração detectada antes de executar.

    Args:
        csv_path: Caminho do CSV de entrada
        dir_enunciados: Diretório de enunciados
        dir_few_shot: Diretório de exemplos few-shot
        thresholds: Arquivo de thresholds
    """
    print()
    print("=" * 70)
    print("CONFIGURAÇÃO DETECTADA")
    print("=" * 70)
    print()
    print(f"CSV de entrada:")
    print(f"  {csv_path}")
    print()

    num_enunciados = contar_arquivos_txt(dir_enunciados)
    print(f"Enunciados:")
    print(f"  {dir_enunciados}/ ({num_enunciados} arquivos .txt)")
    print()

    num_exemplos = contar_arquivos_txt(dir_few_shot)
    if num_exemplos > 0:
        print(f"Exemplos few-shot:")
        print(f"  {dir_few_shot}/ ({num_exemplos} exemplos)")
        print()

    print(f"Thresholds:")
    print(f"  {thresholds}")
    print()

    print(f"Saída:")
    print(f"  outputs/resultado_classificacao_TIMESTAMP.csv")
    print()
    print("=" * 70)
    print()


def main() -> int:
    """
    Função principal do script simplificado.

    Returns:
        Código de saída (0 = sucesso, 1 = erro)
    """
    print()
    print("CLASSIFICADOR DE SIMILARIDADE CONTEXTUALIZADA")
    print("Execução simplificada com configuração automática")
    print()

    # Valida inputs básicos
    if not validar_inputs():
        print("Dica: Verifique a documentação em README.md")
        return 1

    # Detecta CSV de entrada
    csv_path = detectar_csv_entrada()
    if not csv_path:
        return 1

    # Configuração padrão
    dir_enunciados = 'data/enunciados'
    dir_few_shot = 'data/few_shot'
    thresholds = 'config/thresholds.json'
    dir_saida = 'outputs'

    # Exibe configuração detectada
    exibir_configuracao(csv_path, dir_enunciados, dir_few_shot, thresholds)

    # Pede confirmação
    try:
        input("Pressione ENTER para continuar ou Ctrl+C para cancelar... ")
        print()
    except KeyboardInterrupt:
        print("\n\nX Operação cancelada pelo usuário")
        return 1

    # Executa pipeline
    resultado = executar_pipeline(
        csv_entrada=csv_path,
        dir_enunciados=dir_enunciados,
        dir_few_shot=dir_few_shot,
        arquivo_thresholds=thresholds,
        dir_saida=dir_saida
    )

    if resultado:
        print()
        print("=" * 70)
        print("> PIPELINE CONCLUÍDO COM SUCESSO!")
        print("=" * 70)
        print()
        print(f"Resultado salvo em:")
        print(f"  {resultado}")
        print()
        print(f"Logs disponíveis em:")
        print(f"  outputs/logs/pipeline.log")
        print()
        return 0
    else:
        print()
        print("=" * 70)
        print("X PIPELINE FALHOU")
        print("=" * 70)
        print()
        print("Verifique os logs em:")
        print(f"  outputs/logs/pipeline.log")
        print()
        return 1


if __name__ == '__main__':
    sys.exit(main())
