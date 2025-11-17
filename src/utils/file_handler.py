import json
import re
import pandas as pd
from pathlib import Path
from typing import Any, Dict, List, Optional
import logging


def ler_arquivo_texto(caminho: str) -> str:
    """
    Lê o conteúdo de um arquivo de texto.

    Args:
        caminho: Caminho do arquivo

    Returns:
        Conteúdo do arquivo como string

    Raises:
        FileNotFoundError: Se o arquivo não existir
    """
    caminho_path = Path(caminho)
    if not caminho_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    return caminho_path.read_text(encoding='utf-8')


def ler_json(caminho: str) -> Dict[str, Any]:
    """
    Lê um arquivo JSON e retorna como dicionário.

    Args:
        caminho: Caminho do arquivo JSON

    Returns:
        Dicionário com o conteúdo do JSON

    Raises:
        FileNotFoundError: Se o arquivo não existir
    """
    caminho_path = Path(caminho)
    if not caminho_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    with caminho_path.open('r', encoding='utf-8') as f:
        return json.load(f)


def salvar_json(dados: Dict[str, Any], caminho: str, indent: int = 2) -> None:
    """
    Salva um dicionário como arquivo JSON.

    Args:
        dados: Dicionário a ser salvo
        caminho: Caminho do arquivo de destino
        indent: Indentação do JSON (padrão: 2)
    """
    caminho_path = Path(caminho)
    caminho_path.parent.mkdir(parents=True, exist_ok=True)

    with caminho_path.open('w', encoding='utf-8') as f:
        json.dump(dados, f, ensure_ascii=False, indent=indent)


def ler_csv(caminho: str, **kwargs) -> pd.DataFrame:
    """
    Lê um arquivo CSV detectando automaticamente o separador (| ou ,).

    Args:
        caminho: Caminho do arquivo CSV
        **kwargs: Argumentos adicionais para pd.read_csv

    Returns:
        DataFrame com os dados do CSV

    Raises:
        FileNotFoundError: Se o arquivo não existir
    """
    caminho_path = Path(caminho)
    if not caminho_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    # Lê a primeira linha para detectar o separador
    with caminho_path.open('r', encoding='utf-8') as f:
        primeira_linha = f.readline().strip()

    # Detecta o separador
    if '|' in primeira_linha:
        separador = '|'
    else:
        separador = ','

    # Define separador se não foi especificado
    if 'sep' not in kwargs and 'delimiter' not in kwargs:
        kwargs['sep'] = separador

    return pd.read_csv(caminho, **kwargs)


def salvar_csv(df: pd.DataFrame, caminho: str, separador: str = ',', **kwargs) -> None:
    """
    Salva um DataFrame como arquivo CSV.

    Args:
        df: DataFrame a ser salvo
        caminho: Caminho do arquivo de destino
        separador: Separador a usar (padrão: ',')
        **kwargs: Argumentos adicionais para df.to_csv
    """
    caminho_path = Path(caminho)
    caminho_path.parent.mkdir(parents=True, exist_ok=True)

    # Define índice como False se não especificado
    if 'index' not in kwargs:
        kwargs['index'] = False

    df.to_csv(caminho, sep=separador, **kwargs)


def buscar_enunciado(exercicio_id: str, dir_enunciados: str) -> Optional[str]:
    """
    Busca arquivo de enunciado de forma flexível por padrão de nome.

    Procura arquivos .txt que contenham o ID do exercício no nome,
    aplicando sistema de prioridade para garantir consistência.

    Ordem de prioridade (para exercicio_id='1' ou '01'):
    1. exercicio_01.txt (formato padrão com zero à esquerda)
    2. exercicio_1.txt (formato padrão sem zero)
    3. 01.txt (apenas número com zero)
    4. 1.txt (apenas número sem zero)
    5. ex1.txt, ex01.txt, etc.

    Args:
        exercicio_id: ID do exercício (pode ser "1", "01", "exercicio_01", etc.)
        dir_enunciados: Diretório onde buscar os enunciados

    Returns:
        Caminho absoluto do arquivo encontrado, ou None se não encontrado

    Examples:
        >>> buscar_enunciado("1", "data/enunciados")
        'data/enunciados/exercicio_01.txt'
        >>> buscar_enunciado("exercicio_15", "data/enunciados")
        'data/enunciados/exercicio_15.txt'
    """
    logger = logging.getLogger('file_handler')
    dir_path = Path(dir_enunciados)

    if not dir_path.exists():
        logger.warning(f"Diretório de enunciados não encontrado: {dir_enunciados}")
        return None

    # Extrai o número do exercicio_id
    # Suporta: "1", "01", "exercicio_01", "ex1", etc.
    match = re.search(r'(\d+)', exercicio_id)
    if not match:
        logger.warning(f"Não foi possível extrair número do ID: {exercicio_id}")
        return None

    numero = match.group(1)
    numero_sem_zero = str(int(numero))  # Remove zeros à esquerda: "01" -> "1"
    numero_com_zero = numero.zfill(2)   # Garante 2 dígitos: "1" -> "01"

    # Define padrões de busca em ordem de prioridade
    padroes_prioridade = [
        f"exercicio_{numero_com_zero}.txt",  # exercicio_01.txt
        f"exercicio_{numero_sem_zero}.txt",  # exercicio_1.txt
        f"{numero_com_zero}.txt",            # 01.txt
        f"{numero_sem_zero}.txt",            # 1.txt
        f"ex{numero_com_zero}.txt",          # ex01.txt
        f"ex{numero_sem_zero}.txt",          # ex1.txt
    ]

    # Busca por padrões de prioridade
    for padrao in padroes_prioridade:
        caminho = dir_path / padrao
        if caminho.exists():
            logger.info(f"Enunciado encontrado: {padrao}")
            return str(caminho)

    # Se não encontrou padrões exatos, busca qualquer arquivo contendo o número
    todos_txt = list(dir_path.glob('*.txt'))

    for arquivo in todos_txt:
        # Verifica se o nome do arquivo contém o número do exercício
        # Aceita tanto "01" quanto "1" dentro de nomes mais complexos
        # Ex: lista_exercicio_01_resolvida.txt
        pattern = rf'(?:^|_)0*{numero_sem_zero}(?:_|\.txt$)'
        if re.search(pattern, arquivo.name):
            logger.info(f"Enunciado encontrado (busca flexível): {arquivo.name}")
            return str(arquivo)

    logger.warning(f"Nenhum enunciado encontrado para exercício '{exercicio_id}' em {dir_enunciados}")
    return None
