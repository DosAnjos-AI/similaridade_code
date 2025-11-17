import os
import time
import hashlib
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
from groq import Groq

from src.llm.prompt_templates import montar_prompt_classificacao, parsear_resposta_llm
from src.utils.file_handler import ler_arquivo_texto, ler_json, salvar_json
from src.utils.logger import configurar_logger


class ClassificadorDificuldade:
    """
    Classificador de dificuldade de exercícios usando Groq API.
    """

    def __init__(self, modelo: str = 'llama-3.3-70b-versatile'):  #str = 'llama-3.1-70b-versatile' no parametro modelo para trocar de modelo
        """
        Inicializa o classificador de dificuldade.

        Args:
            modelo: Nome do modelo Groq a ser utilizado
        """
        load_dotenv('config/.env')

        api_key = os.getenv('GROQ_API_KEY')
        if not api_key:
            raise ValueError("GROQ_API_KEY não encontrada nas variáveis de ambiente")

        self.modelo = modelo
        self.cliente = Groq(api_key=api_key)
        self.exemplos_few_shot: List[str] = []
        self.cache_path = Path('outputs/cache_classificacoes.json')
        self.cache: Dict[str, Dict[str, str]] = self._carregar_cache()
        self.logger = configurar_logger('classificador')

    def _carregar_cache(self) -> Dict[str, Dict[str, str]]:
        """
        Carrega o cache de classificações do arquivo JSON.

        Returns:
            Dicionário com cache de classificações
        """
        if self.cache_path.exists():
            try:
                return ler_json(str(self.cache_path))
            except Exception as e:
                self.logger.warning(f"Erro ao carregar cache: {e}. Iniciando cache vazio.")
                return {}
        return {}

    def _salvar_cache(self) -> None:
        """
        Salva o cache de classificações no arquivo JSON.
        """
        try:
            salvar_json(self.cache, str(self.cache_path))
        except Exception as e:
            self.logger.error(f"Erro ao salvar cache: {e}")

    def _gerar_hash_enunciado(self, enunciado: str) -> str:
        """
        Gera hash MD5 do enunciado para usar como chave de cache.

        Args:
            enunciado: Texto do enunciado

        Returns:
            Hash MD5 em hexadecimal
        """
        return hashlib.md5(enunciado.encode('utf-8')).hexdigest()

    def _extrair_nome_enunciado(self, enunciado: str) -> str:
        """
        Extrai o nome/título do enunciado (primeira linha não vazia).

        Args:
            enunciado: Texto completo do enunciado

        Returns:
            Primeira linha não vazia, limitada a 80 caracteres
        """
        for linha in enunciado.split('\n'):
            linha_limpa = linha.strip()
            if linha_limpa:
                return linha_limpa[:80]

        return "Sem título"

    def carregar_exemplos_few_shot(self, dir_path: str) -> None:
        """
        Carrega exemplos few-shot de um diretório.

        Args:
            dir_path: Caminho do diretório contendo os exemplos
        """
        dir_path_obj = Path(dir_path)

        if not dir_path_obj.exists():
            self.logger.warning(f"Diretório de exemplos não encontrado: {dir_path}")
            return

        self.exemplos_few_shot = []

        # Carrega todos os arquivos .txt do diretório
        for arquivo in sorted(dir_path_obj.glob('*.txt')):
            try:
                conteudo = ler_arquivo_texto(str(arquivo))
                self.exemplos_few_shot.append(conteudo)
                self.logger.info(f"Exemplo carregado: {arquivo.name}")
            except Exception as e:
                self.logger.error(f"Erro ao carregar exemplo {arquivo.name}: {e}")

        self.logger.info(f"Total de {len(self.exemplos_few_shot)} exemplos carregados")

    def _chamar_groq(self, prompt: str, max_tentativas: int = 3) -> Optional[str]:
        """
        Chama a API Groq com retry em caso de falha.

        Args:
            prompt: Prompt a ser enviado para a API
            max_tentativas: Número máximo de tentativas

        Returns:
            Resposta da API ou None se todas as tentativas falharem
        """
        for tentativa in range(max_tentativas):
            try:
                resposta = self.cliente.chat.completions.create(
                    model=self.modelo,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=0.3,
                    max_tokens=500
                )

                conteudo = resposta.choices[0].message.content
                return conteudo

            except Exception as e:
                self.logger.warning(
                    f"Tentativa {tentativa + 1}/{max_tentativas} falhou: {e}"
                )

                if tentativa < max_tentativas - 1:
                    # Backoff exponencial: 1s, 2s, 4s...
                    tempo_espera = 2 ** tentativa
                    self.logger.info(f"Aguardando {tempo_espera}s antes de tentar novamente...")
                    time.sleep(tempo_espera)
                else:
                    self.logger.error("Todas as tentativas de chamada à API falharam")
                    return None

        return None

    def classificar(
        self,
        enunciado: str,
        usar_cache: bool = True,
        nome_arquivo: Optional[str] = None
    ) -> Optional[Dict[str, str]]:
        """
        Classifica a dificuldade de um exercício.

        Args:
            enunciado: Texto do enunciado do exercício
            usar_cache: Se True, usa cache para evitar chamadas repetidas à API
            nome_arquivo: Nome do arquivo do enunciado (ex: 'exercicio_01.txt').
                         Se fornecido, usado como chave de cache.

        Returns:
            Dicionário com nome, dificuldade, confiança e justificativa, ou None se falhar
        """
        # Define chave de cache (usa nome_arquivo se fornecido, senão hash MD5)
        if nome_arquivo:
            chave_cache = nome_arquivo
        else:
            chave_cache = self._gerar_hash_enunciado(enunciado)

        # Verifica cache
        if usar_cache and chave_cache in self.cache:
            self.logger.info("Resultado encontrado no cache")
            resultado_cache = self.cache[chave_cache]

            # Garante que resultado do cache tenha o campo "nome"
            if 'nome' not in resultado_cache:
                resultado_cache['nome'] = self._extrair_nome_enunciado(enunciado)

            return resultado_cache

        # Monta o prompt
        prompt = montar_prompt_classificacao(enunciado, self.exemplos_few_shot)

        # Chama a API
        self.logger.info("Chamando API Groq para classificação...")
        resposta_raw = self._chamar_groq(prompt)

        if resposta_raw is None:
            self.logger.error("Falha ao obter resposta da API")
            return None

        # Parseia a resposta
        resultado = parsear_resposta_llm(resposta_raw)

        if resultado is None:
            self.logger.error(f"Falha ao parsear resposta da API: {resposta_raw}")
            return None

        # Adiciona o nome do enunciado ao resultado
        resultado['nome'] = self._extrair_nome_enunciado(enunciado)

        # Salva no cache
        if usar_cache:
            self.cache[chave_cache] = resultado
            self._salvar_cache()
            self.logger.info("Resultado salvo no cache")

        self.logger.info(
            f"Classificação concluída: {resultado['dificuldade']} "
            f"(confiança: {resultado['confianca']}%)"
        )

        return resultado
