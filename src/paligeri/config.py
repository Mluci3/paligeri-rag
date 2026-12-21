"""
paligeri/config.py
Configuração centralizada e clientes Azure compartilhados.

Responsabilidades:
- Carregar variáveis de ambiente (.env)
- Inicializar clientes Azure OpenAI e Azure AI Search
- Expor interfaces para indexer.py e rag.py

Padrões aplicados:
- Fail fast: erro claro se variável de ambiente não encontrada
- Single Responsibility: cada classe tem uma responsabilidade
- Injeção de dependência: clientes recebem config, não leem .env diretamente
- frozen=True: configuração imutável após inicialização
"""

import os
import logging
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv
from openai import (
    AzureOpenAI, OpenAI, APIError, APIConnectionError, BadRequestError, RateLimitError,
)
from azure.search.documents import SearchClient
from azure.search.documents.models import VectorizedQuery
from azure.core.credentials import AzureKeyCredential
from azure.core.exceptions import AzureError

from paligeri.contrato import (
    ERRO_API, ERRO_CONEXAO, ERRO_FILTRO, ERRO_RATE_LIMIT, ERRO_VAZIA,
    FRASE_RECUSA, DocRecuperado, Geracao, Uso,
)

# ============================================================================
# LOGS
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger(__name__)

# SDKs do Azure/OpenAI logam cada requisição HTTP em INFO; isso esconde
# os logs da aplicação. Mostramos apenas avisos e erros deles.
for _lib in ("azure", "httpx", "openai"):
    logging.getLogger(_lib).setLevel(logging.WARNING)

# Candidatos vetoriais no modo híbrido (o RRF precisa de mais que top_k)
HYBRID_K_VIZINHOS = 50

# ============================================================================
# CARREGAMENTO DO .env
# ============================================================================

# Sobe 3 níveis a partir de src/paligeri/ para encontrar .env na raiz
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
load_dotenv(os.path.join(ROOT_DIR, ".env"))


def _get_env(key: str) -> str:
    """
    Lê variável de ambiente obrigatória.
    Fail fast: lança EnvironmentError imediatamente se não encontrada.
    Nunca retorna None — garante que o sistema não inicia com config incompleta.
    """
    value = os.getenv(key)
    if not value:
        raise EnvironmentError(
            f"[config.py] Variável '{key}' não encontrada no .env. "
            f"Verifique o arquivo .env na raiz do projeto."
        )
    return value


def _get_env_opcional(key: str, padrao: str) -> str:
    """Variável opcional: usa o valor padrão quando ausente no .env."""
    return os.getenv(key) or padrao


# Versão da API compatível com modelos de raciocínio (max_completion_tokens,
# reasoning_effort). Sobrescreva com AZURE_OPENAI_API_VERSION no .env.
API_VERSION_PADRAO = "2025-04-01-preview"


# ============================================================================
# DATACLASS DE CONFIGURAÇÃO
# ============================================================================

@dataclass(frozen=True)
class AzureConfig:
    """
    Configuração imutável dos recursos Azure.

    frozen=True: após criado, nenhum atributo pode ser alterado.
    Garante consistência durante toda a execução.
    """
    openai_endpoint: str
    openai_key: str
    deployment_gpt: str
    deployment_embedding: str
    search_endpoint: str
    search_key: str
    search_index: str
    # Opcionais (têm padrão) — ficam por último no dataclass
    api_version: str = API_VERSION_PADRAO
    # True para modelos de raciocínio (GPT-5, o-series): sem temperature,
    # usa max_completion_tokens e reasoning_effort. Explícito em vez de
    # "adivinhar" pelo nome do deployment, que é livre.
    modelo_raciocinio: bool = False

    @classmethod
    def from_env(cls) -> "AzureConfig":
        """
        Factory method: lê todas as variáveis do .env de uma vez.
        Ponto único de entrada para configuração.
        """
        log.info("🔧 Carregando configuração do .env...")
        config = cls(
            openai_endpoint=_get_env("AZURE_OPENAI_ENDPOINT"),
            openai_key=_get_env("AZURE_OPENAI_KEY"),
            deployment_gpt=_get_env("AZURE_OPENAI_DEPLOYMENT"),
            deployment_embedding=_get_env("AZURE_EMBEDDING_DEPLOYMENT"),
            search_endpoint=_get_env("AZURE_SEARCH_ENDPOINT"),
            search_key=_get_env("AZURE_SEARCH_KEY"),
            search_index=_get_env("AZURE_SEARCH_INDEX"),
            api_version=_get_env_opcional("AZURE_OPENAI_API_VERSION", API_VERSION_PADRAO),
            modelo_raciocinio=_get_env_opcional("AZURE_OPENAI_REASONING", "false").lower() == "true",
        )
        log.info("✅ Configuração carregada com sucesso.")
        return config


# ============================================================================
# CLIENTE AZURE OPENAI
# ============================================================================

class AzureOpenAIClient:
    """
    Encapsula chamadas ao Azure OpenAI.

    Responsabilidade única:
    - gerar_embedding(): vetoriza textos para indexação e busca
    - gerar_resposta(): gera texto baseado em contexto (RAG)

    Um único recurso Azure OpenAI serve ambos os deployments
    (embeddings + GPT), por isso um único cliente é suficiente.
    """

    def __init__(self, config: AzureConfig):
        self._config = config
        self._client = AzureOpenAI(
            azure_endpoint=config.openai_endpoint,
            api_key=config.openai_key,
            api_version=config.api_version,
        )
        log.info("✅ AzureOpenAIClient inicializado: %s", config.openai_endpoint)

    def _params_geracao(self, max_saida: int) -> dict:
        """
        Parâmetros de geração conforme o tipo de modelo.

        - Clássico (gpt-4o): temperature=0 para máximo determinismo.
        - Raciocínio (gpt-5.x): temperature não é aceito; max_completion_tokens
          inclui os tokens de "pensamento", por isso a margem é maior
          (senão o modelo gasta tudo pensando e devolve resposta vazia).
          reasoning_effort="low": em RAG a busca já fez o trabalho pesado.
        """
        if self._config.modelo_raciocinio:
            return {
                "max_completion_tokens": max_saida * 4,
                "reasoning_effort": "low",
            }
        return {"temperature": 0.0, "max_tokens": max_saida}

    def gerar_embedding(self, texto: str) -> Optional[list[float]]:
        """
        Gera embedding vetorial (1536 dimensões) de um texto.

        Usado por:
        - indexer.py: vetoriza documentos antes de indexar
        - rag.py: vetoriza a query do usuário antes de buscar
        """
        try:
            response = self._client.embeddings.create(
                model=self._config.deployment_embedding,
                input=texto
            )
            return response.data[0].embedding

        except RateLimitError:
            log.error("❌ Rate limit atingido (embeddings). Aguarde e tente novamente.")
            return None
        except APIConnectionError:
            log.error("❌ Falha de conexão com Azure OpenAI. Verifique o endpoint.")
            return None
        except APIError as e:
            log.error("❌ Erro na API OpenAI (embeddings): %s", str(e))
            return None

    def gerar_embeddings(self, textos: list[str]) -> Optional[list[list[float]]]:
        """
        Embeddings em LOTE: uma requisição para vários textos.

        Por quê: o deployment tem limite de requisições (10 a cada 10 s).
        Indexar 1.500 chunks um a um levaria ~25 min; em lotes de 16, ~100
        requisições. A API devolve os vetores na mesma ordem dos textos
        (ordenamos por 'index' por segurança).
        """
        try:
            response = self._client.embeddings.create(
                model=self._config.deployment_embedding,
                input=textos,
            )
            return [d.embedding for d in sorted(response.data, key=lambda d: d.index)]
        except RateLimitError:
            log.error("❌ Rate limit atingido (embeddings em lote).")
            return None
        except APIConnectionError:
            log.error("❌ Falha de conexão com Azure OpenAI. Verifique o endpoint.")
            return None
        except APIError as e:
            log.error("❌ Erro na API OpenAI (embeddings em lote): %s", str(e))
            return None

    def gerar_resposta(self, query: str, contexto: str) -> Geracao:
        """
        Gera resposta fundamentada nos documentos recuperados (RAG).

        System prompt com regras de groundedness:
        - Responde APENAS com base nos documentos fornecidos
        - Recusa com a frase padronizada (contrato.FRASE_RECUSA)
        - Cita a fonte de cada afirmação
        - Não interpola entre documentos

        Devolve Geracao: texto + tokens usados, ou erro TIPADO (rate limit,
        conexão, filtro de conteúdo...) em vez de um None indistinto.
        Parâmetros de geração: ver _params_geracao() (clássico x raciocínio).
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "Você é um assistente clínico especializado em cuidados paliativos e geriatria. "
                    "Seu único papel é responder perguntas com base nos documentos fornecidos pelo usuário.\n\n"
                    "REGRAS OBRIGATÓRIAS:\n"
                    "1. Use EXCLUSIVAMENTE as informações presentes nos documentos fornecidos.\n"
                    "2. NUNCA invente, suponha ou complemente com conhecimento externo.\n"
                    "3. NUNCA crie exemplos, casos clínicos ou situações não descritas nos documentos.\n"
                    "4. Se a pergunta não puder ser respondida com os documentos, responda EXATAMENTE:\n"
                    f"   '{FRASE_RECUSA}'\n"
                    "5. Cite sempre o título do documento de onde a informação foi extraída.\n"
                    "6. Não interpole entre documentos para criar conclusões não explícitas.\n\n"
                    "FORMATO OBRIGATÓRIO DA RESPOSTA:\n"
                    "- Resposta: <resposta direta baseada nos documentos>\n"
                    "- Fonte: <título do documento utilizado>\n"
                    "- Limitação: <o que os documentos NÃO cobrem sobre a pergunta, se houver>\n"
                )
            },
            {
                "role": "user",
                "content": (
                    f"Documentos relevantes:\n\n{contexto}\n\n"
                    f"Pergunta: {query}"
                )
            }
        ]

        try:
            response = self._client.chat.completions.create(
                model=self._config.deployment_gpt,
                messages=messages,
                **self._params_geracao(800),
            )
        except APIError as e:
            erro = self._classificar_erro(e)
            log.error("❌ Erro na geração (%s): %s", erro, str(e))
            return Geracao(texto=None, erro=erro)

        escolha = response.choices[0]
        uso = self._extrair_uso(response)
        if escolha.finish_reason == "content_filter":
            log.error("❌ Resposta bloqueada pelo filtro de conteúdo do Azure.")
            return Geracao(None, uso, escolha.finish_reason, ERRO_FILTRO)
        texto = self._extrair_texto(response)
        return Geracao(texto, uso, escolha.finish_reason, None if texto else ERRO_VAZIA)

    @staticmethod
    def _classificar_erro(e: APIError) -> str:
        """
        Traduz a exceção da API num tipo de erro do contrato.
        Ordem importa: RateLimitError e APIConnectionError são subclasses de APIError.
        O filtro de conteúdo do Azure chega como 400 com code='content_filter'
        (prompt bloqueado); o bloqueio da SAÍDA vem em finish_reason.
        """
        if isinstance(e, RateLimitError):
            return ERRO_RATE_LIMIT
        if isinstance(e, APIConnectionError):
            return ERRO_CONEXAO
        if isinstance(e, BadRequestError) and getattr(e, "code", None) == "content_filter":
            return ERRO_FILTRO
        return ERRO_API

    @staticmethod
    def _extrair_uso(response) -> Optional[Uso]:
        """Tokens da resposta (tolerante: campos ausentes viram 0)."""
        usage = getattr(response, "usage", None)
        if usage is None:
            return None
        detalhes = getattr(usage, "completion_tokens_details", None)
        return Uso(
            tokens_entrada=getattr(usage, "prompt_tokens", 0) or 0,
            tokens_saida=getattr(usage, "completion_tokens", 0) or 0,
            tokens_raciocinio=getattr(detalhes, "reasoning_tokens", 0) or 0,
        )

    def chat_json(self, system: str, user: str, max_tokens: int = 300) -> Optional[str]:
        """
        Chamada genérica que força saída JSON (response_format).
        Usada pelo eval.py como "LLM-as-judge". Separada de gerar_resposta()
        para não misturar o prompt clínico com o prompt do avaliador.
        """
        try:
            response = self._client.chat.completions.create(
                model=self._config.deployment_gpt,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                **self._params_geracao(max_tokens),
            )
            return self._extrair_texto(response)
        except (RateLimitError, APIError) as e:
            log.error("❌ Erro na API OpenAI (juiz): %s", str(e))
            return None

    @staticmethod
    def _extrair_texto(response) -> Optional[str]:
        """
        Extrai o texto da resposta e detecta a falha silenciosa típica de
        modelos de raciocínio: finish_reason='length' com conteúdo vazio
        (o limite foi consumido pelos tokens de raciocínio).
        """
        escolha = response.choices[0]
        texto = escolha.message.content
        if not texto:
            log.error("❌ Resposta vazia do modelo (finish_reason=%s). "
                      "Se for 'length', aumente o limite de tokens.", escolha.finish_reason)
            return None
        return texto


# ============================================================================
# JUIZ EXTERNO (LLM-as-judge de outro provedor)
# ============================================================================

# Provedores com API compatível com OpenAI: mesma biblioteca, outro endereço.
PROVEDORES_JUIZ = {
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_chave": "GEMINI_API_KEY",
    },
    "openai": {
        "base_url": None,  # endpoint padrão da OpenAI
        "env_chave": "OPENAI_API_KEY",
    },
}


class JuizExterno:
    """
    Juiz de avaliação hospedado FORA do Azure (Gemini ou OpenAI).

    Por que existe: quando gerador e juiz são o mesmo modelo, há viés de
    autoavaliação (self-preference). Um juiz de outra família e de maior
    capacidade dá notas mais confiáveis.

    Expõe a mesma interface de AzureOpenAIClient.chat_json(): o eval.py
    não precisa saber qual juiz está usando (duck typing).

    Use nomes de modelo com versão explícita (ex.: gemini-3.1-pro-preview), nunca
    apelidos "*-latest": se o juiz muda por baixo, as notas deixam de ser
    comparáveis entre execuções.
    """

    def __init__(self, provedor: str, modelo: str, chave: str):
        if provedor not in PROVEDORES_JUIZ:
            raise ValueError(f"Provedor de juiz desconhecido: {provedor}")
        self.provedor = provedor
        self.modelo = modelo
        self._client = OpenAI(api_key=chave, base_url=PROVEDORES_JUIZ[provedor]["base_url"])
        log.info("✅ Juiz externo: %s / %s", provedor, modelo)

    @classmethod
    def from_env(cls, provedor: str) -> "JuizExterno":
        """Lê a chave do provedor e JUIZ_MODELO do .env (fail fast)."""
        if provedor not in PROVEDORES_JUIZ:
            raise ValueError(f"Provedor de juiz desconhecido: {provedor}")
        chave = _get_env(PROVEDORES_JUIZ[provedor]["env_chave"])
        return cls(provedor, _get_env("JUIZ_MODELO"), chave)

    def chat_json(self, system: str, user: str, max_tokens: int = 300) -> Optional[str]:
        """
        Margem de tokens generosa: modelos atuais (Gemini Pro, GPT-5) "pensam"
        antes de responder, e esse raciocínio conta no limite de saída.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.modelo,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
                max_completion_tokens=max_tokens * 10,
            )
            return AzureOpenAIClient._extrair_texto(response)
        except (RateLimitError, APIError) as e:
            log.error("❌ Erro no juiz %s: %s", self.provedor, str(e))
            return None


# ============================================================================
# CLIENTE AZURE AI SEARCH
# ============================================================================

class AzureSearchClient:
    """
    Encapsula operações no Azure AI Search.

    Responsabilidade única:
    - indexar(): recebe documentos vetorizados e sobe no índice
    - buscar(): recebe embedding da query e retorna docs relevantes

    api_version="2024-07-01": versão estável fixada explicitamente.
    """

    def __init__(self, config: AzureConfig):
        self._config = config
        self._client = SearchClient(
            endpoint=config.search_endpoint,
            index_name=config.search_index,
            credential=AzureKeyCredential(config.search_key),
            api_version="2024-07-01"
        )
        log.info("✅ AzureSearchClient inicializado: %s | índice: %s",
                 config.search_endpoint, config.search_index)

    def indexar(self, documentos: list[dict]) -> bool:
        """
        Indexa documentos vetorizados no Azure AI Search.
        Idempotente: documentos com mesmo 'id' são atualizados, não duplicados.
        """
        try:
            result = self._client.upload_documents(documents=documentos)
            sucesso = sum(1 for r in result if r.succeeded)
            falha = len(documentos) - sucesso

            if falha > 0:
                log.warning("⚠️ %d/%d documentos falharam.", falha, len(documentos))

            log.info("✅ %d/%d documentos indexados.", sucesso, len(documentos))
            return falha == 0

        except AzureError as e:
            log.error("❌ Erro ao indexar: %s", str(e))
            return False

    def buscar(
        self,
        embedding: list[float],
        top_k: int = 3,
        texto: Optional[str] = None,
    ) -> Optional[list[DocRecuperado]]:
        """
        Busca no índice. Dois modos:

        - Vetorial pura (texto=None): similaridade de cosseno (HNSW).
        - Híbrida (texto informado): BM25 (palavras-chave) + vetorial,
          combinadas pelo Azure via RRF (Reciprocal Rank Fusion).

        Por que híbrida? A vetorial acerta paráfrases, mas erra termos
        exatos (siglas, nomes de escalas). A BM25 é o oposto. E só a parte
        textual aplica synonym maps (ex.: "demência" → "déficit cognitivo").

        No modo híbrido, a parte vetorial busca HYBRID_K_VIZINHOS candidatos
        para que o RRF tenha material para fundir; `top` corta no final.

        Retorno: lista (possivelmente vazia = nada encontrado) ou None em
        caso de FALHA da busca. A distinção importa: falha técnica não pode
        virar "não há documentos" e, com isso, uma recusa silenciosa.
        O score (@search.score) acompanha cada documento; a escala depende
        do modo (RRF na híbrida, cosseno na vetorial) — não compare entre modos.
        """
        try:
            k_vetorial = top_k if texto is None else max(top_k, HYBRID_K_VIZINHOS)
            vector_query = VectorizedQuery(
                vector=embedding,
                k_nearest_neighbors=k_vetorial,
                fields="embedding"
            )

            results = self._client.search(
                search_text=texto,
                vector_queries=[vector_query],
                select=["id", "titulo", "conteudo", "categoria"],
                top=top_k,
            )

            documentos = []
            for result in results:
                documentos.append(DocRecuperado(
                    id=result["id"],
                    titulo=result["titulo"],
                    conteudo=result["conteudo"],
                    categoria=result["categoria"],
                    score=result.get("@search.score"),
                ))
                if len(documentos) >= top_k:
                    break

            log.info("🔍 %d documentos encontrados.", len(documentos))
            return documentos

        except AzureError as e:
            log.error("❌ Erro na busca: %s", str(e))
            return None
