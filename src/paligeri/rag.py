"""
paligeri/rag.py
Pipeline de inferência RAG (Retrieval-Augmented Generation).

Responsabilidade única:
- Receber query do usuário
- Gerar embedding da query
- Buscar documentos relevantes no Azure AI Search
- Gerar resposta fundamentada com GPT
- Devolver uma Consulta (contrato.py) com tudo o que aconteceu

responder() é o ÚNICO caminho de inferência: CLI, avaliação e (futuramente)
API e observabilidade consomem a mesma Consulta.

Uso (a partir da raiz do projeto):
    PYTHONPATH=src python -m paligeri.rag
"""

import logging
import time
from typing import Optional

from paligeri.config import AzureConfig, AzureOpenAIClient, AzureSearchClient
from paligeri.contrato import (
    ERRO_BUSCA, ERRO_EMBEDDING, FRASE_RECUSA, RECUSA_MODELO, RECUSA_SEM_DOCS,
    Consulta, DocRecuperado, eh_recusa,
)

log = logging.getLogger(__name__)


def _ms_desde(inicio: float) -> float:
    return round((time.perf_counter() - inicio) * 1000, 1)


# ============================================================================
# RAG PIPELINE
# ============================================================================

class RAGPipeline:
    """
    Orquestra o pipeline de inferência RAG.

    Fluxo de responder():
    1. Embedding da query (mesmo modelo usado na indexação)
    2. Busca (híbrida por padrão, ou vetorial)
    3. Sem documentos → recusa SEM chamar o GPT
    4. Monta contexto e gera resposta fundamentada

    Não conhece nada sobre indexação ou corpus.
    Depende exclusivamente das abstrações de config.py.
    """

    def __init__(
        self,
        openai: AzureOpenAIClient,
        search: AzureSearchClient,
        hibrida: bool = True,
    ):
        self._openai = openai
        self._search = search
        self._hibrida = hibrida

    def montar_contexto(self, documentos: list[DocRecuperado]) -> str:
        """
        Monta o contexto textual a partir dos documentos recuperados.
        Formato estruturado para maximizar groundedness do GPT.
        """
        return "\n\n".join([
            f"Documento {i+1} - {doc.titulo}:\n{doc.conteudo}"
            for i, doc in enumerate(documentos)
        ])

    def responder(self, query: str, top_k: int = 3,
                  resposta_fixa: Optional[str] = None) -> Consulta:
        """
        Pipeline completo: query → embedding → busca → resposta.

        Args:
            query: Pergunta do usuário
            top_k: Número de documentos a recuperar (padrão: 3)
            resposta_fixa: substitui SÓ a etapa de geração por uma resposta
                já existente (rejulgamento no eval: as mesmas respostas,
                só o juiz varia). Todo o resto do caminho é o mesmo.

        Returns:
            Consulta — nunca None. Falha técnica fica em consulta.erro.
        """
        consulta = Consulta(pergunta=query)
        inicio = time.perf_counter()
        self._executar(consulta, top_k, resposta_fixa)
        consulta.latencias_ms["total"] = _ms_desde(inicio)
        return consulta

    def _executar(self, c: Consulta, top_k: int, resposta_fixa: Optional[str]) -> None:
        # 1. Embedding
        t = time.perf_counter()
        embedding = self._openai.gerar_embedding(c.pergunta)
        c.latencias_ms["embedding"] = _ms_desde(t)
        if embedding is None:
            log.error("❌ Falha ao gerar embedding da query.")
            c.erro = ERRO_EMBEDDING
            return

        # 2. Busca
        modo = "híbrida" if self._hibrida else "vetorial"
        log.info("🔍 Buscando documentos relevantes (busca %s)...", modo)
        t = time.perf_counter()
        docs = self._search.buscar(
            embedding,
            top_k=top_k,
            texto=c.pergunta if self._hibrida else None,
        )
        c.latencias_ms["busca"] = _ms_desde(t)
        if docs is None:
            c.erro = ERRO_BUSCA
            return
        c.docs = docs

        # 3. Sem documentos: recusa sem gastar GPT
        if not docs:
            log.warning("⚠️ Nenhum documento relevante encontrado.")
            c.resposta, c.recusou, c.motivo_recusa = FRASE_RECUSA, True, RECUSA_SEM_DOCS
            return

        for i, doc in enumerate(docs, 1):
            log.info("  [%d] %s (Categoria: %s | score: %s)",
                     i, doc.titulo, doc.categoria, doc.score)

        # 4. Contexto + geração
        c.contexto = self.montar_contexto(docs)
        if resposta_fixa is not None:
            c.resposta = resposta_fixa
        else:
            log.info("🤖 Gerando resposta com GPT...")
            t = time.perf_counter()
            geracao = self._openai.gerar_resposta(c.pergunta, c.contexto)
            c.latencias_ms["geracao"] = _ms_desde(t)
            c.uso = geracao.uso
            if geracao.erro:
                c.erro = geracao.erro
                return
            c.resposta = geracao.texto

        if eh_recusa(c.resposta):
            c.recusou, c.motivo_recusa = True, RECUSA_MODELO


# ============================================================================
# INTERFACE INTERATIVA
# ============================================================================

def executar_modo_interativo(pipeline: RAGPipeline):
    """
    Interface de linha de comando para consultas ao assistente.
    Loop até o usuário digitar 'sair'.
    """
    print("\n" + "=" * 70)
    print("🏥 PALIGERI — Assistente RAG: Cuidados Paliativos e Geriatria")
    print("   Azure OpenAI (East US 2) + Azure AI Search (East US)")
    print("=" * 70)
    print("\nDigite sua pergunta ou 'sair' para encerrar.\n")

    while True:
        try:
            query = input("🩺 Pergunta: ").strip()
        except (KeyboardInterrupt, EOFError):
            break

        if not query:
            continue

        if query.lower() in ["sair", "exit", "quit"]:
            break

        consulta = pipeline.responder(query)

        if consulta.ok:
            print(f"\n💡 RESPOSTA:\n{consulta.resposta}\n")
            print("-" * 70 + "\n")
        else:
            print(f"❌ Não foi possível gerar resposta (erro: {consulta.erro}). "
                  "Verifique os logs.\n")

    print("\n👋 Encerrando assistente. Até logo!")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    # Carrega configuração do .env (fail fast)
    try:
        config = AzureConfig.from_env()
    except EnvironmentError as e:
        log.error(str(e))
        return

    # Inicializa clientes (injeção de dependência)
    openai_client = AzureOpenAIClient(config)
    search_client = AzureSearchClient(config)

    # Inicializa pipeline
    pipeline = RAGPipeline(openai_client, search_client)

    # Executa modo interativo
    executar_modo_interativo(pipeline)


if __name__ == "__main__":
    main()