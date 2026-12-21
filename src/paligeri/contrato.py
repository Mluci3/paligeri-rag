"""
paligeri/contrato.py
Contrato único de uma consulta ao RAG.

Por que existe: CLI, avaliação (eval.py), observabilidade e a futura API
precisam das MESMAS informações sobre cada consulta (docs recuperados,
scores, tokens, latência, recusa, erro). Antes, responder() devolvia só o
texto e o eval remontava o pipeline por conta própria — dois caminhos que
divergiam. Agora todos consomem o objeto Consulta produzido por um único
caminho: RAGPipeline.responder().

Sem dependência de Azure: tipos puros, testáveis offline.
"""

from dataclasses import dataclass, field
from typing import Optional

# Frase de recusa padronizada: o prompt manda o modelo usá-la EXATAMENTE,
# o pipeline a usa quando não há documentos e o eval a detecta.
# Fonte única — não repetir o texto em outros módulos.
FRASE_RECUSA = (
    "Não encontrei informações suficientes nos documentos disponíveis "
    "para responder a esta pergunta."
)
# Trecho usado na detecção: tolera pequenas variações de pontuação/final.
_MARCA_RECUSA = "Não encontrei informações suficientes"

# Motivos de recusa
RECUSA_SEM_DOCS = "sem_docs"  # busca não trouxe documentos; GPT nem é chamado
RECUSA_MODELO = "modelo"      # o modelo leu o contexto e recusou

# Tipos de erro (falha técnica — diferente de recusa, que é comportamento correto)
ERRO_EMBEDDING = "embedding"
ERRO_BUSCA = "busca"
ERRO_RATE_LIMIT = "rate_limit"
ERRO_CONEXAO = "conexao"
ERRO_FILTRO = "filtro_conteudo"
ERRO_VAZIA = "resposta_vazia"
ERRO_API = "api"


def eh_recusa(texto: Optional[str]) -> bool:
    """True se o texto é a recusa padronizada."""
    return bool(texto) and _MARCA_RECUSA in texto


@dataclass(frozen=True)
class DocRecuperado:
    """Documento devolvido pela busca, com o score da busca (RRF ou cosseno)."""
    id: str
    titulo: str
    conteudo: str
    categoria: str
    score: Optional[float] = None


@dataclass(frozen=True)
class Uso:
    """Tokens de uma chamada de geração (raciocínio já incluso na saída)."""
    tokens_entrada: int = 0
    tokens_saida: int = 0
    tokens_raciocinio: int = 0


@dataclass(frozen=True)
class Geracao:
    """Resultado de uma chamada ao modelo: texto OU erro tipado."""
    texto: Optional[str]
    uso: Optional[Uso] = None
    finish_reason: Optional[str] = None
    erro: Optional[str] = None


@dataclass
class Consulta:
    """
    Tudo o que aconteceu em uma consulta, do início ao fim.

    resposta é None apenas quando houve erro técnico (ver `erro`).
    latencias_ms: etapas executadas (embedding, busca, geracao) + total.
    guardrails e versoes: preenchidos nas próximas fases do plano.
    """
    pergunta: str
    resposta: Optional[str] = None
    docs: list[DocRecuperado] = field(default_factory=list)
    contexto: str = ""
    recusou: bool = False
    motivo_recusa: Optional[str] = None
    erro: Optional[str] = None
    uso: Optional[Uso] = None
    latencias_ms: dict[str, float] = field(default_factory=dict)
    guardrails: dict = field(default_factory=dict)
    versoes: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Sem falha técnica (recusa conta como ok: é o comportamento esperado)."""
        return self.erro is None
