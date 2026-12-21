# ADR-0001: Contrato único de consulta (`Consulta`)

- **Status:** aceito
- **Data:** 21/12/2026
- **Código:** [`contrato.py`](../../src/paligeri/contrato.py), [`rag.py`](../../src/paligeri/rag.py), [`eval.py`](../../src/paligeri/eval.py)

## Contexto

`RAGPipeline.responder()` devolvia só `Optional[str]`. Tudo o que acontecia no meio da consulta se perdia: documentos recuperados e seus scores, tokens, latência, motivo da recusa e tipo do erro.

Isso causava três problemas concretos:

1. **O eval media outro caminho.** Para ter acesso ao contexto, `avaliar_geracao()` remontava o pipeline por conta própria (recuperar → montar contexto → gerar). Os dois caminhos já divergiam: sem documentos, a produção recusava sem chamar o GPT, enquanto o eval chamava o GPT com contexto vazio.
2. **Erro virava recusa.** Quando a busca falhava, `buscar()` devolvia `[]`, e o pipeline recusava com "Não encontrei informações suficientes". Uma queda do Azure AI Search se passava pelo comportamento correto de recusa. Na geração, rate limit, filtro de conteúdo e resposta vazia viravam o mesmo `None`.
3. **Não havia onde encaixar o que vem a seguir.** Observabilidade, guardrails, versionamento dos resultados e uma API precisam dessas informações. Sem um objeto comum, cada um criaria sua própria versão do fluxo.

Além disso, a frase de recusa estava escrita em três lugares (prompt, pipeline e eval), que podiam sair de sincronia.

## Decisão

`responder()` passa a ser o **único caminho de inferência** e devolve uma `Consulta`, definida em `contrato.py`, um módulo sem dependência de Azure:

| Campo | Conteúdo |
|---|---|
| `resposta` | texto, ou `None` apenas quando houve erro técnico |
| `docs` | `DocRecuperado` (id, título, conteúdo, categoria, **score**) |
| `contexto` | o texto exato enviado ao modelo |
| `recusou`, `motivo_recusa` | `sem_docs` (o GPT nem é chamado) ou `modelo` |
| `erro` | `embedding`, `busca`, `rate_limit`, `conexao`, `filtro_conteudo`, `resposta_vazia` ou `api` |
| `uso` | tokens de entrada, saída e raciocínio |
| `latencias_ms` | por etapa (embedding, busca, geração) e total |
| `guardrails`, `versoes` | reservados para as próximas fases |

Regras que acompanham a decisão:

- **Recusa e erro são coisas diferentes.** Recusa é o comportamento esperado e conta como `ok`. Erro é falha técnica: não é julgado no eval e aparece separado no relatório.
- **`buscar()` devolve `None` em caso de falha** e `[]` quando não encontra nada.
- **`gerar_resposta()` devolve `Geracao`** (texto, uso, `finish_reason`, erro). O filtro de conteúdo é detectado tanto no prompt (HTTP 400 `content_filter`) quanto na saída (`finish_reason`).
- **O eval julga a própria `Consulta`.** O `--rejulgar` usa `responder(..., resposta_fixa=...)`, que troca só a etapa de geração. Busca, contexto e detecção de recusa seguem o mesmo caminho.
- **`FRASE_RECUSA` tem uma fonte só**, importada pelo prompt, pelo pipeline e pelo eval.

## Alternativas consideradas

- **Manter o retorno `str` e adicionar logs dentro do pipeline.** Rejeitada: o eval continuaria remontando o fluxo, e os logs seriam um terceiro caminho com as mesmas informações.
- **Devolver tupla ou dicionário.** Rejeitada: sem tipos nem nomes estáveis, cada consumidor reinterpretaria as chaves.
- **Sinalizar erro com exceções.** Rejeitada para o pipeline: o eval precisa registrar a falha de cada caso e continuar, e a futura API precisa devolver o erro como dado. Exceções continuam existindo, só que dentro dos clientes, onde são traduzidas para o tipo do erro.
- **Pydantic.** Adiado: seria uma dependência a mais sem ganho agora. `dataclasses.asdict` já serializa a `Consulta`. A decisão será revista junto com a API.

## Consequências

**Positivas**
- O eval mede exatamente o que roda em produção.
- Uma falha técnica não se disfarça mais de recusa. Na primeira rodada após a mudança (21/12/2026), uma falha transitória da busca em q05 apareceu como `erro=busca`, e não como uma recusa julgada com contexto vazio.
- Cada resultado de eval passa a registrar tokens, latência e scores. Isso já revelou uma geração de 132 s (a mediana é ~3,4 s) e a faixa estreita dos scores RRF (~0,03), que vai orientar a escolha do limiar de score.
- Observabilidade, guardrails e API passam a consumir o mesmo objeto, sem refatoração adicional.

**Negativas e limites**
- Mudou a interface interna de `responder()`, `gerar_resposta()` e `buscar()`, com ajuste dos fakes nos testes. Os resultados antigos continuam legíveis pelo `--rejulgar`, que só lê `geracao[].resposta`.
- A escala do score depende do modo de busca (RRF na híbrida, cosseno na vetorial). Scores de modos diferentes não podem ser comparados.
- Os erros de embedding continuam sem tipo (`erro=embedding`), porque `gerar_embedding()` foi mantido como estava para preservar a retentativa em lote do indexer.
- `Consulta` é mutável porque é preenchida etapa a etapa. As partes imutáveis (`DocRecuperado`, `Uso`, `Geracao`) são `frozen`.
