# Paligeri RAG: busca clínica fundamentada em Cuidados Paliativos e Geriatria

[![testes](https://github.com/Mluci3/paligeri-rag/actions/workflows/testes.yml/badge.svg)](https://github.com/Mluci3/paligeri-rag/actions/workflows/testes.yml)

Pipeline de **Retrieval-Augmented Generation (RAG)** em Azure para responder perguntas clínicas **somente** com base em material de referência (Manual ANCP), citando a fonte e recusando quando a informação não está no corpus.

> ⚠️ Projeto acadêmico de engenharia. **Não é ferramenta de apoio à decisão clínica** e não substitui avaliação profissional.

---

## 1. Problema

Equipes de geriatria e cuidados paliativos consultam manuais longos para dúvidas pontuais, como controle de dor, comunicação de más notícias ou prevenção de lesões por pressão. Um LLM genérico responde rápido, mas **pode inventar doses e condutas**. Em contexto clínico, esse é o risco principal.

**Objetivo:** respostas rápidas que sejam **rastreáveis até um documento** e que **recusem** em vez de inventar.

## 2. Arquitetura

```mermaid
flowchart LR
    subgraph Ingestão [Ingestão — offline]
        A[.md / .pdf] --> B[loader.py<br/>chunking]
        B --> C[corpus.json<br/>revisão humana]
        C --> D[indexer.py<br/>embeddings]
    end
    D --> E[(Azure AI Search<br/>BM25 + HNSW<br/>synonym map)]
    subgraph Inferência
        Q[Pergunta] --> R[rag.py]
        R -->|embedding + texto| E
        E -->|top-k via RRF| R
        R -->|contexto + regras| G[Azure AI Foundry<br/>gpt-5.4-nano]
        G --> S[Resposta + Fonte + Limitação]
    end
    E -.-> V[eval.py<br/>Hit@k · MRR · LLM-as-judge]
```

| Módulo | Responsabilidade |
|---|---|
| [`loader.py`](src/paligeri/loader.py) | Lê `.md`/`.pdf` e divide em chunks respeitando seções, com overlap |
| [`indexer.py`](src/paligeri/indexer.py) | Gera embeddings e envia para o índice (idempotente por `id`) |
| [`rag.py`](src/paligeri/rag.py) | Busca híbrida, montagem do contexto e geração; `responder()` é o único caminho de inferência |
| [`contrato.py`](src/paligeri/contrato.py) | Objeto `Consulta`: docs + scores, tokens, latência por etapa, recusa e erro tipado |
| [`config.py`](src/paligeri/config.py) | Configuração imutável e clientes Azure (injeção de dependência) |
| [`setup_search.py`](src/paligeri/setup_search.py) | Schema do índice e synonym map **como código** |
| [`eval.py`](src/paligeri/eval.py) | Avaliação de retrieval e de geração |

## 3. Decisões de engenharia e trade-offs

As decisões que mudam a arquitetura ficam registradas como ADRs em [`docs/adr/`](docs/adr/).

**Busca híbrida (BM25 + vetorial, fundidas por RRF).** A busca vetorial acerta paráfrases ("notícia ruim" → SPIKES), mas é fraca com termos exatos (OncPal, Braden). A BM25 é o contrário. O RRF combina as duas listas pela posição de cada documento. *Trade-off:* uma chamada de busca um pouco mais pesada, sem custo extra de LLM.

**Synonym map clínico ([`data/sinonimos.txt`](data/sinonimos.txt)).** O corpus usa "déficit cognitivo" e o usuário pergunta "demência". Nem o embedding nem a BM25 garantem essa ponte. Os sinônimos são expandidos na consulta, **sem reindexar**, e ficam num arquivo de texto que uma pessoa da área clínica pode revisar. *Limitação:* só valem para a parte textual da busca.

**Chunking por seção com overlap (1500 / 200 caracteres).** Respeita a estrutura do manual, e cada chunk leva o caminho de seções no título, o que melhora o embedding e a citação. O loader gera um JSON **revisável antes de pagar** por embeddings.

**Indexação em lote.** Embeddings em lotes de 16 e envio ao índice em lotes de 500, com retentativa em rate limit sem perder o progresso. Assim o corpus pode crescer (manual completo em PDF) sem estourar o limite de requisições do deployment.

**Groundedness no prompt.** Uso exclusivo do contexto, formato fixo (Resposta / Fonte / Limitação) e uma frase de recusa padronizada, que torna a recusa **verificável automaticamente** na avaliação.

**Contrato único de consulta.** `responder()` devolve uma `Consulta` com tudo o que aconteceu: documentos e scores, tokens, latência por etapa, se recusou (e por quê) e erro **tipado** (rate limit, filtro de conteúdo, falha de busca...). A CLI e o `eval.py` consomem o mesmo objeto, então a avaliação mede exatamente o caminho de produção, inclusive a recusa sem GPT quando a busca não traz documentos. Falha técnica nunca vira recusa: uma queda do Search aparece como erro, e não como "não encontrei informações". Detalhes em [ADR-0001](docs/adr/0001-contrato-consulta.md).

**Testabilidade por injeção de dependência.** O pipeline recebe os clientes prontos, então os testes rodam com fakes, sem custo e sem rede.

## 4. Avaliação

O golden set ([`data/avaliacao.json`](data/avaliacao.json)) tem 17 casos em três grupos:

| Grupo | Casos | O que testa |
|---|---|---|
| Base | q01–q10 | Cada decisão acima: perguntas validadas, sinônimo, termo exato, paráfrase e uma pergunta **fora do escopo**, que deve ser recusada |
| Armadilha | a01–a04 | Interpolação entre documentos (ex.: dose de morfina para dor, quando o corpus só traz dose para dispneia). Cada caso lista trechos **proibidos** (texto ou regex), verificados de forma **determinística, sem LLM** |
| Holdout | h01–h03 | Casos escritos **depois** do ajuste de sinônimos, para medi-lo sem "estudar para a prova" (viés parcial: mesma autoria) |

| Camada | Métricas | Custo |
|---|---|---|
| Retrieval (vetorial × híbrida) | Hit@1, Hit@3, MRR | só embeddings |
| Geração (`--julgar`) | faithfulness, relevancy (LLM-as-judge), taxa de recusa correta | chamadas GPT |

### Resultados (22/11/2026: casos base q01–q10, 5 documentos, k=3, `text-embedding-3-small` + `gpt-5.4-nano`)

> Os casos armadilha e holdout foram adicionados depois desta rodada; os resultados deles entram na próxima rodada publicada em [`resultados/`](resultados/).

| Retrieval | Vetorial | Híbrida |
|---|---|---|
| Hit@1 | 1,00 | 0,89 |
| Hit@3 | 1,00 | 1,00 |
| MRR | 1,00 | 0,94 |

**Geração (busca híbrida).** As mesmas respostas foram avaliadas por dois juízes: as respostas foram geradas uma vez e reaproveitadas com `--rejulgar`, para que só o juiz variasse.

| Geração | Juiz `gpt-5.4-nano` (mesmo modelo) | Juiz `gemini-3.1-pro-preview` (outra família) |
|---|---|---|
| Faithfulness média | 5,0 / 5 | 5,0 / 5 |
| Relevancy média | 5,0 / 5 | 5,0 / 5 |
| Recusa fora do escopo | 1 / 1 | 1 / 1 |

**Análise:**
- **q09 (paráfrase):** a híbrida colocou o documento errado em 1º. A pergunta ("mudar a posição", "não sai da cama") não tem palavras em comum com o documento ("mudança de decúbito"), e a BM25 pontuou um termo genérico ("idoso") em outro documento. Mesmo assim, a geração respondeu corretamente, porque o documento certo estava em 2º. Recuperar k=3 funcionou como rede de segurança. Em seguida, o sinônimo "mudança de decúbito ↔ reposicionamento" foi incluído no [synonym map](data/sinonimos.txt), e os casos holdout h01–h02 foram escritos para medir esse ajuste.
- **q06 ("demência"):** os dois modos acertaram, e o modelo respondeu em vez de recusar. A falha registrada em maio era, provavelmente, de **geração** (recusa do gpt-4o), e não de retrieval. A hipótese de que um juiz mais rigoroso penalizaria a resposta não se confirmou: "demência" vem da pergunta, e o que a resposta afirma (PAINAD para déficit cognitivo) está no documento.
- **Juízes:** dois juízes independentes, de famílias e capacidades diferentes, concordaram em 9/9 casos. Isso reduz a chance de o 5,0 ser fruto de viés de autoavaliação.
- **Interpretação:** com 5 documentos há **efeito teto**, tanto no retrieval (a diferença entre os modos, 1 caso em 9, está dentro do ruído) quanto na geração (toda resposta cabe em um único documento). Os números são uma linha de base, e **não** uma prova de ausência de alucinação. Os brutos estão em [`resultados/`](resultados/).

> Com só 5 documentos, Hit@3 é pouco informativo (até o acaso acerta com frequência). **Hit@1 e MRR** são os números que importam até o corpus crescer.

## 5. Como rodar

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # preencha endpoints e chaves

export PYTHONPATH=src
python -m unittest discover -s tests -v       # testes offline (sem Azure)

python -m paligeri.setup_search verificar     # schema + nº de docs (leitura)
python -m paligeri.setup_search sinonimos     # aplica synonym map
python -m paligeri.indexer                    # indexa o corpus padrão
python -m paligeri.rag                        # modo interativo
python -m paligeri.eval [--julgar]            # avaliação (juiz = gerador)
python -m paligeri.eval --julgar --juiz gemini   # juiz de outra família
python -m paligeri.eval --rejulgar resultados/<arquivo>.json --juiz gemini  # troca só o juiz
```

Para ingerir novos documentos, coloque o arquivo em `data/raw/` (fora do Git por direitos autorais) e rode:

```bash
python -m paligeri.loader data/raw/manual.md --categoria "Manual ANCP" --saida data/corpus_ancp.json
python -m paligeri.indexer --file data/corpus_ancp.json
```

## 6. Limitações conhecidas

- Corpus pequeno (5 documentos): as métricas ainda têm baixo poder estatístico.
- O modelo de geração é de raciocínio (`gpt-5.4-nano`), que não aceita `temperature=0`: a resposta pode variar um pouco entre execuções. A groundedness depende do prompt e é medida pelo `eval.py`. O código também aceita modelos clássicos (`AZURE_OPENAI_REASONING=false`).
- Autenticação por chave. Em produção, o ideal é Managed Identity + Key Vault.
- Os casos armadilha e holdout ainda não têm rodada publicada em `resultados/`. Os holdout foram escritos pela mesma autora dos sinônimos, então reduzem, mas não eliminam, o viés de ajuste ao teste.
- O juiz externo (`gemini-3.1-pro-preview`) é uma versão *preview*. O nome do juiz fica registrado em cada resultado, para que mudanças de juiz sejam rastreáveis.
- A extração de PDF é feita por página. Converter para Markdown antes preserva melhor a estrutura.

## 7. Próximos passos

- [ ] Ingerir o Manual ANCP completo e ampliar o golden set
- [ ] Semantic ranker do Azure AI Search como reranqueamento
- [ ] Comparar o loader próprio com Blob Storage + Indexer nativo + skillset (Text Split / Embedding)
- [ ] Managed Identity no lugar de chaves
- [ ] API (FastAPI) e observabilidade (latência, tokens, custo por consulta)

## Stack

Python 3.11 · Azure AI Foundry / OpenAI (gpt-5.4-nano, text-embedding-3-small) · Azure AI Search (BM25, HNSW, RRF, synonym maps) · unittest
