# Buscar ou Não Buscar: LoRA para agentes de RAG eficientes em português

**Fine-tuning de um Qwen2.5-3B com LoRA para decidir *quando* buscar em um agente de RAG sobre as normas acadêmicas da UnB.**

Projeto final da disciplina *Redes Neurais e Aprendizado Profundo* (UnB, 2026/2) — Roberto Ribeiro Corrêa de Oliveira Neto.

> **Resultado principal:** o LoRA leva o agente de 3B de **56,4% para 83,3% de acurácia** (+26,9 pontos, IC 95% [21,1; 33,1], p < 0,001), elimina o *under-search* (44,5% → 0%) sem aumentar o *over-search*, e o modelo pequeno fica **mais eficiente que o próprio professor** (GPT) nas decisões de busca.

---

## O problema

Em um RAG **agêntico**, o próprio modelo decide a cada passo se busca, o que busca e quando responde. Isso gera dois erros de decisão, estudados no HiPRAG (ICLR 2026):

- **under-search** — responder de memória quando a resposta depende das normas (resposta inventada);
- **over-search** — buscar quando não precisa (custo e latência à toa).

Pergunta de pesquisa: *um modelo aberto pequeno, ajustado com LoRA em trajetórias filtradas por eficiência de busca, reduz esses erros em português, mantendo a acurácia e com menor custo que um modelo grande?*

## Arquitetura

```
PDFs das normas da UnB (19 documentos, 2 com OCR)
        │  extração, normalização, chunking por artigo
        ▼
578 chunks ──► BM25 (pt, stemming) ─┐
           └─► BGE-M3 + Qdrant ─────┴─► fusão RRF ─► buscar_documentos / ler_trecho
                                                          │
                     Qwen2.5-3B-Instruct no vLLM (tool calling) + adaptador LoRA
                     ferramentas: buscar_documentos · ler_trecho · calcular · responder
```

- **Corpus:** resoluções de graduação da UnB (trancamento, desligamento, IRA, estágios…), Estatuto e Regimento Geral, e uma resolução de pós-graduação como **distrator**.
- **Dataset:** 967 perguntas geradas por LLM e verificadas automaticamente, em 4 tipos — `precisa_buscar`, `multi_hop`, `nao_precisa` (mede over-search) e `fora_do_corpus` (mede alucinação). **Treino e teste separados por documento** (275 de teste, 692 de treino); 100 perguntas de teste revisadas manualmente (gold set).
- **Avaliação:** juiz LLM com **pontuação probabilística** (TrustJudge, ICLR 2026), validado contra rótulos humanos (**κ = 0,87**), métricas de decisão de busca, citação, formato, latência; McNemar e bootstrap pareado.

## Configurações comparadas

| ID | Configuração |
|---|---|
| E0 | Qwen2.5-3B sem recuperação |
| E1 | RAG clássico (sempre busca 5 trechos) |
| E2 | Agente Qwen2.5-3B, só prompting |
| E3 | Agente com modelo grande via API (teto / professor) |
| **E4** | **Agente Qwen2.5-3B + LoRA** em trajetórias do professor **filtradas** por acerto e eficiência de busca |
| E4′ | Ablação: LoRA em trajetórias **sem filtro**, mesmo tamanho |
| E5 | E4 + RSFT (*rejection sampling fine-tuning* nas próprias trajetórias) |

Todas as configurações agênticas usam **o mesmo prompt, as mesmas ferramentas e o mesmo retrieval**; muda só o modelo.

## Resultados (275 perguntas de teste)

| | E0 | E1 | E2 | E4′ | **E4** | E5 | E3 |
|---|---|---|---|---|---|---|---|
| Acurácia | 43,6% | 57,5% | 56,4% | 85,1% | **83,3%** | 83,3% | 93,1% |
| Under-search | 100% | 0% | 44,5% | 0% | **0%** | 0% | 0,6% |
| Over-search | 0% | 100% | 4,9% | 1,2% | **1,2%** | 1,2% | 11,1% |
| Buscas redundantes | — | — | 0% | 1,8% | **0%** | 0,4% | 7,6% |
| Evidência recuperada | — | 88,4% | 43,3% | 88,4% | **88,4%** | 87,8% | 87,2% |
| Citação correta | — | 28,7% | 9,1% | 76,2% | **76,8%** | 75,0% | 84,8% |
| Formato de tool calling | — | — | 0% | 100% | **100%** | 100% | 98,5% |
| Latência p50 (s) | 1,2 | 2,5 | 2,0 | 5,7 | 5,7 | 5,7 | 3,3 |

**Acurácia por tipo de pergunta**

| | E2 | E4 | E3 |
|---|---|---|---|
| precisa_buscar | 42,9% | 79,4% | 92,1% |
| multi_hop | 23,7% | 68,4% | 86,8% |
| nao_precisa | 81,5% | 92,6% | 100% |
| fora_do_corpus | 86,7% | **93,3%** | 86,7% |

## Principais achados

1. **RAG clássico e agente pequeno empatam (~57%) por motivos opostos:** o E1 busca sempre e falha em perguntas gerais (22% em `nao_precisa`); o E2 busca de menos (44,5% de under-search).
2. **O LoRA resolve a decisão de busca:** E4 vs E2, +26,9 pontos (McNemar 81 × 7, p < 0,001); under-search 44,5% → 0%; citações corretas 9% → 77%; formato de tool calling 0% → 100%.
3. **O aluno supera o professor em eficiência:** over-search 1,2% vs 11,1% do E3 (diferença significativa, IC [4,1; 16,7]) e zero buscas redundantes. No `fora_do_corpus`, o E4 erra menos que o E3.
4. **Ablação:** filtrar as trajetórias não muda a acurácia (E4 vs E4′, p = 0,46) — com um professor forte (87% das trajetórias já eram ótimas), o ganho vem da destilação; o filtro só elimina buscas redundantes.
5. **RSFT não fecha a distância restante** (E5 = E4, p = 1,0): as amostras vieram das mesmas perguntas já usadas no SFT. A distância até o E3 está na **interpretação** dos trechos (mesma evidência recuperada, ~88%), sobretudo em `multi_hop` — limite de capacidade do modelo de 3B.
6. **Juiz:** a nota esperada (TrustJudge) concorda mais com o humano que a nota discreta (93,5% vs 89,1% de concordância; κ 0,87 vs 0,78).

## Notebooks

Os notebooks são diários do projeto: cada seção começa com a pergunta que ela responde, explica as decisões antes do código e interpreta os resultados depois. Os links abaixo abrem no **nbviewer**, onde a navegação entre seções funciona (o visualizador de notebooks do GitHub não navega dentro do arquivo).

**01 · Ingestão do corpus** — [![Ver no nbviewer](https://img.shields.io/badge/ver%20no-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb) [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb)

- [0. Setup](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#0.-Setup)
- [1. O corpus](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#1.-O-corpus)
- [2. Extração e normalização](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#2.-Extra%C3%A7%C3%A3o-e-normaliza%C3%A7%C3%A3o)
- [3. Chunking por artigo](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#3.-Chunking-por-artigo)
- [4. Execução e conferência](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#4.-Execu%C3%A7%C3%A3o-e-confer%C3%AAncia)
- [5. Problemas encontrados nos PDFs](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/01_ingestao_corpus.ipynb#5.-Problemas-encontrados-nos-PDFs)

**02 · Índice, agente, dataset, avaliação e treino** — [![Ver no nbviewer](https://img.shields.io/badge/ver%20no-nbviewer-orange?logo=jupyter)](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb) [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb)

- [0. Visão geral](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#0.-Vis%C3%A3o-geral)
- [1. Índice híbrido](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#1.-%C3%8Dndice-h%C3%ADbrido)
- [2. O agente e os baselines sem agente](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#2.-O-agente-e-os-baselines-sem-agente)
- [3. Dataset de avaliação e de treino](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#3.-Dataset-de-avalia%C3%A7%C3%A3o-e-de-treino)
- [4. Como avaliar: juiz, métricas e estatística](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#4.-Como-avaliar:-juiz,-m%C3%A9tricas-e-estat%C3%ADstica)
- [5. Baselines no teste completo (E0–E3)](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#5.-Baselines-no-teste-completo-%28E0%E2%80%93E3%29)
- [6. LoRA: destilação com trajetórias filtradas (E4)](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#6.-LoRA:-destila%C3%A7%C3%A3o-com-trajet%C3%B3rias-filtradas-%28E4%29)
- [7. RSFT: o modelo aprendendo com os próprios acertos (E5)](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#7.-RSFT:-o-modelo-aprendendo-com-os-pr%C3%B3prios-acertos-%28E5%29)
- [8. Limitações e próximos passos](https://nbviewer.org/github/RobertorNeto/LoRA-Qwen-2.5-3B/blob/main/notebooks/02_rag_agente_dataset.ipynb#8.-Limita%C3%A7%C3%B5es-e-pr%C3%B3ximos-passos)

## Estrutura do repositório

```
celulas/                 código, uma célula de notebook por arquivo, na ordem de execução
  01_ingestao/           PDFs → texto limpo (OCR, normalização do SEI) → chunks por artigo
  02_indice/             BM25 + BGE-M3/Qdrant + fusão RRF, ferramentas de busca
  03_agente/             vLLM, ferramentas, loop do agente, baselines E0/E1
  04_dataset/            geração, filtragem, verificação, revisão manual, piloto
  05_avaliacao/          executor, juiz probabilístico, métricas, estatística, validação do juiz
  06_baselines/          E0–E3 no teste completo
  07_lora/               trajetórias do professor, filtro, treino LoRA, avaliação E4/E4′
  08_rsft/               E5 (RSFT)
notebooks/               01_ingestao_corpus e 02_rag_agente_dataset, com explicações por seção
resultados/              tabelas finais
```

## Como reproduzir

Ambiente: Google Colab com GPU **L4** (o treino LoRA leva ~65 min por adaptador). Dados no Google Drive em `MyDrive/ProjetoFinalRNAP_UnB2026/`.

1. Baixe os PDFs da página [Normativos da Graduação](https://saa.unb.br/legislacao-de-graduacao/) da UnB para a pasta do projeto no Drive e rode `celulas/01_ingestao` (o OCR usa `tesseract-ocr-por`).
2. Crie o secret `OPENAI_API_KEY` no Colab (professor, juiz e E3).
3. Rode as células na ordem numérica. Todas as etapas salvam no Drive e retomam de onde pararam se a sessão cair.

**Treino LoRA:** r = 16, α = 32, dropout 0,05, todas as projeções lineares (≈30 M parâmetros, 0,96%), lr 2e-4 com cosseno, 2 épocas, batch efetivo 16, bf16, *loss* apenas nos turnos do assistente.

## Referências (ICLR 2026)

- Wu et al. **HiPRAG: Hierarchical Process Rewards for Efficient Agentic Retrieval Augmented Generation.**
- Wang et al. **TrustJudge: Inconsistencies of LLM-as-a-Judge and How to Alleviate Them.**
- Whitehouse et al. **J1: Incentivizing Thinking in LLM-as-a-Judge via Reinforcement Learning.**

## Uso de IA

Partes do código foram escritas com assistência de IA (Claude); o processo está descrito no relatório de uso de IA entregue com o projeto.
