# ===== Célula 2: Configuração e carga dos chunks =====
# Projeto Final RNAP — Etapa 2: Índice híbrido

import json
from pathlib import Path

PROJ    = Path('/content/drive/MyDrive/ProjetoFinalRNAP_UnB2026')
CHUNKS  = PROJ / 'processado' / 'chunks.jsonl'
IDX_DIR = PROJ / 'indice'          # cache dos embeddings
IDX_DIR.mkdir(parents=True, exist_ok=True)

EMB_MODEL = 'BAAI/bge-m3'          # embeddings multilíngues (1024 dim), bom em português
RRF_K     = 60                     # constante da fusão RRF (valor padrão da literatura)
CANDIDATOS = 30                    # quantos resultados cada busca (BM25 e densa) traz antes da fusão

chunks = [json.loads(l) for l in CHUNKS.read_text(encoding='utf-8').splitlines() if l.strip()]
por_id = {c['chunk_id']: c for c in chunks}
print(f'{len(chunks)} chunks de {len({c["doc_id"] for c in chunks})} documentos')
