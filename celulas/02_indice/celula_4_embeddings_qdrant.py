# ===== Célula 4: Índice denso (BGE-M3) no Qdrant =====
# Projeto Final RNAP — Etapa 2: Índice híbrido
# Gera os embeddings uma vez e salva no Drive; nas próximas sessões só carrega.
# O cache é invalidado sozinho se os chunks ou o modelo mudarem (hash).
# O Qdrant roda em memória (rápido e sem problemas de arquivo no Drive) e é recriado a partir do cache.

import hashlib
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue

device = 'cuda' if torch.cuda.is_available() else 'cpu'
embedder = SentenceTransformer(EMB_MODEL, device=device)
print('Embeddings em:', device)

textos = [c['texto_indexado'] for c in chunks]
assinatura = hashlib.sha256((EMB_MODEL + '\n'.join(textos)).encode()).hexdigest()[:16]
cache_emb, cache_meta = IDX_DIR / 'embeddings.npy', IDX_DIR / 'embeddings_meta.json'

if cache_emb.exists() and cache_meta.exists() and json.loads(cache_meta.read_text())['assinatura'] == assinatura:
    E = np.load(cache_emb)
    print(f'Embeddings carregados do cache: {E.shape}')
else:
    E = embedder.encode(textos, batch_size=16, normalize_embeddings=True, show_progress_bar=True,
                        convert_to_numpy=True).astype('float32')
    np.save(cache_emb, E)
    cache_meta.write_text(json.dumps({'assinatura': assinatura, 'modelo': EMB_MODEL, 'n': len(textos),
                                      'dim': int(E.shape[1])}, indent=2))
    print(f'Embeddings gerados e salvos: {E.shape}')

qdrant = QdrantClient(':memory:')
COLECAO = 'normas_unb'
qdrant.create_collection(COLECAO, vectors_config=VectorParams(size=E.shape[1], distance=Distance.COSINE))
payload_campos = ['chunk_id', 'doc_id', 'titulo', 'tema', 'nivel', 'parte', 'capitulo', 'artigo', 'sub', 'pagina_inicio']
qdrant.upsert(COLECAO, points=[PointStruct(id=i, vector=E[i].tolist(), payload={k: c[k] for k in payload_campos})
                               for i, c in enumerate(chunks)])
print('Pontos no Qdrant:', qdrant.count(COLECAO).count)

def busca_densa(consulta: str, n: int = CANDIDATOS, nivel: str | None = None) -> list[tuple[str, float]]:
    q = embedder.encode([consulta], normalize_embeddings=True, convert_to_numpy=True)[0].tolist()
    filtro = Filter(must=[FieldCondition(key='nivel', match=MatchValue(value=nivel))]) if nivel else None
    res = qdrant.query_points(COLECAO, query=q, limit=n, query_filter=filtro).points
    return [(r.payload['chunk_id'], float(r.score)) for r in res]

print(busca_densa('trancamento de matrícula', 3))
