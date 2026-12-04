# ===== Célula 7: 7. Conferência =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

import pandas as pd, random

df = pd.DataFrame([{'doc': k, **{c: v[c] for c in ['paginas', 'artigos', 'chunks', 'paginas_sem_texto']},
                    'lacunas': sum(len(x) for x in v['lacunas_artigos'].values())} for k, v in stats_docs.items()])
display(df.sort_values('chunks', ascending=False).reset_index(drop=True))

# 5 chunks aleatórios para ler à mão (mude a seed para ver outros)
for c in random.Random(0).sample(todos_chunks, k=min(5, len(todos_chunks))):
    print(f'\n--- {c.chunk_id} | pág. {c.pagina_inicio} | {c.n_chars} chars ---')
    print(c.texto_indexado[:800])
