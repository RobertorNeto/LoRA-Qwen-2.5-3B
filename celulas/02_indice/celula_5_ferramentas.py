# ===== Célula 5: Ferramentas de busca do agente =====
# Projeto Final RNAP — Etapa 2: Índice híbrido
# buscar_documentos: busca híbrida (BM25 + densa) com fusão RRF (Reciprocal Rank Fusion).
# ler_trecho: abre um artigo inteiro (todas as partes) de um documento, para seguir referências cruzadas.
# Estas são as funções que o agente vai chamar como ferramentas na Etapa 3.

def rrf(*rankings: list[tuple[str, float]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fusão por posição: score = soma de 1/(k + posição) em cada ranking. Não depende da escala dos scores."""
    acc = {}
    for ranking in rankings:
        for pos, (cid, _) in enumerate(ranking, start=1):
            acc[cid] = acc.get(cid, 0.0) + 1.0 / (k + pos)
    return sorted(acc.items(), key=lambda x: -x[1])

def _formatar(cid: str, score: float) -> dict:
    c = por_id[cid]
    return {'chunk_id': cid, 'doc_id': c['doc_id'], 'documento': c['titulo'], 'parte': c['parte'],
            'artigo': c['artigo'], 'texto': c['texto'], 'score': round(score, 4)}

def buscar_documentos(consulta: str, k: int = 5, modo: str = 'hibrido', nivel: str | None = None) -> list[dict]:
    """modo: 'hibrido' (padrão), 'bm25' ou 'densa' — os dois últimos servem para comparação."""
    esparsa = busca_bm25(consulta)
    if nivel:
        esparsa = [(cid, s) for cid, s in esparsa if por_id[cid]['nivel'] == nivel]
    if modo == 'bm25':
        ranking = esparsa
    elif modo == 'densa':
        ranking = busca_densa(consulta, nivel=nivel)
    else:
        ranking = rrf(esparsa, busca_densa(consulta, nivel=nivel))
    return [_formatar(cid, s) for cid, s in ranking[:k]]

def ler_trecho(doc_id: str, artigo: int, parte: str | None = None) -> list[dict]:
    """Devolve o artigo completo. No Estatuto/Regimento o mesmo número existe nas duas partes:
    sem `parte`, devolve as duas, identificadas."""
    sel = [c for c in chunks if c['doc_id'] == doc_id and c['artigo'] == artigo and (parte is None or c['parte'] == parte)]
    grupos = {}
    for c in sorted(sel, key=lambda c: c['sub']):
        g = grupos.setdefault(c['parte'], {'doc_id': doc_id, 'documento': c['titulo'], 'parte': c['parte'],
                                           'artigo': artigo, 'partes_texto': []})
        g['partes_texto'].append(c['texto'])
    # partes de um artigo longo repetem 1 unidade (sobreposição): remove a linha repetida ao juntar
    out = []
    for g in grupos.values():
        linhas = []
        for t in g.pop('partes_texto'):
            for ln in t.splitlines():
                if not linhas or ln != linhas[-1]:
                    linhas.append(ln)
        out.append({**g, 'texto': '\n'.join(linhas)})
    return out

for r in buscar_documentos('Quantos semestres posso trancar a matrícula?', k=3):
    print(f"{r['score']:.4f}  {r['documento']} — Art. {r['artigo']}\n        {r['texto'][:120]}")
