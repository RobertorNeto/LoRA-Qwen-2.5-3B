# ===== Célula 20: Métricas (acurácia, citação, over/under-search, formato, custo) =====
# Projeto Final RNAP — Etapa 5: Avaliação
# Definições usadas no artigo:
#   acuracia          — % de respostas com E[nota] >= LIMIAR_ACERTO
#   under_search      — % das perguntas que PRECISAM de busca (precisa_buscar, multi_hop) respondidas sem buscar
#   under_search_estrito — idem, mas sem contar quando o modelo TENTOU buscar escrevendo a chamada como texto
#                          (separa "decidiu não buscar" de "decidiu buscar, mas errou o formato")
#   over_search       — % das perguntas que NÃO precisam de busca (nao_precisa) em que o modelo buscou
#   buscas_redundantes— média de buscas quase iguais a uma anterior na mesma trajetória (Jaccard >= 0,8)
#   busca_evitavel    — (estilo HiPRAG) % das perguntas em que o modelo buscou, mas o E0 já acertava sem buscar
#   evidencia_recup.  — % das perguntas com evidência em que algum trecho de evidência veio nas buscas
#   citacao_correta   — % das respostas (com evidência) que citam pelo menos um artigo de evidência
#   formato_ok        — % que terminou chamando responder corretamente

import numpy as np

def _jaccard(a, b):
    a, b = set(tokenizar(a)), set(tokenizar(b))
    return len(a & b) / len(a | b) if a | b else 1.0

def _n_redundantes(t):
    consultas = [p['args'].get('consulta', '') for p in t['passos'] if p['ferramenta'] == 'buscar_documentos' and p.get('args')]
    return sum(any(_jaccard(c, consultas[j]) >= 0.8 for j in range(i)) for i, c in enumerate(consultas))

def _cits(t):
    out = set()
    for c in t.get('citacoes') or []:
        if isinstance(c, dict) and c.get('artigo') is not None:
            try: out.add((str(c.get('doc_id', '')).strip(), int(str(c['artigo']).strip().rstrip('ºo.'))))
            except Exception: pass
        elif isinstance(c, str):
            m = re.search(r'([a-z_]+)\D*?(\d+)', c)
            if m: out.add((m.group(1), int(m.group(2))))
    return out

BUSCA_NO_TEXTO_RE = re.compile(r'buscar[_ ]documentos|ler[_ ]trecho|^\s*(buscar|pesquisar|consultar)\b', re.IGNORECASE)

def enriquecer(t: dict, e0_correta: dict | None = None) -> dict:
    q = POR_QID[t['id']]
    evid_art = {(e['doc_id'], e['artigo']) for e in q['evidencias']}
    evid_chunks = {e['chunk_id'] for e in q['evidencias']}
    recuperados = {cid for p in t['passos'] for cid in p.get('chunk_ids', [])}
    buscou = t['n_buscas'] > 0
    precisa = q['tipo'] in ('precisa_buscar', 'multi_hop')
    return {**t,
            'buscou': buscou,
            'under_search': precisa and not buscou,
            'under_search_estrito': precisa and not buscou and not (t.get('formato') == 'chamada_no_texto'
                                                                    and bool(BUSCA_NO_TEXTO_RE.search(t.get('resposta', '')))),
            'over_search': q['tipo'] == 'nao_precisa' and buscou,
            'buscas_redundantes': _n_redundantes(t),
            'busca_evitavel': (buscou and e0_correta.get(t['id'], False)) if e0_correta is not None else None,
            'evidencia_recuperada': bool(evid_chunks & recuperados) if evid_chunks else None,
            'citacao_correta': bool(_cits(t) & evid_art) if evid_art else None,
            'formato_ok': t.get('formato') == 'ferramenta'}

def _media(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float('nan')

def resumo(trajs: list[dict], nome: str, e0_correta: dict | None = None) -> dict:
    ts = [enriquecer(t, e0_correta) for t in trajs]
    precisa = [t for t in ts if t['tipo'] in ('precisa_buscar', 'multi_hop')]
    nao = [t for t in ts if t['tipo'] == 'nao_precisa']
    lat = [t['latencia_s'] for t in ts]
    return {'config': nome, 'n': len(ts),
            'acuracia': _media([t['correta'] for t in ts]),
            'nota_media': _media([t['nota_esperada'] for t in ts]),
            'under_search': _media([t['under_search'] for t in precisa]),
            'under_search_estrito': _media([t['under_search_estrito'] for t in precisa]),
            'over_search': _media([t['over_search'] for t in nao]),
            'buscas_por_pergunta': _media([t['n_buscas'] for t in ts]),
            'buscas_redundantes': _media([t['buscas_redundantes'] for t in ts]),
            'busca_evitavel': _media([t['busca_evitavel'] for t in precisa]) if e0_correta is not None else float('nan'),
            'evidencia_recuperada': _media([t['evidencia_recuperada'] for t in precisa]),
            'citacao_correta': _media([t['citacao_correta'] for t in precisa]),
            'formato_ok': _media([t['formato_ok'] for t in ts]),
            'formato_texto_livre': _media([t.get('formato') == 'texto_livre' for t in ts]),
            'formato_chamada_no_texto': _media([t.get('formato') == 'chamada_no_texto' for t in ts]),
            'formato_json_no_texto': _media([t.get('formato') == 'json_no_texto' for t in ts]),
            'latencia_p50_s': float(np.percentile(lat, 50)), 'latencia_p95_s': float(np.percentile(lat, 95)),
            'tokens_por_pergunta': _media([t['tokens_entrada'] + t['tokens_saida'] for t in ts])}

def resumo_por_tipo(trajs: list[dict], nome: str) -> pd.DataFrame:
    linhas = []
    for tipo in ['precisa_buscar', 'multi_hop', 'nao_precisa', 'fora_do_corpus']:
        ts = [enriquecer(t) for t in trajs if t['tipo'] == tipo]
        if ts:
            linhas.append({'config': nome, 'tipo': tipo, 'n': len(ts), 'acuracia': _media([t['correta'] for t in ts]),
                           'pct_buscou': _media([t['buscou'] for t in ts]), 'buscas_media': _media([t['n_buscas'] for t in ts]),
                           'formato_ok': _media([t['formato_ok'] for t in ts])})
    return pd.DataFrame(linhas)

# Custo de API (US$ por 1 milhão de tokens): preencha com os preços atuais da página de preços da OpenAI.
PRECO_POR_MILHAO = {'professor': {'entrada': None, 'saida': None}}
def custo_usd(trajs, config='professor'):
    p = PRECO_POR_MILHAO.get(config)
    if not p or p['entrada'] is None: return float('nan')
    return sum(t['tokens_entrada'] * p['entrada'] + t['tokens_saida'] * p['saida'] for t in trajs) / 1e6

# --- aplicação no piloto do E2 (Etapa 4) ---
piloto = julgar_execucao(carregar_jsonl(RESULT_DIR / 'piloto_E2.jsonl'))
display(pd.DataFrame([resumo(piloto, 'E2 (piloto)')]).round(3).T)
display(resumo_por_tipo(piloto, 'E2 (piloto)').round(3))
