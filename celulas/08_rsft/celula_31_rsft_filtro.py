# ===== Célula 31: E5 (RSFT) — recompensa de processo e seleção =====
# Projeto Final RNAP — Etapa 8: RSFT
# Mesma recompensa de processo do filtro da célula 27 (acerto + decisão de busca certa + formato),
# agora aplicada às tentativas do PRÓPRIO E4. Ficam no máximo MAX_POR_PERGUNTA tentativas aprovadas e
# diferentes por pergunta, para as perguntas fáceis (que ele acerta sempre) não dominarem o treino.
# Julga ~2.800 respostas com o GPT (com cache): ~10-20 min.

MAX_BUSCAS, MAX_POR_PERGUNTA = 3, 2
SFT_DIR = PROJ / 'modelos'

def motivo_rejeicao(t):
    e = enriquecer(t)
    if t.get('formato') != 'ferramenta':     return 'formato'
    if not t['correta']:                     return 'resposta incorreta'
    if e['under_search']:                    return 'under-search'
    if e['over_search']:                     return 'over-search'
    if e['buscas_redundantes'] > 0:          return 'busca redundante'
    if t['n_buscas'] > MAX_BUSCAS:           return 'buscas demais'
    return None

def para_sft(t):
    msgs = []
    for m in t['mensagens']:
        m = dict(m)
        if m.get('tool_calls'):
            m['tool_calls'] = [{'type': 'function', 'function': {'name': tc['function']['name'],
                                'arguments': json.loads(tc['function']['arguments'] or '{}')}} for tc in m['tool_calls']]
        msgs.append(m)
    return {'id': t['id'], 'tipo': t['tipo'], 'messages': msgs}

amostras = julgar_execucao(AMOSTRAS_RSFT)
print('Motivos:', dict(Counter(motivo_rejeicao(t) or 'aprovada' for t in amostras)))

# pass@1 (acerto médio por tentativa) e pass@K (acertou em pelo menos uma das K) — mostra o potencial do RSFT
por_q = {}
for t in amostras:
    por_q.setdefault(t['id'], []).append(t)
linhas = []
for tipo in ['precisa_buscar', 'multi_hop', 'nao_precisa', 'fora_do_corpus']:
    gs = [g for g in por_q.values() if g[0]['tipo'] == tipo]
    linhas.append({'tipo': tipo, 'perguntas': len(gs),
                   'pass@1': np.mean([np.mean([t['correta'] for t in g]) for g in gs]),
                   f'pass@{K_AMOSTRAS}': np.mean([any(t['correta'] for t in g) for g in gs])})
display(pd.DataFrame(linhas).round(3))

rng_r = random.Random(SEED)
selecionadas = []
for qid, g in por_q.items():
    ok, vistas = [t for t in g if motivo_rejeicao(t) is None], set()
    rng_r.shuffle(ok)
    for t in ok:
        chave = _norm(t['resposta'])
        if chave not in vistas:
            vistas.add(chave); selecionadas.append(t)
        if len(vistas) >= MAX_POR_PERGUNTA:
            break

with (SFT_DIR / 'dados_sft_rsft.jsonl').open('w', encoding='utf-8') as fp:
    for t in selecionadas:
        fp.write(json.dumps(para_sft(t), ensure_ascii=False) + '\n')
print(f'RSFT: {len(selecionadas)} trajetórias de {len({t["id"] for t in selecionadas})} perguntas | '
      f'por tipo: {dict(Counter(t["tipo"] for t in selecionadas))}')
