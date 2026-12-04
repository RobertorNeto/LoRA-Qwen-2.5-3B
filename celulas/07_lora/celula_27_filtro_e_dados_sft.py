# ===== Célula 27: Filtro de trajetórias (a contribuição do trabalho) e dados de treino =====
# Projeto Final RNAP — Etapa 7: LoRA
# Versão supervisionada da recompensa de processo do HiPRAG: em vez de RL, só entram no treino as trajetórias
# que (1) acertam a resposta e (2) tomam as decisões de busca certas:
#   - precisa_buscar / multi_hop → buscou (sem under-search)
#   - nao_precisa                → NÃO buscou (sem over-search)
#   - fora_do_corpus             → reconheceu que não há a informação
#   - formato correto (terminou com responder), sem buscas redundantes e no máximo MAX_BUSCAS buscas
# Ablação: um segundo conjunto SEM o filtro de acerto/eficiência (só formato válido), sorteado com o MESMO tamanho,
# para isolar o efeito do filtro do efeito de "imitar o modelo grande".

MAX_BUSCAS = 3
SFT_DIR = PROJ / 'modelos'
SFT_DIR.mkdir(exist_ok=True)

trajs_prof = julgar_execucao(TRAJ_PROF['prof_treino_t0'] + TRAJ_PROF['prof_treino_t07'])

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
    """Converte a trajetória para o formato de treino: argumentos das ferramentas como objeto (o template do Qwen exige)."""
    msgs = []
    for m in t['mensagens']:
        m = dict(m)
        if m.get('tool_calls'):
            m['tool_calls'] = [{'type': 'function', 'function': {'name': tc['function']['name'],
                                'arguments': json.loads(tc['function']['arguments'] or '{}')}} for tc in m['tool_calls']]
        msgs.append(m)
    return {'id': t['id'], 'tipo': t['tipo'], 'messages': msgs}

motivos = Counter(motivo_rejeicao(t) or 'aprovada' for t in trajs_prof)
print('Trajetórias do professor:', len(trajs_prof)); print('  ', dict(motivos))

validas = [t for t in trajs_prof if t.get('formato') == 'ferramenta']
filtradas = [t for t in validas if motivo_rejeicao(t) is None]
sem_filtro = random.Random(SEED).sample(validas, min(len(filtradas), len(validas)))

for nome, conj in [('filtrado', filtradas), ('sem_filtro', sem_filtro)]:
    with (SFT_DIR / f'dados_sft_{nome}.jsonl').open('w', encoding='utf-8') as fp:
        for t in conj:
            fp.write(json.dumps(para_sft(t), ensure_ascii=False) + '\n')
    print(f'{nome:10s}: {len(conj)} exemplos | por tipo: {dict(Counter(t["tipo"] for t in conj))} | '
          f'buscas médias: {np.mean([t["n_buscas"] for t in conj]):.2f} | acerto: {np.mean([t["correta"] for t in conj]):.0%}')
