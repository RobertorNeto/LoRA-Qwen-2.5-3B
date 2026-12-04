# ===== Célula 17: Piloto do E2 (ponto de decisão) =====
# Projeto Final RNAP — Etapa 4: Dataset
# Roda o agente com o Qwen2.5-3B (só prompting) em 48 perguntas de teste (12 de cada tipo) e mede
# sinais brutos de over/under-search, sem juiz ainda:
#   - over-search:  % das perguntas "nao_precisa" em que o agente buscou
#   - under-search: % das perguntas que precisam de busca em que o agente NÃO buscou
# Se os dois sinais forem quase zero, o problema não aparece neste domínio e precisamos ajustar o dataset
# antes de treinar. Resultado salvo em resultados/piloto_E2.jsonl.

RESULT_DIR = PROJ / 'resultados'
RESULT_DIR.mkdir(exist_ok=True)
PILOTO = RESULT_DIR / 'piloto_E2.jsonl'
PILOTO_POR_TIPO = 12

perguntas = [json.loads(l) for l in FINAL.read_text(encoding='utf-8').splitlines() if l.strip()]
r = random.Random(SEED)
amostra = []
for tipo in ['precisa_buscar', 'multi_hop', 'nao_precisa', 'fora_do_corpus']:
    qs = [q for q in perguntas if q['split'] == 'teste' and q['tipo'] == tipo]
    r.shuffle(qs); amostra += qs[:PILOTO_POR_TIPO]

def _rodar(q):
    t = rodar_agente(q['pergunta'], LOCAL)
    return {'id': q['id'], 'tipo': q['tipo'], 'precisa_buscar': q['precisa_buscar'], **t}

trajs = []
with ThreadPoolExecutor(8) as ex:   # o vLLM processa as requisições em lote
    for f in as_completed([ex.submit(_rodar, q) for q in amostra]):
        try: trajs.append(f.result())
        except Exception as e: print('  erro:', str(e)[:150])
with PILOTO.open('w', encoding='utf-8') as fp:
    for t in trajs: fp.write(json.dumps(t, ensure_ascii=False) + '\n')

df = pd.DataFrame([{'tipo': t['tipo'], 'buscou': t['n_buscas'] > 0, 'n_buscas': t['n_buscas'],
                    'responder': t['com_responder'], 'latencia_s': t['latencia_s']} for t in trajs])
tab = df.groupby('tipo').agg(n=('buscou', 'size'), pct_buscou=('buscou', 'mean'), media_buscas=('n_buscas', 'mean'),
                             pct_usou_responder=('responder', 'mean'), latencia_media_s=('latencia_s', 'mean')).round(2)
display(tab)

over = df[df.tipo == 'nao_precisa'].buscou.mean()
under = 1 - df[df.tipo != 'nao_precisa'].buscou.mean()
print(f'\nSinal de over-search  (buscou sem precisar): {over:.0%}')
print(f'Sinal de under-search (precisava e não buscou): {under:.0%}')
print(f"Terminou chamando 'responder': {df.responder.mean():.0%}")
print('Formato da resposta final:', Counter(t.get('formato') for t in trajs))

for tipo in ['nao_precisa', 'precisa_buscar']:
    print(f'\n--- exemplo ({tipo}) ---')
    mostrar(next(t for t in trajs if t['tipo'] == tipo))
