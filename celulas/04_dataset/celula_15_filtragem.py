# ===== Célula 15: Limpeza, verificação e dataset final =====
# Projeto Final RNAP — Etapa 4: Dataset
# 1. Junta as perguntas, remove duplicadas e as que vazam a fonte ("art. 5", "resolução nº").
# 2. Verificação automática (precisa_buscar e multi_hop): o professor confere se a resposta está correta e
#    comprovada pelos trechos. Reprovadas saem. Resultado salvo em cache (dataset/verificacao.jsonl).
# 3. Salva dataset/perguntas.jsonl — o dataset usado em todas as próximas etapas.

VERIFICAR = True
VERIF = DATASET_DIR / 'verificacao.jsonl'
FINAL = DATASET_DIR / 'perguntas.jsonl'
RESPOSTA_FORA = 'A informação não consta nas normas acadêmicas da UnB consultadas.'

def _norm(t):
    return re.sub(r'\W+', ' ', sem_acento(t.lower())).strip()

# perguntas que só fazem sentido com o trecho na frente ("essa norma", "esta resolução", "a nova instrução")
DEITICA_RE = re.compile(r'\b(ess[ae]s?|est[ae]s?|nova|novo)\s+(norma|resolu[çc][ãa]o|instru[çc][ãa]o|regra|documento|'
                        r'regulamento|trecho|artigo|regimento|portaria)\b', re.IGNORECASE)
VAZA_RE = re.compile(r'\bart(igo)?\.?\s*\d|\bresolu[çc][ãa]o\b|\binciso\b|\bpar[áa]grafo\b|\bcepe\b|\bceg\b', re.IGNORECASE)

brutas = [json.loads(l) for l in BRUTAS.read_text(encoding='utf-8').splitlines() if l.strip()]
itens, vistas, descartes = [], set(), Counter()
for rec in brutas:
    for q in rec['perguntas']:
        p = str(q.get('pergunta', '')).strip()
        if len(p) < 12:
            descartes['curta/vazia'] += 1; continue
        if rec['tipo'] in ('precisa_buscar', 'multi_hop') and VAZA_RE.search(p):
            descartes['vaza a fonte'] += 1; continue
        if DEITICA_RE.search(p):
            descartes['depende do trecho'] += 1; continue
        if _norm(p) in vistas:
            descartes['duplicada'] += 1; continue
        vistas.add(_norm(p))
        resp = RESPOSTA_FORA if rec['tipo'] == 'fora_do_corpus' else str(q.get('resposta', '')).strip()
        ev = [por_id[i] for i in rec['evid']]
        itens.append({
            'id': f"{rec['split']}-{rec['tipo']}-{hashlib.sha1(p.encode()).hexdigest()[:8]}",
            'split': rec['split'], 'tipo': rec['tipo'], 'pergunta': p, 'resposta_referencia': resp,
            'precisa_buscar': rec['tipo'] != 'nao_precisa',
            'evidencias': [{'chunk_id': c['chunk_id'], 'doc_id': c['doc_id'], 'parte': c['parte'], 'artigo': c['artigo']} for c in ev],
            'trecho_que_comprova': q.get('trecho_que_comprova'), 'revisada': False,
        })
print(f'{len(itens)} perguntas após limpeza | descartes: {dict(descartes)}')

SYS_VERIF = 'Você é um revisor rigoroso de questões de avaliação. Responda apenas com JSON válido.'
def prompt_verif(it):
    trechos = '\n\n'.join(_trecho(por_id[e['chunk_id']]) for e in it['evidencias'])
    return f"""Trecho(s) das normas:
{trechos}

Pergunta: {it['pergunta']}
Resposta de referência: {it['resposta_referencia']}

Verifique: (1) a pergunta é clara e pode ser respondida APENAS com o(s) trecho(s)? (2) a resposta de referência está correta e completa segundo o(s) trecho(s)?
JSON: {{"ok": true/false, "motivo": "curto"}}"""

if VERIFICAR:
    cache = {}
    if VERIF.exists():
        cache = {(r := json.loads(l))['id']: r for l in VERIF.read_text(encoding='utf-8').splitlines() if l.strip()}
    alvo = [it for it in itens if it['tipo'] in ('precisa_buscar', 'multi_hop') and it['id'] not in cache]
    print(f'Verificando {len(alvo)} perguntas (já no cache: {len(cache)})...')
    def _verif(it):
        j = chamar_json(PROFESSOR, SYS_VERIF, prompt_verif(it), temperature=0.0)
        return {'id': it['id'], 'ok': bool(j.get('ok')), 'motivo': j.get('motivo', '')}
    with ThreadPoolExecutor(PARALELO) as ex:
        for i, f in enumerate(as_completed([ex.submit(_verif, it) for it in alvo]), 1):
            try:
                r = f.result(); cache[r['id']] = r
                with _lock_arq, VERIF.open('a', encoding='utf-8') as fp:
                    fp.write(json.dumps(r, ensure_ascii=False) + '\n')
            except Exception as e:
                print('  erro na verificação:', str(e)[:120])
            if i % 50 == 0: print(f'  {i}/{len(alvo)}')
    antes = len(itens)
    itens = [it for it in itens if it['tipo'] not in ('precisa_buscar', 'multi_hop') or cache.get(it['id'], {}).get('ok')]
    print(f'Reprovadas/sem verificação: {antes - len(itens)}')

with FINAL.open('w', encoding='utf-8') as fp:
    for it in itens:
        fp.write(json.dumps(it, ensure_ascii=False) + '\n')

import pandas as pd
display(pd.crosstab(pd.Series([i['tipo'] for i in itens], name='tipo'),
                    pd.Series([i['split'] for i in itens], name='split'), margins=True))
for tipo in ['precisa_buscar', 'multi_hop', 'nao_precisa', 'fora_do_corpus']:
    ex_ = next((i for i in itens if i['tipo'] == tipo and i['split'] == 'teste'), None)
    if ex_: print(f"\n[{tipo}] {ex_['pergunta']}\n   → {ex_['resposta_referencia'][:200]}")
