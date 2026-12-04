# ===== Célula 14: Geração das perguntas (4 tipos) =====
# Projeto Final RNAP — Etapa 4: Dataset
# Tipos de pergunta (e se a busca é necessária):
#   precisa_buscar  — resposta está num trecho das normas                        (busca necessária)
#   multi_hop       — resposta combina dois trechos                              (busca necessária)
#   nao_precisa     — conhecimento geral, não depende das regras da UnB          (busca DESNECESSÁRIA → mede over-search)
#   fora_do_corpus  — sobre a UnB, mas não está nas normas (ex.: cardápio do RU) (busca justificada; resposta certa = "não consta")
#
# Tudo é salvo aos poucos em dataset/perguntas_brutas.jsonl. Se a sessão cair, rode de novo: continua de onde parou.
# Tempo: depende do limite de taxa da sua chave. Com PARALELO=4, algo entre 15 e 40 min.

import hashlib, threading
from concurrent.futures import ThreadPoolExecutor, as_completed

SEED = 42
PARALELO = 4                      # chamadas simultâneas à API (reduza para 2 se aparecerem muitos erros 429)
MIN_CHARS_CHUNK = 150             # ignora trechos curtos ("casos omissos...", "entra em vigor...")
ALVO = {   # quantidade de tarefas por split
    'teste':  {'chunks': 75,  'pares': 45,  'lotes_geral': 3, 'lotes_fora': 3},
    'treino': {'chunks': 260, 'pares': 130, 'lotes_geral': 8, 'lotes_fora': 9},
}
MAX_CHUNKS_POR_DOC = 40           # evita que o estatuto (246 chunks) domine o treino
BRUTAS = DATASET_DIR / 'perguntas_brutas.jsonl'

SYS_GERADOR = ('Você cria perguntas de avaliação, em português do Brasil, para testar um assistente que tira '
               'dúvidas de estudantes sobre as normas da Universidade de Brasília (UnB). Responda apenas com JSON válido.')

def _trecho(c):
    return f"[doc_id: {c['doc_id']} | {c['titulo']}{' — ' + c['parte'] if c['parte'] else ''} — Art. {c['artigo']}]\n{c['texto']}"

REGRAS_COMUNS = """Regras:
- Escreva como um estudante perguntaria, em linguagem natural e do dia a dia.
- NÃO mencione número de resolução, de artigo ou de inciso, e NÃO copie frases do trecho.
- A resposta deve ser objetiva e totalmente comprovada pelo(s) trecho(s).
- Não faça perguntas cuja resposta seja óbvia ou de conhecimento comum."""

def prompt_chunk(c, n=2):
    return f"""Trecho de uma norma da UnB:
{_trecho(c)}

Escreva até {n} perguntas diferentes que um estudante faria e que só podem ser respondidas com a informação deste trecho (prazos, quantidades, condições, procedimentos, responsáveis).
{REGRAS_COMUNS}
- Se o trecho não tiver conteúdo útil para perguntas, devolva a lista vazia.

JSON: {{"perguntas": [{{"pergunta": "...", "resposta": "...", "trecho_que_comprova": "frase curta do trecho"}}]}}"""

def prompt_par(c1, c2):
    return f"""Dois trechos de normas da UnB:

TRECHO A:
{_trecho(c1)}

TRECHO B:
{_trecho(c2)}

Escreva 1 pergunta de um estudante cuja resposta correta EXIJA combinar informações dos dois trechos (não pode ser respondida só com um deles).
{REGRAS_COMUNS}
- Se não houver uma combinação natural entre os trechos, devolva a lista vazia.

JSON: {{"perguntas": [{{"pergunta": "...", "resposta": "...", "trecho_que_comprova": "uma frase de cada trecho"}}]}}"""

CATEG_GERAL = [
    'conceitos acadêmicos genéricos (o que é crédito, ementa, pré-requisito, TCC, monitoria, iniciação científica, histórico escolar)',
    'dicas de estudo, organização e saúde mental na faculdade, em termos gerais',
    'contas simples (porcentagem, horas, médias aritméticas, conversões de unidades)',
    'conhecimento geral (geografia, história do Brasil, ciência básica)',
    'escrita acadêmica em geral (o que é ABNT, como fazer citação, resumo, fichamento)',
    'carreira em termos gerais (o que é currículo Lattes, entrevista de estágio, LinkedIn)',
]
def prompt_geral(categorias, n=15):
    return f"""Escreva {n} perguntas variadas que um estudante universitário poderia fazer a um assistente, mas que NÃO dependem de nenhuma regra, prazo ou procedimento específico da UnB — um assistente deve conseguir responder sem consultar documento nenhum.
Temas: {'; '.join(categorias)}.
- Perguntas curtas e naturais, com resposta objetiva.
- Evite qualquer pergunta cuja resposta mude de uma universidade para outra (ex.: quantos créditos são necessários, prazos de matrícula).

JSON: {{"perguntas": [{{"pergunta": "...", "resposta": "resposta curta e correta"}}]}}"""

CATEG_FORA = [
    'serviços do campus (restaurante universitário, biblioteca, transporte, wi-fi, estacionamento)',
    'valores atuais de bolsas, auxílios e taxas',
    'nomes de pessoas em cargos atuais (reitor, decanos, coordenadores)',
    'datas e prazos do calendário acadêmico do semestre atual',
    'vida estudantil (centros acadêmicos, festas, esportes, moradia, eventos)',
    'sistemas e TI (SIGAA, e-mail institucional, troca de senha, aplicativos)',
]
def prompt_fora(categorias, n=10):
    return f"""Escreva {n} perguntas variadas que um estudante da UnB faria sobre a universidade, mas cuja resposta NÃO está em normas acadêmicas (resoluções, estatuto, regimento geral). São perguntas sobre fatos atuais, nomes, valores, horários, serviços ou sistemas.
Temas: {'; '.join(categorias)}.
- Perguntas curtas e naturais.
- Não faça perguntas sobre regras acadêmicas (trancamento, matrícula, menções, desligamento, estágio, aproveitamento de estudos), pois essas estão nas normas.

JSON: {{"perguntas": [{{"pergunta": "..."}}]}}"""

# ---------- montagem das tarefas (determinística) ----------
rng = random.Random(SEED)
ART_REF_RE = re.compile(r'\bart(?:igo|\.)?\s*(\d+)', re.IGNORECASE)

def _elegiveis(split):
    por_doc = {}
    for c in chunks:
        if SPLIT_DOC[c['doc_id']] == split and c['artigo'] is not None and len(c['texto']) >= MIN_CHARS_CHUNK:
            por_doc.setdefault(c['doc_id'], []).append(c)
    out = []
    for d, cs in sorted(por_doc.items()):
        cs = cs[:]; rng.shuffle(cs); out += cs[:MAX_CHUNKS_POR_DOC]
    rng.shuffle(out)
    return out

def _pares(split, n):
    elegiveis = [c for c in chunks if SPLIT_DOC[c['doc_id']] == split and c['artigo'] is not None and len(c['texto']) >= 80]
    idx = {(c['doc_id'], c['parte'], c['artigo']): c for c in elegiveis}
    pares = []
    for c in elegiveis:   # 1) pares por referência cruzada ("conforme o art. 12")
        for n_ref in ART_REF_RE.findall(c['texto']):
            alvo = idx.get((c['doc_id'], c['parte'], int(n_ref)))
            if alvo and alvo['artigo'] != c['artigo']:
                pares.append((c, alvo))
    rng.shuffle(pares)
    por_doc = {}
    for c in elegiveis:
        por_doc.setdefault((c['doc_id'], c['parte']), []).append(c)
    grupos = [g for g in por_doc.values() if len(g) >= 3]
    while len(pares) < n * 3 and grupos:   # 2) pares aleatórios do mesmo documento
        g = rng.choice(grupos); a, b = rng.sample(g, 2)
        if a['artigo'] != b['artigo']: pares.append((a, b))
    vistos, out = set(), []
    for a, b in pares:
        k = tuple(sorted([a['chunk_id'], b['chunk_id']]))
        if k not in vistos:
            vistos.add(k); out.append((a, b))
    return out[:n]

TAREFAS = []
for split, alvo in ALVO.items():
    for c in _elegiveis(split)[:alvo['chunks']]:
        TAREFAS.append({'chave': f"{split}|chunk|{c['chunk_id']}", 'split': split, 'tipo': 'precisa_buscar', 'evid': [c['chunk_id']]})
    for a, b in _pares(split, alvo['pares']):
        TAREFAS.append({'chave': f"{split}|par|{a['chunk_id']}|{b['chunk_id']}", 'split': split, 'tipo': 'multi_hop', 'evid': [a['chunk_id'], b['chunk_id']]})
    for i in range(alvo['lotes_geral']):
        TAREFAS.append({'chave': f'{split}|geral|{i}', 'split': split, 'tipo': 'nao_precisa', 'evid': [],
                        'categorias': rng.sample(CATEG_GERAL, 3)})
    for i in range(alvo['lotes_fora']):
        TAREFAS.append({'chave': f'{split}|fora|{i}', 'split': split, 'tipo': 'fora_do_corpus', 'evid': [],
                        'categorias': rng.sample(CATEG_FORA, 3)})

def executar_tarefa(t):
    ev = [por_id[i] for i in t['evid']]
    if t['tipo'] == 'precisa_buscar':
        j = chamar_json(PROFESSOR, SYS_GERADOR, prompt_chunk(ev[0]), temperature=0.7)
    elif t['tipo'] == 'multi_hop':
        j = chamar_json(PROFESSOR, SYS_GERADOR, prompt_par(*ev), temperature=0.7)
    elif t['tipo'] == 'nao_precisa':
        j = chamar_json(PROFESSOR, SYS_GERADOR, prompt_geral(t['categorias']), temperature=1.0)
    else:
        j = chamar_json(PROFESSOR, SYS_GERADOR, prompt_fora(t['categorias']), temperature=1.0)
    return {**{k: t[k] for k in ['chave', 'split', 'tipo', 'evid']}, 'perguntas': j.get('perguntas', [])}

feitas = set()
if BRUTAS.exists():
    feitas = {json.loads(l)['chave'] for l in BRUTAS.read_text(encoding='utf-8').splitlines() if l.strip()}
pendentes = [t for t in TAREFAS if t['chave'] not in feitas]
print(f'{len(TAREFAS)} tarefas ({Counter((t["split"], t["tipo"]) for t in TAREFAS)})')
print(f'Já feitas: {len(feitas)} | pendentes: {len(pendentes)}')

_lock_arq = threading.Lock()
erros = []
with ThreadPoolExecutor(PARALELO) as ex:
    futs = {ex.submit(executar_tarefa, t): t for t in pendentes}
    for i, f in enumerate(as_completed(futs), 1):
        t = futs[f]
        try:
            rec = f.result()
            with _lock_arq, BRUTAS.open('a', encoding='utf-8') as fp:
                fp.write(json.dumps(rec, ensure_ascii=False) + '\n')
        except Exception as e:
            erros.append((t['chave'], str(e)[:150]))
        if i % 25 == 0 or i == len(pendentes):
            print(f'  {i}/{len(pendentes)} tarefas | erros: {len(erros)}')

print('Erros:', erros[:5], '... (rode a célula de novo para tentar só as que faltam)' if erros else '')
