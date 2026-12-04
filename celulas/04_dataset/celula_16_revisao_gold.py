# ===== Célula 16: Revisão manual do gold set (100 perguntas de teste) =====
# Projeto Final RNAP — Etapa 4: Dataset
# Mostra uma pergunta por vez com a resposta e o trecho de evidência. Você pode EDITAR a pergunta, a resposta
# e a marcação "precisa buscar" antes de aprovar.
#   ✓ Aprovar   — salva (com as edições, se houver)
#   ✗ Remover   — pergunta ruim, fica fora do gold set
#   → Pular     — deixa para o fim da fila
# Cada clique já salva em dataset/gold_revisado.jsonl: pode parar e continuar depois (rode a célula de novo).
# O gold set serve para validar o juiz automático (Etapa 5) e para as métricas principais.

import ipywidgets as w
from IPython.display import display, HTML
import html as _html
from datetime import datetime

GOLD_N = 100
GOLD_SEL = DATASET_DIR / 'gold_selecao.json'
GOLD = DATASET_DIR / 'gold_revisado.jsonl'

perguntas = [json.loads(l) for l in FINAL.read_text(encoding='utf-8').splitlines() if l.strip()]
teste = [q for q in perguntas if q['split'] == 'teste']

if GOLD_SEL.exists():   # a seleção é fixa: rodar de novo não muda quais perguntas estão no gold
    sel_ids = json.loads(GOLD_SEL.read_text())
else:
    r = random.Random(SEED); sel_ids = []
    por_tipo = {t: [q['id'] for q in teste if q['tipo'] == t] for t in ['precisa_buscar', 'multi_hop', 'nao_precisa', 'fora_do_corpus']}
    for ids in por_tipo.values():
        r.shuffle(ids); sel_ids += ids[:GOLD_N // 4]
    GOLD_SEL.write_text(json.dumps(sel_ids))
por_qid = {q['id']: q for q in perguntas}
revisadas = {}
if GOLD.exists():
    revisadas = {(x := json.loads(l))['id']: x for l in GOLD.read_text(encoding='utf-8').splitlines() if l.strip()}
fila = [por_qid[i] for i in sel_ids if i not in revisadas and i in por_qid]

info = w.HTML()
caixa_p = w.Textarea(layout=w.Layout(width='100%', height='60px'))
caixa_r = w.Textarea(layout=w.Layout(width='100%', height='110px'))
caixa_b = w.Checkbox(description='precisa buscar', indent=False)
evid = w.HTML(layout=w.Layout(max_height='260px', overflow='auto', border='1px solid #ccc', padding='6px'))
b_ok, b_rm, b_sk = w.Button(description='✓ Aprovar', button_style='success'), w.Button(description='✗ Remover', button_style='danger'), w.Button(description='→ Pular')

def _mostrar():
    feitos = len(revisadas)
    if not fila:
        info.value = f'<b>Gold set completo: {feitos} revisadas '
        info.value += f"({sum(x['status'] == 'ok' for x in revisadas.values())} aprovadas).</b>"
        for x in (caixa_p, caixa_r, caixa_b, b_ok, b_rm, b_sk): x.disabled = True
        evid.value = ''
        return
    q = fila[0]
    info.value = f"<b>{feitos + 1}/{len(sel_ids)}</b> — tipo: <b>{q['tipo']}</b> — id: {q['id']}"
    caixa_p.value, caixa_r.value, caixa_b.value = q['pergunta'], q['resposta_referencia'], q['precisa_buscar']
    trechos = [por_id[e['chunk_id']] for e in q['evidencias']]
    evid.value = '<br><hr>'.join(f"<b>{_html.escape(c['titulo'])}{' — ' + c['parte'] if c['parte'] else ''} — Art. {c['artigo']}</b><br>"
                                 + _html.escape(c['texto']).replace('\n', '<br>') for c in trechos) or '<i>(sem trecho: pergunta geral ou fora do corpus)</i>'

def _salvar(status):
    q = fila.pop(0)
    rec = {**q, 'pergunta': caixa_p.value.strip(), 'resposta_referencia': caixa_r.value.strip(),
           'precisa_buscar': caixa_b.value, 'revisada': True, 'status': status,
           'editada': (caixa_p.value.strip() != q['pergunta'] or caixa_r.value.strip() != q['resposta_referencia'] or caixa_b.value != q['precisa_buscar']),
           'revisado_em': datetime.now().isoformat(timespec='seconds')}
    revisadas[q['id']] = rec
    with GOLD.open('a', encoding='utf-8') as fp:
        fp.write(json.dumps(rec, ensure_ascii=False) + '\n')
    _mostrar()

b_ok.on_click(lambda _: _salvar('ok'))
b_rm.on_click(lambda _: _salvar('removida'))
def _pular(_):
    fila.append(fila.pop(0)); _mostrar()
b_sk.on_click(_pular)

display(w.VBox([info, w.Label('Pergunta:'), caixa_p, w.Label('Resposta de referência:'), caixa_r, caixa_b,
                w.HBox([b_ok, b_rm, b_sk]), w.Label('Evidência:'), evid]))
_mostrar()
