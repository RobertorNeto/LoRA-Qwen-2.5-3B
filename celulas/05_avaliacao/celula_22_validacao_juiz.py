# ===== Célula 22: Validação do juiz contra a sua avaliação (≈60 respostas, ~15 min) =====
# Projeto Final RNAP — Etapa 5: Avaliação
# Você marca se cada resposta do agente está correta; depois comparamos com o juiz.
# Mede a concordância (kappa de Cohen) da nota DISCRETA e da nota ESPERADA (TrustJudge).
# Este número responde à pergunta "como você sabe que o juiz está certo?" no artigo.
# Cada clique salva em dataset/validacao_juiz.jsonl; pode parar e continuar depois.

import ipywidgets as w
from IPython.display import display
import html as _html
from sklearn.metrics import cohen_kappa_score

VALID = DATASET_DIR / 'validacao_juiz.jsonl'
VALID_N = 60

# amostra: respostas do piloto E2 (e, quando existirem, de outras configs) — variedade de acertos e erros
fonte = piloto
rng_v = random.Random(SEED)
amostra_v = rng_v.sample(fonte, min(VALID_N, len(fonte)))
rotulos = {r['id']: r for r in carregar_jsonl(VALID)}
fila_v = [t for t in amostra_v if t['id'] not in rotulos]

info_v, corpo_v = w.HTML(), w.HTML(layout=w.Layout(border='1px solid #ccc', padding='8px'))
b_c, b_e, b_p = w.Button(description='✓ Correta', button_style='success'), w.Button(description='✗ Incorreta', button_style='danger'), w.Button(description='½ Parcial')

def _mostrar_v():
    if not fila_v:
        info_v.value = f'<b>Validação completa: {len(rotulos)} respostas rotuladas. Rode a próxima célula de análise abaixo.</b>'
        corpo_v.value = ''; b_c.disabled = b_e.disabled = b_p.disabled = True
        return
    t = fila_v[0]; q = POR_QID[t['id']]
    info_v.value = f"<b>{len(rotulos) + 1}/{len(amostra_v)}</b> — tipo: {q['tipo']}"
    corpo_v.value = (f"<b>Pergunta:</b> {_html.escape(q['pergunta'])}<br><br>"
                     f"<b>Referência:</b> {_html.escape(q['resposta_referencia'])}<br><br>"
                     f"<b>Resposta do agente:</b> {_html.escape(t['resposta'] or '(vazia)')}")

def _rotular(valor):
    t = fila_v.pop(0)
    rotulos[t['id']] = {'id': t['id'], 'humano': valor, 'resposta': t['resposta']}
    with VALID.open('a', encoding='utf-8') as fp:
        fp.write(json.dumps(rotulos[t['id']], ensure_ascii=False) + '\n')
    _mostrar_v()

b_c.on_click(lambda _: _rotular('correta')); b_e.on_click(lambda _: _rotular('incorreta')); b_p.on_click(lambda _: _rotular('parcial'))
display(w.VBox([info_v, corpo_v, w.HBox([b_c, b_e, b_p])]))
_mostrar_v()

def analisar_validacao(limiares=(3.5, 3.0, 4.0)):   # 3.5 primeiro: em empate, mantém o limiar padrão
    """Rode depois de rotular. 'parcial' conta como incorreta (critério conservador).
    Testa vários limiares da nota esperada (calibração do juiz) e mostra o melhor."""
    rot = [r for r in carregar_jsonl(VALID) if r['id'] in POR_QID]   # ignora perguntas removidas do dataset
    humano, notas_e, notas_d = [], [], []
    for r in rot:
        j = julgar(POR_QID[r['id']], r['resposta'])
        humano.append(r['humano'] == 'correta'); notas_e.append(j['nota_esperada']); notas_d.append(j['nota_discreta'])
    h, e, d = np.array(humano), np.array(notas_e), np.array(notas_d)
    print(f'n = {len(h)} | % corretas segundo você: {h.mean():.1%}\n')
    melhor = None
    for lim in limiares:
        for nome, pred in [(f'nota esperada >= {lim}', e >= lim), (f'nota discreta >= {lim}', d >= lim)]:
            k = cohen_kappa_score(h, pred)
            print(f'{nome:24s} concordância: {np.mean(pred == h):.1%} | kappa: {k:.3f}')
            if nome.startswith('nota esperada') and (melhor is None or k > melhor[1]):
                melhor = (lim, k)
    print(f'\nMelhor limiar para a nota esperada: {melhor[0]} (kappa {melhor[1]:.3f}).')
    print(f'Para usar: LIMIAR_ACERTO = {melhor[0]}  (e rode de novo as células de métricas)')

def corrigir_rotulo(trecho_pergunta: str, novo: str):
    """Corrige um rótulo dado errado. Ex.: corrigir_rotulo('travesti ou transexual usa', 'incorreta')"""
    assert novo in ('correta', 'incorreta', 'parcial')
    rot = carregar_jsonl(VALID); n = 0
    for r in rot:
        if r['id'] in POR_QID and trecho_pergunta.lower() in POR_QID[r['id']]['pergunta'].lower():
            r['humano'] = novo; n += 1
    VALID.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rot), encoding='utf-8')
    print(f'{n} rótulo(s) corrigido(s) para "{novo}".')

# Depois de rotular tudo, rode numa célula nova:  analisar_validacao()
