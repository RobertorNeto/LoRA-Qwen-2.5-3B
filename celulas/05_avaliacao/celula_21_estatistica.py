# ===== Célula 21: Testes estatísticos =====
# Projeto Final RNAP — Etapa 5: Avaliação
# Comparações PAREADAS (mesmas perguntas respondidas por duas configurações):
#   - McNemar exato para acurácia: usa só as perguntas em que uma config acerta e a outra erra.
#   - Bootstrap pareado (reamostrando perguntas) para o intervalo de confiança de 95% da diferença em qualquer métrica.

from scipy.stats import binomtest

def mcnemar(trajs_a, trajs_b, campo='correta'):
    a = {t['id']: bool(t[campo]) for t in trajs_a}
    b = {t['id']: bool(t[campo]) for t in trajs_b}
    ids = sorted(set(a) & set(b))
    so_a = sum(a[i] and not b[i] for i in ids)
    so_b = sum(b[i] and not a[i] for i in ids)
    p = binomtest(min(so_a, so_b), so_a + so_b, 0.5).pvalue if so_a + so_b else 1.0
    return {'n_pareadas': len(ids), 'so_A_acerta': so_a, 'so_B_acerta': so_b, 'p_valor': round(float(p), 4)}

def bootstrap_diferenca(trajs_a, trajs_b, metrica_fn, n_boot=2000, seed=0):
    """metrica_fn(lista de trajetórias) -> número. Devolve diferença B - A e IC 95%."""
    a = {t['id']: t for t in trajs_a}; b = {t['id']: t for t in trajs_b}
    ids = sorted(set(a) & set(b))
    rng = np.random.default_rng(seed)
    obs = metrica_fn([b[i] for i in ids]) - metrica_fn([a[i] for i in ids])
    difs = []
    for _ in range(n_boot):
        amostra = rng.choice(ids, size=len(ids), replace=True)
        difs.append(metrica_fn([b[i] for i in amostra]) - metrica_fn([a[i] for i in amostra]))
    lo, hi = np.nanpercentile(difs, [2.5, 97.5])
    return {'diferenca_B_menos_A': round(float(obs), 4), 'ic95': (round(float(lo), 4), round(float(hi), 4))}

# métricas prontas para o bootstrap
ACURACIA = lambda ts: _media([t['correta'] for t in ts])
UNDER = lambda ts: _media([enriquecer(t)['under_search'] for t in ts if t['tipo'] in ('precisa_buscar', 'multi_hop')])
OVER = lambda ts: _media([enriquecer(t)['over_search'] for t in ts if t['tipo'] == 'nao_precisa'])

def comparar(nome_a, trajs_a, nome_b, trajs_b):
    print(f'=== {nome_b} vs {nome_a} ===')
    print('  McNemar (acurácia):', mcnemar(trajs_a, trajs_b))
    for rot, fn in [('acurácia', ACURACIA), ('under-search', UNDER), ('over-search', OVER)]:
        print(f'  {rot:13s}', bootstrap_diferenca(trajs_a, trajs_b, fn))

# exemplo de uso (na Etapa 6, com os resultados completos):
# comparar('E2', julgar_execucao(carregar_jsonl(RESULT_DIR/'E2_seed0.jsonl')), 'E4', julgar_execucao(carregar_jsonl(RESULT_DIR/'E4_seed0.jsonl')))
print('Funções prontas: mcnemar, bootstrap_diferenca, comparar')
