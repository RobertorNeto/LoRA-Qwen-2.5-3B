# ===== Célula 25: Julgamento e tabela dos baselines =====
# Projeto Final RNAP — Etapa 6: Baselines
# Julga todas as respostas (com cache), calcula as métricas e compara as configurações.
# A coluna busca_evitavel usa o E0: % das perguntas em que o agente buscou algo que o modelo já sabia.

def julgar_arquivo(nome):
    return julgar_execucao(carregar_jsonl(RESULT_DIR / f'{nome}.jsonl'))

RES = {nome: julgar_arquivo(nome) for nome in ['E0_t0', 'E1_t0', 'E2_t0', 'E3_t0'] + [f'E2_t07_s{s}' for s in SEEDS_VAR]}
E0_CORRETA = {t['id']: t['correta'] for t in RES['E0_t0']}

tabela = pd.DataFrame([resumo(RES[n], n, E0_CORRETA) for n in ['E0_t0', 'E1_t0', 'E2_t0', 'E3_t0']]).set_index('config')
tabela.loc['E3_t0', 'custo_usd'] = custo_usd(RES['E3_t0'])
display(tabela.round(3).T)
tabela.to_csv(RESULT_DIR / 'tabela_baselines.csv')

print('\nEstabilidade do E2 (temperatura 0.7):')
var = pd.DataFrame([resumo(RES[f'E2_t07_s{s}'], f's{s}', E0_CORRETA) for s in SEEDS_VAR])
display(var[['config', 'acuracia', 'under_search', 'over_search', 'formato_ok']].round(3))

print('\nPor tipo de pergunta:')
display(pd.concat([resumo_por_tipo(RES[n], n) for n in ['E0_t0', 'E1_t0', 'E2_t0', 'E3_t0']]).round(3))

comparar('E1', RES['E1_t0'], 'E2', RES['E2_t0'])
comparar('E2', RES['E2_t0'], 'E3', RES['E3_t0'])
