# ===== Célula 33: E5 — avaliação e tabela final =====
# Projeto Final RNAP — Etapa 8: RSFT
# Sobe o vLLM com os 3 adaptadores, roda o E5 no teste (+ 2 seeds) e monta a tabela FINAL do artigo.

def subir_vllm_adaptadores(adaptadores: dict):
    subprocess.run(['pkill', '-f', 'vllm.entrypoints'], check=False); time.sleep(10)
    cmd = ['python', '-m', 'vllm.entrypoints.openai.api_server',
           '--model', MODELO_LOCAL, '--served-model-name', 'qwen-base', '--port', str(PORTA),
           '--dtype', DTYPE, '--max-model-len', '8192', '--gpu-memory-utilization', '0.55',
           '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
           '--enable-lora', '--max-lora-rank', '64', '--max-loras', str(len(adaptadores)), '--seed', '0',
           '--lora-modules', *[f'{n}={SFT_DIR / n}' for n in adaptadores]]
    proc = subprocess.Popen(cmd, stdout=open(VLLM_LOG, 'w'), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not vllm_no_ar():
        if proc.poll() is not None:
            print(open(VLLM_LOG).read()[-3000:]); raise RuntimeError('vLLM parou; veja o log.')
        time.sleep(15); print(f'  subindo o vLLM... {int(time.time() - t0)}s')
    print('Modelos servidos:', [m['id'] for m in requests.get(f'http://localhost:{PORTA}/v1/models').json()['data']])

embedder.to('cuda'); torch.cuda.empty_cache()
subir_vllm_adaptadores(['lora_filtrado', 'lora_sem_filtro', 'lora_rsft'])
E5_LLM = LLM('E5', 'lora_rsft', LOCAL.client)

executar_config('E5_t0', lambda p: rodar_agente(p, E5_LLM, temperature=0.0, seed=0), TESTE)
for s in SEEDS_VAR:
    executar_config(f'E5_t07_s{s}', lambda p, s=s: rodar_agente(p, E5_LLM, temperature=TEMP_VAR, seed=s), TESTE)
for n in ['E5_t0'] + [f'E5_t07_s{s}' for s in SEEDS_VAR]:
    RES[n] = julgar_arquivo(n)

ordem = ['E0_t0', 'E1_t0', 'E2_t0', 'E4semfiltro_t0', 'E4_t0', 'E5_t0', 'E3_t0']
tabela_final = pd.DataFrame([resumo(RES[n], n, E0_CORRETA) for n in ordem]).set_index('config')
display(tabela_final.round(3).T)
tabela_final.to_csv(RESULT_DIR / 'tabela_final.csv')

print('\nPor tipo:')
display(pd.concat([resumo_por_tipo(RES[n], n) for n in ['E2_t0', 'E4_t0', 'E5_t0', 'E3_t0']]).round(3))
print('\nEstabilidade do E5 (temperatura 0.7):')
display(pd.DataFrame([resumo(RES[f'E5_t07_s{s}'], f'E5 s{s}', E0_CORRETA) for s in SEEDS_VAR])
        [['config', 'acuracia', 'under_search', 'over_search', 'formato_ok']].round(3))

comparar('E4', RES['E4_t0'], 'E5', RES['E5_t0'])   # o RSFT melhora o E4?
comparar('E5', RES['E5_t0'], 'E3', RES['E3_t0'])   # distância restante até o professor
