# ===== Célula 29: Sobe o vLLM com os adaptadores e avalia o E4 =====
# Projeto Final RNAP — Etapa 7: LoRA
#   E4          = Qwen2.5-3B + lora_filtrado   (a proposta)
#   E4_semfiltro= Qwen2.5-3B + lora_sem_filtro (ablação: mesmo tamanho de dados, sem o filtro de eficiência)
# Mesmo prompt, mesmas ferramentas e mesmo retrieval do E2.

import torch
DTYPE = 'bfloat16' if torch.cuda.get_device_capability(0) >= (8, 0) else 'float16'   # definido aqui para não depender da célula 7

def subir_vllm_com_lora():
    subprocess.run(['pkill', '-f', 'vllm.entrypoints'], check=False); time.sleep(10)
    cmd = ['python', '-m', 'vllm.entrypoints.openai.api_server',
           '--model', MODELO_LOCAL, '--served-model-name', 'qwen-base', '--port', str(PORTA),
           '--dtype', DTYPE, '--max-model-len', '8192', '--gpu-memory-utilization', '0.55',
           '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
           '--enable-lora', '--max-lora-rank', '64', '--max-loras', '2', '--seed', '0',
           '--lora-modules', f"lora_filtrado={SFT_DIR / 'lora_filtrado'}", f"lora_sem_filtro={SFT_DIR / 'lora_sem_filtro'}"]
    proc = subprocess.Popen(cmd, stdout=open(VLLM_LOG, 'w'), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not vllm_no_ar():
        if proc.poll() is not None:
            print(open(VLLM_LOG).read()[-3000:]); raise RuntimeError('vLLM parou; veja o log.')
        time.sleep(15); print(f'  subindo o vLLM com LoRA... {int(time.time() - t0)}s')
    print('Modelos servidos:', [m['id'] for m in requests.get(f'http://localhost:{PORTA}/v1/models').json()['data']])

embedder.to('cuda')   # BGE-M3 de volta à GPU: busca idêntica à dos baselines
torch.cuda.empty_cache()
subir_vllm_com_lora()
E4_LLM = LLM('E4', 'lora_filtrado', LOCAL.client)
E4SF_LLM = LLM('E4_semfiltro', 'lora_sem_filtro', LOCAL.client)

executar_config('E4_t0', lambda p: rodar_agente(p, E4_LLM, temperature=0.0, seed=0), TESTE)
executar_config('E4semfiltro_t0', lambda p: rodar_agente(p, E4SF_LLM, temperature=0.0, seed=0), TESTE)
for s in SEEDS_VAR:
    executar_config(f'E4_t07_s{s}', lambda p, s=s: rodar_agente(p, E4_LLM, temperature=TEMP_VAR, seed=s), TESTE)

for n in ['E4_t0', 'E4semfiltro_t0'] + [f'E4_t07_s{s}' for s in SEEDS_VAR]:
    RES[n] = julgar_arquivo(n)

ordem = ['E0_t0', 'E1_t0', 'E2_t0', 'E4semfiltro_t0', 'E4_t0', 'E3_t0']
tabela = pd.DataFrame([resumo(RES[n], n, E0_CORRETA) for n in ordem]).set_index('config')
display(tabela.round(3).T)
tabela.to_csv(RESULT_DIR / 'tabela_principal.csv')

print('\nEstabilidade (temperatura 0.7):')
display(pd.DataFrame([resumo(RES[f'{c}_t07_s{s}'], f'{c} s{s}', E0_CORRETA) for c in ['E2', 'E4'] for s in SEEDS_VAR])
        [['config', 'acuracia', 'under_search', 'over_search', 'formato_ok']].round(3))

comparar('E2', RES['E2_t0'], 'E4', RES['E4_t0'])                 # H1/H2: o LoRA melhora o agente?
comparar('E4_semfiltro', RES['E4semfiltro_t0'], 'E4', RES['E4_t0'])   # ablação: o filtro importa?
comparar('E4', RES['E4_t0'], 'E3', RES['E3_t0'])                 # distância até o teto
