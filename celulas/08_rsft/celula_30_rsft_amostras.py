# ===== Célula 30: E5 (RSFT) — o próprio E4 resolve o treino várias vezes =====
# Projeto Final RNAP — Etapa 8: RSFT (Rejection Sampling Fine-Tuning)
# O E4 responde às perguntas de TREINO K vezes cada, com temperatura alta para variar as tentativas.
# Usa o vLLM com os adaptadores (subido na célula 29). Tempo: ~20-40 min. Retoma se cair.

TREINO = [q for q in perguntas if q['split'] == 'treino']
K_AMOSTRAS, TEMP_RSFT = 4, 0.8

if not vllm_no_ar():          # sessão nova: sobe o vLLM com os adaptadores de novo
    embedder.to('cuda'); subir_vllm_com_lora()
E4_LLM = LLM('E4', 'lora_filtrado', LOCAL.client)

AMOSTRAS_RSFT = []
for k in range(K_AMOSTRAS):
    AMOSTRAS_RSFT += executar_config(f'rsft_amostras_s{k}',
                                     lambda p, k=k: rodar_agente(p, E4_LLM, temperature=TEMP_RSFT, seed=100 + k),
                                     TREINO, paralelo=16)
print(f'{len(AMOSTRAS_RSFT)} trajetórias do E4 no treino ({len(TREINO)} perguntas × {K_AMOSTRAS})')
