# ===== Célula 23: Baselines locais no teste completo (E0, E1, E2) =====
# Projeto Final RNAP — Etapa 6: Baselines
# Roda as três configurações com o Qwen2.5-3B sobre as 282 perguntas de teste.
#  - Execução principal: temperatura 0 (determinística) → tabelas do artigo.
#  - Estabilidade: E2 também roda com temperatura 0.7 em 2 seeds (a temperatura 0 não varia entre seeds).
# Tudo salvo em resultados/; se cair, rode de novo e continua de onde parou.
# Tempo estimado na L4: ~10-20 min no total.

TEMP_VAR, SEEDS_VAR = 0.7, [1, 2]

E0 = executar_config('E0_t0', lambda p: rodar_sem_rag(p, LOCAL, temperature=0.0, seed=0), TESTE)
E1 = executar_config('E1_t0', lambda p: rodar_rag_classico(p, LOCAL, temperature=0.0, seed=0), TESTE)
E2 = executar_config('E2_t0', lambda p: rodar_agente(p, LOCAL, temperature=0.0, seed=0), TESTE)
for s in SEEDS_VAR:
    executar_config(f'E2_t07_s{s}', lambda p, s=s: rodar_agente(p, LOCAL, temperature=TEMP_VAR, seed=s), TESTE)
print('Baselines locais concluídos.')
