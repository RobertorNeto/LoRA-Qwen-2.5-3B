# ===== Célula 24: E3 — agente com o modelo grande (teto de qualidade) =====
# Projeto Final RNAP — Etapa 6: Baselines
# Mesmo agente, mesmo prompt, mesmas ferramentas — só troca o modelo pelo da API (PROFESSOR).
# Custo: ~282 perguntas × 2-4 chamadas. Com um modelo "mini", deve ficar em poucos dólares.

E3 = executar_config('E3_t0', lambda p: rodar_agente(p, PROFESSOR, temperature=0.0, seed=0), TESTE, paralelo=4)
print('E3 concluído.')
