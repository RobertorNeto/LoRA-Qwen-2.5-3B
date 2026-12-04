# ===== Célula 26: Trajetórias do professor no TREINO =====
# Projeto Final RNAP — Etapa 7: LoRA
# O modelo grande resolve as 711 perguntas de treino como agente (mesmo prompt e ferramentas do E2).
# 2 amostras por pergunta: temperatura 0 e temperatura 0.7 — mais variedade de trajetórias boas para o filtro.
# Custo: ~1.400 trajetórias × 2-4 chamadas. Tempo: ~20-40 min com paralelo=6. Retoma se cair.

TREINO = [q for q in perguntas if q['split'] == 'treino']
print(f'Treino: {len(TREINO)} perguntas | {Counter(q["tipo"] for q in TREINO)}')

TRAJ_PROF = {
    'prof_treino_t0':  executar_config('prof_treino_t0',  lambda p: rodar_agente(p, PROFESSOR, temperature=0.0, seed=0), TREINO, paralelo=6),
    'prof_treino_t07': executar_config('prof_treino_t07', lambda p: rodar_agente(p, PROFESSOR, temperature=0.7, seed=1), TREINO, paralelo=6),
}
print({k: len(v) for k, v in TRAJ_PROF.items()})
