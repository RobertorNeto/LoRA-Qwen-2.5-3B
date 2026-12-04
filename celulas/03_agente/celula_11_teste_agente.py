# ===== Célula 11: Teste de ponta a ponta =====
# Projeto Final RNAP — Etapa 3: Agente
# Uma pergunta de cada tipo. O que observar:
#  - as perguntas sobre normas devem gerar buscas e citações;
#  - "O que é um pré-requisito?" idealmente é respondida SEM busca (se buscar, é over-search);
#  - a pergunta fora do corpus deve terminar com "não consta nas normas".

PERGUNTAS_TESTE = [
    'Quantos semestres eu posso trancar a matrícula na graduação?',                       # precisa buscar
    'Se eu reprovar duas vezes na mesma disciplina obrigatória, corro risco de desligamento?',  # multi-hop
    'Tirei SS em uma disciplina de 4 créditos e MS em uma de 2 créditos. Qual meu IRA?',     # busca + cálculo
    'O que é um pré-requisito?',                                                          # não precisa buscar
    'Qual o horário de funcionamento do restaurante universitário?',                      # fora do corpus
]

for p in PERGUNTAS_TESTE:
    mostrar(rodar_agente(p, LOCAL))
    print()

print('=' * 100, '\nBaselines para a primeira pergunta:\n')
mostrar(rodar_sem_rag(PERGUNTAS_TESTE[0], LOCAL)); print()
mostrar(rodar_rag_classico(PERGUNTAS_TESTE[0], LOCAL))
