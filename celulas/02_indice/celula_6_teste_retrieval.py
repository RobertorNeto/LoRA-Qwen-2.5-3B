# ===== Célula 6: Teste rápido do retrieval =====
# Projeto Final RNAP — Etapa 2: Índice híbrido
# 12 perguntas escritas à mão com o documento esperado. Mede, para BM25, densa e híbrida:
#   hit@k  = fração de perguntas em que o documento certo aparece entre os k primeiros
#   MRR    = média de 1/posição do primeiro resultado do documento certo
# É só um "teste de fumaça": a avaliação de verdade (por artigo) vem com o dataset da Etapa 4.

TESTE = [
    ('Quantos semestres posso trancar a matrícula na graduação?',                    'trancamentos'),
    ('Como é calculado o IRA?',                                                      'ira_mp'),
    ('Por quanto tempo posso ficar em exercícios domiciliares no doutorado?',        'exercicios_domiciliares'),
    ('Qual a carga horária máxima de estágio por semana?',                          'estagios'),
    ('Quantas disciplinas um aluno especial pode cursar?',                          'aluno_especial'),
    ('Em que situação o aluno é desligado por rendimento acadêmico?',              'desligamento'),
    ('Qual o prazo para pedir revisão de menção?',                                   'revisao_mencao'),
    ('Fui desligado da UnB, posso pedir para voltar ao curso?',                      'reintegracao'),
    ('Como solicito o uso do nome social nos documentos?',                          'nome_social'),
    ('Qual o prazo máximo para concluir o mestrado?',                               'pos_graduacao_stricto_sensu'),
    ('Posso aproveitar disciplinas cursadas em outra universidade?',                'aproveitamento_estudos'),
    ('Quem preside o Conselho Universitário?',                                       'estatuto_regimento'),
]

def avaliar(modo: str, ks=(1, 3, 5)) -> dict:
    hits, rr = {k: 0 for k in ks}, 0.0
    for pergunta, esperado in TESTE:
        docs = [r['doc_id'] for r in buscar_documentos(pergunta, k=10, modo=modo)]
        pos = docs.index(esperado) + 1 if esperado in docs else None
        for k in ks:
            hits[k] += pos is not None and pos <= k
        rr += 1 / pos if pos else 0
    n = len(TESTE)
    return {**{f'hit@{k}': round(hits[k] / n, 2) for k in ks}, 'MRR': round(rr / n, 3)}

import pandas as pd
display(pd.DataFrame({m: avaliar(m) for m in ['bm25', 'densa', 'hibrido']}).T)

# Inspeção manual: top-3 híbrido de cada pergunta (✓ = documento esperado)
for pergunta, esperado in TESTE:
    print(f'\n{pergunta}')
    for r in buscar_documentos(pergunta, k=3):
        marca = '✓' if r['doc_id'] == esperado else ' '
        print(f"  {marca} {r['documento']} — {r['parte'] + ' — ' if r['parte'] else ''}Art. {r['artigo']}: {r['texto'][:90]}")
