# ===== Célula 13: Divisão treino/teste POR DOCUMENTO =====
# Projeto Final RNAP — Etapa 4: Dataset
# As perguntas de teste vêm de documentos que NUNCA geram perguntas de treino. Assim, se o LoRA melhorar
# no teste, é porque aprendeu a USAR as ferramentas, e não porque decorou o conteúdo das normas.
# Atenção: o índice de busca continua com TODOS os documentos (o agente pode e deve encontrar qualquer norma).

from collections import Counter

DATASET_DIR = PROJ / 'dataset'
DATASET_DIR.mkdir(parents=True, exist_ok=True)

# Documentos de teste: temas que estudantes perguntam muito, com prazos/valores/condições claras.
# exercicios_domiciliares tem limites diferentes para graduação/mestrado/doutorado (bom teste de precisão).
DOCS_TESTE = ['trancamentos', 'ira_mp', 'exercicios_domiciliares', 'revisao_mencao', 'aluno_especial',
              'reintegracao', 'nome_social', 'transferencia_obrigatoria']

SPLIT_DOC = {c['doc_id']: ('teste' if c['doc_id'] in DOCS_TESTE else 'treino') for c in chunks}
assert set(DOCS_TESTE) <= set(SPLIT_DOC), f'doc_id inexistente em DOCS_TESTE: {set(DOCS_TESTE) - set(SPLIT_DOC)}'

cont = Counter((SPLIT_DOC[c['doc_id']], c['doc_id']) for c in chunks)
for split in ['teste', 'treino']:
    docs = sorted((d, n) for (s, d), n in cont.items() if s == split)
    print(f"{split.upper()}: {len(docs)} documentos, {sum(n for _, n in docs)} chunks")
    print('   ' + ', '.join(f'{d} ({n})' for d, n in docs))
