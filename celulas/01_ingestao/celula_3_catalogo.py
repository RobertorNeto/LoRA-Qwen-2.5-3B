# ===== Célula 3: Catálogo do corpus =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus
#
# Uma linha por PDF: nome do arquivo -> (título oficial, tema, nível).
# - título: usado nas citações ("Resolução CEPE nº 93/2018, Art. 3º")
# - tema:   entra no prefixo de contexto do chunk (ajuda o retrieval)
# - nível:  'graduacao', 'institucional' ou 'pos_graduacao' (o distrator)
# O id do documento é o nome do arquivo sem ".pdf" (ex.: "trancamentos").
# Fonte oficial dos PDFs: https://saa.unb.br/legislacao-de-graduacao/

CATALOGO = {
    'trancamentos.pdf':                         ('Resolução CEPE nº 93/2018',   'Trancamentos', 'graduacao'),
    'desligamento.pdf':                         ('Resolução CEPE nº 41/2004',   'Orientação acadêmica e condições de desligamento', 'graduacao'),
    'ira_mp.pdf':                               ('Resolução CEG nº 0001/2020',  'IRA e Média Ponderada', 'graduacao'),
    'aproveitamento_estudos.pdf':               ('Resolução CEPE nº 0123/2023', 'Aproveitamento de estudos e dispensa de disciplinas', 'graduacao'),
    'aproveitamento_estudos_procedimentos.pdf': ('Instrução CEG nº 0002/2023',  'Aproveitamento de estudos (procedimentos)', 'graduacao'),
    'confirmacao_curso.pdf':                    ('Resolução CEG nº 0006/2025',  'Confirmação de curso', 'graduacao'),
    'exercicios_domiciliares.pdf':              ('Resolução CEPE nº 0189/2025', 'Exercícios domiciliares', 'graduacao'),
    'reintegracao.pdf':                         ('Instrução CEG nº 001/2023',   'Reintegração', 'graduacao'),
    'revisao_mencao.pdf':                       ('Resolução CEPE nº 006/1986',  'Revisão de menção', 'graduacao'),
    'transferencia_obrigatoria.pdf':            ('Resolução CEPE nº 122/2022',  'Transferência obrigatória', 'graduacao'),
    'aluno_especial.pdf':                       ('Resolução CEPE nº 123/2002',  'Admissão de aluno especial', 'graduacao'),
    'distribuicao_vagas.pdf':                   ('Resolução CEPE nº 0130/2026', 'Distribuição de vagas', 'graduacao'),
    'outorga_antecipada.pdf':                   ('Resolução CEG nº 02/2008',    'Outorga antecipada de grau', 'graduacao'),
    'nome_social.pdf':                          ('Resolução CAD nº 0054/2017',  'Nome social', 'graduacao'),
    'aluno_refugiado.pdf':                      ('Resolução CEPE nº 64/2007',   'Admissão de aluno refugiado', 'graduacao'),
    'pibid.pdf':                                ('Resolução CEG nº 001/2026',   'Aproveitamento de horas do PIBID', 'graduacao'),
    'estagios.pdf':                             ('Resolução CEPE nº 0104/2021', 'Regulamento Geral de Estágios de Graduação', 'graduacao'),
    'estatuto_regimento.pdf':                   ('Estatuto e Regimento Geral da UnB', 'Estatuto e Regimento Geral', 'institucional'),
    'pos_graduacao_stricto_sensu.pdf':          ('Resolução CEPE nº 0235/2026', 'Programas de pós-graduação stricto sensu', 'pos_graduacao'),
}

# Nome das partes de documentos com mais de uma numeração de artigos.
# O chunking detecta a troca de parte quando a numeração volta ao Art. 1; se não acha o título,
# chama de "PARTE 2", "PARTE 3"... Aqui damos o nome certo.
NOMES_PARTES = {
    'estatuto_regimento': {'ESTATUTO': 'ESTATUTO', 'PARTE 2': 'REGIMENTO GERAL'},
}

def identificar(pdf):
    """Devolve os metadados do PDF (ou None se ele não estiver no catálogo)."""
    if pdf.name not in CATALOGO:
        return None, []
    titulo, tema, nivel = CATALOGO[pdf.name]
    return {'id': pdf.stem, 'titulo': titulo, 'tema': tema, 'nivel': nivel, 'fonte': None}, []

reconhecidos = [p.name for p in pdfs if p.name in CATALOGO]
fora = [p.name for p in pdfs if p.name not in CATALOGO]
faltando = [n for n in CATALOGO if not (PDF_DIR / n).exists()]

print(f'Reconhecidos: {len(reconhecidos)}/{len(pdfs)}')
for n in fora:
    print(f'  ??? {n}  (fora do catálogo: renomeie ou adicione uma linha acima)')
print('Do catálogo, sem PDF na pasta:', faltando or 'nenhum')
