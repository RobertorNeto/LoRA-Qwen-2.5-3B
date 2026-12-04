# ===== Célula 2b: Renomear os PDFs para nomes curtos (rodar UMA vez) =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus
# Troca os nomes originais pelos nomes curtos usados no catálogo (célula 3).
# Pode rodar de novo sem problema: o que já foi renomeado é ignorado.

NOMES_CURTOS = {
    'CEPE-93-2018-Trancamentos.pdf':                                   'trancamentos.pdf',
    'CEPE-41-2004-Orientacao-academica-e-condicoes-de-desligamento.pdf': 'desligamento.pdf',
    'CEG-0001-2020-Define-IRA-e-MP.pdf':                               'ira_mp.pdf',
    'CEPE-0123-2023-Aproveitamento-de-Estudos.pdf':                    'aproveitamento_estudos.pdf',
    'CEG-0002-2023-Aproveitamento-de-Estudos.pdf':                     'aproveitamento_estudos_procedimentos.pdf',
    'CEG-0006-2025-Confirmacao-de-Curso.pdf':                          'confirmacao_curso.pdf',
    'CEPE-0189-2025-Exercicios-Domiciliares.pdf':                      'exercicios_domiciliares.pdf',
    'CEG-0001-2023-Reintegracao.pdf':                                  'reintegracao.pdf',
    'CEPE-006-1986-Revisao-de-Mencao.pdf':                             'revisao_mencao.pdf',
    'CEPE-122-2022-Transferencia-Obrigatoria.pdf':                     'transferencia_obrigatoria.pdf',
    'CEPE-123-2002-Aluno-Especial.pdf':                                'aluno_especial.pdf',
    'CEPE-0130-2026-Distribuicao-de-Vagas.pdf':                        'distribuicao_vagas.pdf',
    'CEG-02-2008-Outorga-Antecipada.pdf':                              'outorga_antecipada.pdf',
    'CAD-0054-2017-Nome-Social.pdf':                                   'nome_social.pdf',
    'CEPE-64-2007-Aluno-Refugiado.pdf':                                'aluno_refugiado.pdf',
    'CEG-001-2026-aproveitamento-PIBID.pdf':                           'pibid.pdf',
    'resolucao_cepe_0104_2021_estabelece_regulamento_geral_estaagios_graduacao_unb.pdf': 'estagios.pdf',
    'Estatuto_e_Regimento_Geral_UnB.pdf':                              'estatuto_regimento.pdf',
    'CEPE-0235-2026-Regulamentacao-dos-programas-stricto-sensu.pdf':   'pos_graduacao_stricto_sensu.pdf',
}

for original, curto in NOMES_CURTOS.items():
    src, dst = PDF_DIR / original, PDF_DIR / curto
    if src.exists() and not dst.exists():
        src.rename(dst)
        print(f'ok  {original}  ->  {curto}')

pdfs = sorted(PDF_DIR.glob('*.pdf'))   # atualiza a lista usada nas próximas células
print(f'\n{len(pdfs)} PDFs na pasta:')
for p in pdfs: print(' ', p.name)
