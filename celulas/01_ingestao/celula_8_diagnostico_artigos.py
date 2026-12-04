# ===== Célula 8: Diagnóstico de artigos (opcional) =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus
# Mostra, para um documento, toda linha que menciona "Art." e se ela foi reconhecida
# como início de artigo (✓) ou não (·). Use quando aparecer "artigos ausentes" nos avisos.
# Também lista as linhas reconhecidas como divisões do documento (ex.: ESTATUTO / REGIMENTO GERAL).

DOC = 'aluno_especial'   # troque pelo id do documento (nome do PDF sem .pdf)
MAX_LINHAS = 80

txt = (OUT_DIR / 'textos' / f'{DOC}.txt').read_text(encoding='utf-8')
mostradas = 0
for ln in txt.splitlines():
    s = ln.strip()
    if PARTE_RE.match(s):
        print(f'[PARTE] {s}')
    elif re.search(r'\bart(igo|\.)?\s*\d', s, re.IGNORECASE):
        print(f"{'✓' if ARTIGO_RE.match(s) else '·'}  {s[:130]}")
        mostradas += 1
        if mostradas >= MAX_LINHAS:
            print('...'); break
