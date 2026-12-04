# ===== Célula 5: 5. Chunking por artigo =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

from dataclasses import dataclass, field

CAPITULO_RE = re.compile(r'^\s*(CAP[ÍI]TULO|T[ÍI]TULO|SE[ÇC][ÃA]O)\s+([IVXLCDM\d]+)\b.*$', re.IGNORECASE)
# Divisões grandes do documento (ex.: Estatuto x Regimento Geral). Só linhas inteiras em maiúsculas,
# para não confundir com frases como "Estatuto e, subsidiariamente, pelo Regimento Geral".
PARTE_RE    = re.compile(r'^(ESTATUTO|REGIMENTO GERAL)(\s+DA\s+UNIVERSIDADE\s+DE\s+BRAS[ÍI]LIA)?$|^ANEXO(\s+[IVXLC\d]+)?$')
UNIDADE_RE  = re.compile(r'^\s*(§|Par[áa]grafo [úu]nico|[IVXLCDM]+\s*[-–.)]|[a-z]\))', re.IGNORECASE)

@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    titulo: str
    tema: str
    nivel: str
    fonte: str
    arquivo: str
    parte: str | None
    capitulo: str | None
    artigo: int | None
    sub: int
    pagina_inicio: int
    texto: str
    texto_indexado: str
    n_chars: int = field(init=False)
    def __post_init__(self): self.n_chars = len(self.texto)

# OCR de PDFs antigos lê o "º" como "2" ou "9": "Art. 22" (= Art. 2º), "Art. 39" (= 3º), "Art. 102" (= 10º).
# Só corrige quando o número lido não segue a sequência e, sem o último dígito, vira exatamente o próximo artigo.
ARTIGO_NUM_RE = re.compile(r'^\s*Art(?:igo|\.)?\s*\d+\s*(?:[º°o]|\.)?\s*[-–.:]?\s*')

def corrigir_ordinal_ocr(n: int, anterior: int) -> int:
    esperado = anterior + 1
    s = str(n)
    if n != esperado and len(s) >= 2 and s[-1] in '29' and int(s[:-1]) == esperado:
        return esperado
    return n

def dividir_unidades(corpo: str) -> list[str]:
    us, cur = [], []
    for ln in corpo.splitlines():
        if UNIDADE_RE.match(ln) and cur:
            us.append('\n'.join(cur).strip()); cur = []
        cur.append(ln)
    if cur: us.append('\n'.join(cur).strip())
    return [reflow(u) for u in us if u]

def reflow(u: str) -> str:
    """Desfaz as quebras de linha do PDF dentro de uma unidade (caput, §, inciso):
    "Estabelece orientações sobre o\\naproveitamento\\nde\\nestudos" -> "Estabelece orientações sobre o aproveitamento de estudos"."""
    return re.sub(r'\s*\n\s*', ' ', u).strip()

def empacotar(us: list[str], max_chars=MAX_CHARS, overlap=OVERLAP_UNITS) -> list[str]:
    partes, cur = [], []
    for u in us:
        while len(u) > max_chars:                   # unidade gigante: corta em fim de frase
            cut = u.rfind('. ', 0, max_chars)
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            pedaco, u = u[:cut].strip(), u[cut:].strip()
            if cur:
                partes.append(cur); cur = cur[-overlap:] if overlap else []
            partes.append(cur + [pedaco]); cur = []
        if cur and len('\n'.join(cur + [u])) > max_chars:
            partes.append(cur); cur = cur[-overlap:] if overlap else []
        cur.append(u)
    if cur: partes.append(cur)
    return ['\n'.join(p).strip() for p in partes if p]

def chunkar(doc: dict, arquivo: str, pages: list[str]) -> tuple[list[Chunk], dict]:
    blocos, parte, cap, cap_pendente = [], None, None, False
    ultimo = {}   # último nº de artigo visto em cada parte do documento
    candidato_parte, n_partes, titulo_pendente = None, 0, False   # último título com ESTATUTO/REGIMENTO/ANEXO
    cur = {'artigo': None, 'parte': None, 'capitulo': None, 'pagina': 1, 'linhas': []}
    for pg, page in enumerate(pages, start=1):
        for ln in page.splitlines():
            s = ln.strip()
            if PARTE_RE.match(s):
                parte, cap = s.upper(), None
            # títulos de parte (ex.: "REGIMENTO GERAL DA" + "UNIVERSIDADE DE BRASÍLIA" em duas linhas)
            # viram metadado e não entram no texto do artigo anterior
            if not cap_pendente and s.isupper() and len(s) < 120 and re.search(r'ESTATUTO|REGIMENTO|ANEXO', s):
                candidato_parte, titulo_pendente = s, True
                continue
            if titulo_pendente and s.isupper() and len(s) < 120 and not ARTIGO_RE.match(s) and not CAPITULO_RE.match(s):
                candidato_parte = f'{candidato_parte} {s}'
                if PARTE_RE.match(candidato_parte): parte = candidato_parte
                continue
            titulo_pendente = False
            if CAPITULO_RE.match(s) and len(s) < 150:
                cap, cap_pendente = s, True
                continue
            if cap_pendente and s and not ARTIGO_RE.match(s) and len(s) < 150 and s.isupper():
                cap, cap_pendente = f'{cap} - {s}', False   # título do capítulo na linha seguinte
                continue
            cap_pendente = False
            m = ARTIGO_RE.match(s)
            if m:
                if int(m.group(1)) == 1 and ultimo.get(parte, 0) > 1:
                    # a numeração recomeçou do Art. 1: começa uma nova parte do documento
                    # (ex.: depois do Estatuto vem o Regimento Geral, que também começa no Art. 1)
                    n_partes += 1
                    parte = candidato_parte if candidato_parte and candidato_parte != parte else f'PARTE {n_partes + 1}'
                n = corrigir_ordinal_ocr(int(m.group(1)), ultimo.get(parte, 0))
                if n != int(m.group(1)):   # reescreve "Art. 22" -> "Art. 2º" no texto também
                    ln = ARTIGO_NUM_RE.sub(f'Art. {n}º ', s, count=1)
                ultimo[parte] = n
                if cur['linhas']: blocos.append(cur)
                cur = {'artigo': n, 'parte': parte, 'capitulo': cap, 'pagina': pg, 'linhas': [ln]}
            else:
                cur['linhas'].append(ln)
    if cur['linhas']: blocos.append(cur)

    n_art = sum(b['artigo'] is not None for b in blocos)
    chunks = []
    for bi, b in enumerate(blocos):
        corpo = '\n'.join(b['linhas']).strip()
        if not corpo or (b['artigo'] is None and n_art > 0 and len(corpo) < 30):
            continue
        us = dividir_unidades(corpo) if b['artigo'] is not None else [reflow(u) for u in corpo.split('\n\n') if u.strip()]
        for si, pedaco in enumerate(empacotar(us)):
            rotulo = f"Art. {b['artigo']}" if b['artigo'] is not None else 'Preâmbulo/Ementa'
            nome_parte = NOMES_PARTES.get(doc['id'], {}).get(b['parte'], b['parte'])
            ctx = ' — '.join(x for x in [doc['titulo'], doc['tema'], nome_parte, b['capitulo'], rotulo] if x)
            chunks.append(Chunk(
                chunk_id=f"{doc['id']}::b{bi:03d}::s{si}", doc_id=doc['id'], titulo=doc['titulo'], tema=doc['tema'],
                nivel=doc['nivel'], fonte=doc['fonte'], arquivo=arquivo, parte=nome_parte, capitulo=b['capitulo'],
                artigo=b['artigo'], sub=si, pagina_inicio=b['pagina'], texto=pedaco, texto_indexado=f'[{ctx}]\n{pedaco}'))

    # conferência: artigos ausentes na numeração (por parte do documento)
    lacunas, por_parte = {}, {}
    for b in blocos:
        if b['artigo'] is not None: por_parte.setdefault(b['parte'] or '-', []).append(b['artigo'])
    for p, arts in por_parte.items():
        vistos = set(arts)
        falt = [n for n in range(1, max(vistos) + 1) if n not in vistos]
        if falt: lacunas[p] = falt[:30]
    return chunks, {'artigos': n_art, 'chunks': len(chunks), 'lacunas_artigos': lacunas}
