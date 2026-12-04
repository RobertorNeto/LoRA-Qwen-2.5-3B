# ===== Célula 4: 4. Extração e normalização =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

import re
import unicodedata
import pymupdf

MIN_CHARS_PAGINA = 40   # menos que isso: página sem texto (provável PDF escaneado)

CHAR_MAP = {
    'Ɵ': 'ti', 'ɵ': 'ti',                                   # Ɵ ɵ (SEI)
    'ﬀ': 'ff', 'ﬁ': 'fi', 'ﬂ': 'fl', 'ﬃ': 'ffi', 'ﬄ': 'ffl', 'ﬅ': 'st', 'ﬆ': 'st',
    '­': '', '​': '', ' ': ' ',
    '–': '-', '—': '-', '“': '"', '”': '"', '‘': "'", '’': "'",
}

RUIDO = [re.compile(p, re.IGNORECASE) for p in [
    r'^Resolu[çc][ãa]o\s+d[oa]\s+\w+.*SEI\s+[\d./-]+\s*/\s*pg\.?\s*\d*$',
    r'^SEI\s+[\d./-]+.*$',
    r'^Refer[êe]ncia:\s*Processo\s+n.*$',
    r'^Boletim de Atos Oficiais.*$',
    r'^Documento assinado eletronicamente.*$',
    r'^A autenticidade deste documento pode ser conferida.*$',
    r'^.*sei\.unb\.br/sei/controlador_externo.*$',
    r'^.*c[óo]digo verificador.*$',
    r'^.*c[óo]digo CRC.*$',
    r'^P[áa]gina\s+\d+\s+de\s+\d+$',
    r'^-?\s*\d{1,3}\s*-?$',
]]

# padrão de início de artigo, usado também para não apagar "Art." repetidos
# Início de artigo: "Art. 5º O ...", "Art. 10. A ...", "Artigo 2º - Fica ...".
# Sensível a maiúsculas e exige que o texto depois do número comece com maiúscula:
# assim referências como "art. 30 deste Regimento" ou "Art. 44 da Lei nº 9.394"
# no começo de uma linha quebrada NÃO viram artigos falsos.
ARTIGO_RE = re.compile(r'^\s*Art(?:igo|\.)?\s*(\d+)\s*(?:[º°o]|\.)?\s*[-–.:]?\s*(?=[A-ZÀ-Ý"“]|$)')

def extrair_paginas(pdf: Path) -> list[str]:
    with pymupdf.open(pdf) as d:
        return [p.get_text('text') for p in d]

def limpar_chars(t: str) -> str:
    for k, v in CHAR_MAP.items():
        t = t.replace(k, v)
    return unicodedata.normalize('NFC', t)   # NFC (não NFKC) preserva "º" e "ª"

def linhas_repetidas(pages: list[str], ratio=0.5) -> set[str]:
    if len(pages) < 3: return set()
    cont = {}
    for p in pages:
        for ln in {l.strip() for l in p.splitlines() if l.strip()}:
            cont[ln] = cont.get(ln, 0) + 1
    return {l for l, c in cont.items() if c / len(pages) >= ratio and len(l) > 3 and not ARTIGO_RE.match(l)}

def normalizar_pagina(t: str, remover: set[str]) -> str:
    out = []
    for ln in t.splitlines():
        s = re.sub(r'[ \t]+', ' ', ln).strip()
        out.append('' if (not s or s in remover or any(r.match(s) for r in RUIDO)) else s)
    t = '\n'.join(out)
    t = re.sub(r'(\w)-\n(\w)', r'\1\2', t)      # "matrí-\ncula" -> "matrícula"
    # OCR de página escaneada deixa "sujeira" da margem antes do artigo: "i/Art. 4º", "() Art. 8º", "| Art. 9º", "IA Art. 15".
    # Remove até 2 letras/símbolos soltos antes de "Art. N", só quando a linha é de fato início de artigo
    # (texto em maiúscula depois do número), para não estragar referências como "o Art. 7º desta Resolução".
    t = re.sub(r'(?m)^[^\w\n]{0,4}(?:[A-Za-z]{1,2}[^\w\n]{0,3})?[ \t]*'
               r'(Art(?:igo|\.)?\s*\d+\s*(?:[º°o]|\.)?\s*[-–.:]?\s*[A-ZÀ-Ý"“])', r'\1', t)
    # ordinal escrito com a letra "o": "Art. 1o" / "§ 2o" -> "Art. 1º" / "§ 2º"
    t = re.sub(r'((?:Art\.?|§)\s*\d+)o\b', r'\1º', t)
    # OCR antigo lê o "º" do artigo como "Q": "Art.1Q A matrícula" -> "Art. 1º A matrícula"
    t = re.sub(r'(?m)^(\s*Art)\.?\s*(\d{1,2})Q(?=\s)', r'\1. \2º', t)
    return re.sub(r'\n{3,}', '\n\n', t).strip()

def ocr_paginas(pdf: Path, cache_dir: Path, dpi: int = 300, lang: str = 'por') -> list[str]:
    """OCR página a página: o PyMuPDF renderiza cada página como imagem e o tesseract lê o texto.
    O resultado fica em cache (cache_dir/<pdf>.ocr.json), então o OCR só roda uma vez por PDF."""
    import json, subprocess, tempfile
    cache = cache_dir / f'{pdf.stem}.ocr.json'
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    cache_dir.mkdir(parents=True, exist_ok=True)
    pages = []
    with pymupdf.open(pdf) as d, tempfile.TemporaryDirectory() as tmp:
        for i, page in enumerate(d):
            img = Path(tmp) / f'p{i}.png'
            page.get_pixmap(dpi=dpi).save(img)
            r = subprocess.run(['tesseract', str(img), 'stdout', '-l', lang, '--psm', '6'],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f'tesseract falhou em {pdf.name}, pág. {i+1}: {r.stderr[:300]}')
            pages.append(r.stdout)
            print(f'  OCR {pdf.name}: página {i+1}/{len(d)}')
    cache.write_text(json.dumps(pages, ensure_ascii=False), encoding='utf-8')
    return pages

def texto_limpo(pdf: Path, ocr: bool = False, cache_dir: Path | None = None) -> tuple[list[str], dict]:
    pages = ocr_paginas(pdf, cache_dir) if ocr else extrair_paginas(pdf)
    vazias = sum(len(p.strip()) < MIN_CHARS_PAGINA for p in pages)
    pages = [limpar_chars(p) for p in pages]
    rem = linhas_repetidas(pages)
    pages = [normalizar_pagina(p, rem) for p in pages]
    return pages, {'paginas': len(pages), 'paginas_sem_texto': vazias, 'linhas_repetidas_removidas': len(rem), 'ocr': ocr}
