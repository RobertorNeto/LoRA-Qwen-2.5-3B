# ===== Célula 2: 2. Configuração =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

from pathlib import Path

PROJ    = Path('/content/drive/MyDrive/ProjetoFinalRNAP_UnB2026')
PDF_DIR = PROJ                 # onde estão os PDFs hoje
OUT_DIR = PROJ / 'processado'  # saídas: textos limpos, chunks, manifesto, relatório

MAX_CHARS = 2400     # tamanho máximo do chunk (~600 tokens em português)
OVERLAP_UNITS = 1    # nº de parágrafos/incisos repetidos entre partes de um artigo longo
USAR_OCR = True      # aplica OCR (tesseract) só nos PDFs sem texto; os demais não são afetados

(OUT_DIR / 'textos').mkdir(parents=True, exist_ok=True)
pdfs = sorted(PDF_DIR.glob('*.pdf'))
print(f'{len(pdfs)} PDFs em {PDF_DIR}')
for p in pdfs: print(' ', p.name)
