# ===== Célula 6: 6. Executar a ingestão =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

import json, hashlib
from dataclasses import asdict
from datetime import datetime, timedelta, timezone

BRT = timezone(timedelta(hours=-3))
def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

manifesto, todos_chunks, stats_docs, avisos = [], [], {}, []

for pdf in pdfs:
    doc, _ = identificar(pdf)
    if doc is None:   # PDF fora do catálogo: processa com metadados genéricos
        doc = {'id': re.sub(r'\W+', '_', pdf.stem.lower()).strip('_'), 'titulo': pdf.stem,
               'tema': 'não catalogado', 'nivel': 'desconhecido', 'fonte': None}
        avisos.append(f'{pdf.name}: fora do catálogo — metadados genéricos')

    pages, st = texto_limpo(pdf)
    if pages and st['paginas_sem_texto'] / st['paginas'] > 0.5 and USAR_OCR:
        pages, st = texto_limpo(pdf, ocr=True, cache_dir=OUT_DIR / 'ocr')   # PDF escaneado: OCR com tesseract
    if pages and st['paginas_sem_texto'] / st['paginas'] > 0.5:
        avisos.append(f"{doc['id']}: {st['paginas_sem_texto']}/{st['paginas']} páginas sem texto — PDF escaneado? (use USAR_OCR = True)")
        continue

    (OUT_DIR / 'textos' / f"{doc['id']}.txt").write_text(
        '\n\n'.join(f'<<< página {i} >>>\n{p}' for i, p in enumerate(pages, 1)), encoding='utf-8')

    chunks, cs = chunkar(doc, pdf.name, pages)
    st.update(cs)
    if cs['artigos'] == 0:
        avisos.append(f"{doc['id']}: nenhum 'Art.' encontrado — chunks por parágrafo")
    if cs['lacunas_artigos']:
        avisos.append(f"{doc['id']}: artigos ausentes {cs['lacunas_artigos']} — confira processado/textos/{doc['id']}.txt")

    stats_docs[doc['id']] = st
    todos_chunks.extend(chunks)
    manifesto.append({**{k: doc[k] for k in ['id', 'titulo', 'tema', 'nivel', 'fonte']},
                      'arquivo': pdf.name, 'sha256': sha256(pdf),
                      'modificado_no_drive': datetime.fromtimestamp(pdf.stat().st_mtime, BRT).isoformat(timespec='seconds')})

with (OUT_DIR / 'chunks.jsonl').open('w', encoding='utf-8') as f:
    for c in todos_chunks:
        f.write(json.dumps(asdict(c), ensure_ascii=False) + '\n')
(OUT_DIR / 'manifest.json').write_text(json.dumps(manifesto, ensure_ascii=False, indent=2), encoding='utf-8')

tam = sorted(c.n_chars for c in todos_chunks) or [0]
resumo = {'documentos': len(stats_docs), 'chunks': len(todos_chunks), 'chars_mediana': tam[len(tam)//2],
          'chars_p95': tam[int(0.95 * (len(tam) - 1))], 'chars_max': tam[-1],
          'gerado_em': datetime.now(BRT).isoformat(timespec='seconds')}
(OUT_DIR / 'ingest_report.json').write_text(
    json.dumps({'resumo': resumo, 'documentos': stats_docs, 'avisos': avisos}, ensure_ascii=False, indent=2), encoding='utf-8')

print('Resumo:', resumo)
print('\nAvisos:' if avisos else '\nSem avisos.')
for a in avisos: print('  -', a)
