# ===== Célula 18: Executor de experimentos =====
# Projeto Final RNAP — Etapa 5: Avaliação
# Roda uma configuração (E0, E1, E2, ...) sobre uma lista de perguntas e salva em resultados/<nome>.jsonl.
# Se cair no meio, rode de novo: continua de onde parou (pula ids já salvos).

import hashlib, threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

RESULT_DIR = PROJ / 'resultados'
RESULT_DIR.mkdir(exist_ok=True)
_lock_res = threading.Lock()

def carregar_jsonl(caminho):
    return [json.loads(l) for l in Path(caminho).read_text(encoding='utf-8').splitlines() if l.strip()] if Path(caminho).exists() else []

def executar_config(nome: str, fn, perguntas: list[dict], paralelo: int = 8) -> list[dict]:
    """fn(pergunta_texto) -> trajetória. Ex.: executar_config('E2_seed0', lambda p: rodar_agente(p, LOCAL, seed=0), teste)"""
    arq = RESULT_DIR / f'{nome}.jsonl'
    feitos = {r['id'] for r in carregar_jsonl(arq)}
    pend = [q for q in perguntas if q['id'] not in feitos]
    print(f'{nome}: {len(feitos)} já feitas, {len(pend)} pendentes')
    def _um(q):
        return {'id': q['id'], 'tipo': q['tipo'], 'execucao': nome, **fn(q['pergunta'])}
    erros = 0
    with ThreadPoolExecutor(paralelo) as ex:
        futs = [ex.submit(_um, q) for q in pend]
        for i, f in enumerate(as_completed(futs), 1):
            try:
                r = f.result()
                with _lock_res, arq.open('a', encoding='utf-8') as fp:
                    fp.write(json.dumps(r, ensure_ascii=False) + '\n')
            except Exception as e:
                erros += 1
                if erros <= 3: print('  erro:', str(e)[:150])
            if i % 25 == 0 or i == len(pend):
                print(f'  {i}/{len(pend)} | erros: {erros}')
    return carregar_jsonl(arq)

perguntas = carregar_jsonl(DATASET_DIR / 'perguntas.jsonl')
TESTE = [q for q in perguntas if q['split'] == 'teste']
POR_QID = {q['id']: q for q in perguntas}
print(f'Teste: {len(TESTE)} perguntas | {Counter(q["tipo"] for q in TESTE)}')
