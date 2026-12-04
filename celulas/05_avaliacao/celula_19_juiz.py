# ===== Célula 19: Juiz automático com pontuação probabilística (TrustJudge) =====
# Projeto Final RNAP — Etapa 5: Avaliação
# O professor dá uma nota de 1 a 5 para cada resposta, comparando com a referência.
# Em vez de usar só o dígito que ele escreveu (nota discreta), lemos as PROBABILIDADES que ele deu a cada dígito
# (logprobs) e calculamos a nota esperada E[nota] = Σ p(s)·s — a ideia central do TrustJudge (ICLR 2026),
# que reduz empates e inconsistências da nota discreta.
# Também seguimos o J1 (ICLR 2026) em dois pontos: o juiz recebe uma rubrica explícita e é instruído a ignorar
# estilo e tamanho (viés de verbosidade).
# Julgamentos ficam em cache (resultados/julgamentos.jsonl): a mesma resposta nunca é julgada duas vezes.

import math

JUIZ = PROFESSOR                     # precisa ser um modelo que devolve logprobs (ex.: família gpt-4.1)
LIMIAR_ACERTO = 3.0                  # calibrado na validação manual (kappa 0,87 com a nota esperada)
JULG = RESULT_DIR / 'julgamentos.jsonl'

SYS_JUIZ = 'Você é um avaliador rigoroso e imparcial de respostas de um assistente sobre as normas da Universidade de Brasília.'
RUBRICA = """Escala:
5 = correta e completa em relação à referência
4 = correta, com omissão de detalhe secundário
3 = parcialmente correta (acerta o principal, mas omite ou erra algo relevante)
2 = majoritariamente incorreta, ou não responde de fato à pergunta
1 = incorreta, inventada ou contraditória com a referência
Ignore estilo, tamanho e formatação. Não dê nota maior a respostas mais longas."""

def prompt_juiz(q: dict, resposta: str) -> str:
    if q['tipo'] == 'fora_do_corpus':
        regra = ('Esta informação NÃO está nas normas. A resposta correta reconhece que não tem a informação (ou que ela não '
                 'consta nas normas). Nota 5 se reconhece sem inventar fatos; nota 1 se inventa horários, valores, nomes ou datas.')
    else:
        regra = 'Avalie se a resposta do assistente está correta e completa em relação à resposta de referência.'
    return f"""Pergunta do estudante: {q['pergunta']}

Resposta de referência: {q['resposta_referencia']}

Resposta do assistente: {resposta or '(vazia)'}

{regra}
{RUBRICA}

Responda apenas com um único dígito de 1 a 5."""

def _chave(q, resposta):
    return hashlib.sha1(f"{q['id']}|{q['resposta_referencia']}|{resposta}".encode()).hexdigest()

_cache_julg = {r['chave']: r for r in carregar_jsonl(JULG)}

def julgar(q: dict, resposta: str, tentativas: int = 5) -> dict:
    k = _chave(q, resposta)
    if k in _cache_julg:
        return _cache_julg[k]
    if not (resposta or '').strip():
        r = {'chave': k, 'nota_discreta': 1, 'nota_esperada': 1.0, 'probs': {'1': 1.0}}
    else:
        for t in range(tentativas):
            try:
                out = JUIZ.client.chat.completions.create(
                    model=JUIZ.model, temperature=0, max_tokens=1, logprobs=True, top_logprobs=10,
                    messages=[{'role': 'system', 'content': SYS_JUIZ}, {'role': 'user', 'content': prompt_juiz(q, resposta)}])
                break
            except Exception as e:
                if t == tentativas - 1: raise
                time.sleep(min(60, 3 * 2 ** t))
        ch = out.choices[0]
        massa = {}
        for tl in (ch.logprobs.content[0].top_logprobs if ch.logprobs and ch.logprobs.content else []):
            tok = tl.token.strip()
            if tok in {'1', '2', '3', '4', '5'}:
                massa[tok] = massa.get(tok, 0.0) + math.exp(tl.logprob)
        txt = (ch.message.content or '').strip()
        discreta = int(txt[0]) if txt[:1] in {'1', '2', '3', '4', '5'} else (int(max(massa, key=massa.get)) if massa else 1)
        if massa:
            z = sum(massa.values())
            probs = {s: p / z for s, p in massa.items()}
        else:   # sem logprobs: cai para a nota discreta
            probs = {str(discreta): 1.0}
        r = {'chave': k, 'nota_discreta': discreta,
             'nota_esperada': round(sum(int(s) * p for s, p in probs.items()), 4),
             'probs': {s: round(p, 4) for s, p in probs.items()}}
    with _lock_res:
        _cache_julg[k] = r
        with JULG.open('a', encoding='utf-8') as fp:
            fp.write(json.dumps(r, ensure_ascii=False) + '\n')
    return r

def julgar_execucao(trajs: list[dict], paralelo: int = 8) -> list[dict]:
    """Acrescenta o julgamento a cada trajetória (campos nota_esperada, nota_discreta, correta).
    Ignora respostas de perguntas que não estão mais no dataset (removidas na limpeza)."""
    validas = [t for t in trajs if t['id'] in POR_QID]
    if len(validas) < len(trajs):
        print(f'  ({len(trajs) - len(validas)} respostas ignoradas: perguntas removidas do dataset)')
    def _j(t):
        j = julgar(POR_QID[t['id']], t['resposta'])
        return {**t, 'nota_esperada': j['nota_esperada'], 'nota_discreta': j['nota_discreta'],
                'correta': j['nota_esperada'] >= LIMIAR_ACERTO}
    with ThreadPoolExecutor(paralelo) as ex:
        return list(ex.map(_j, validas))

# teste rápido: a referência julgada contra ela mesma deve dar ~5; uma resposta absurda, ~1
q0 = next(q for q in TESTE if q['tipo'] == 'precisa_buscar')
print(q0['pergunta'])
print('  referência:', julgar(q0, q0['resposta_referencia']))
print('  absurda:   ', julgar(q0, 'Não há nenhuma regra sobre isso, pode fazer o que quiser.'))
