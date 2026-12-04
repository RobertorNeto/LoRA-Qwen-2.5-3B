# ===== Célula 9: Loop do agente (E2, E3 e E4 usam esta mesma função) =====
# Projeto Final RNAP — Etapa 3: Agente
# O modelo decide a cada passo: buscar, ler um artigo, calcular ou responder.
# Devolve a trajetória completa: passos, contagem de buscas, latência, tokens e as mensagens
# (as mensagens serão usadas como dados de treino do LoRA na Etapa 7).

import re, time

SYSTEM_AGENTE = """Você é um assistente que tira dúvidas de estudantes sobre as normas da Universidade de Brasília (UnB).
Você tem ferramentas para consultar as normas oficiais (resoluções, estatuto e regimento geral).

Como agir:
- Use buscar_documentos somente quando a resposta depender de uma regra, prazo, valor ou procedimento específico da UnB. Para perguntas de conhecimento geral, ou que você sabe responder com segurança sem as normas, responda direto, sem buscar.
- Se a busca não trouxer o necessário, reformule a consulta ou use ler_trecho para abrir um artigo citado ou cortado.
- Confira se a norma encontrada é do nível certo (graduação ou pós-graduação) para a pergunta.
- Use calcular para qualquer conta.
- Responda de forma curta (até 5 frases), em texto simples, sem LaTeX e sem markdown.
- Termine SEMPRE chamando responder, com a resposta em português e as citações (doc_id e artigo) dos trechos que sustentam a resposta. Se a informação não estiver nas normas, diga isso na resposta e deixe as citações vazias."""

_JSON = json.JSONDecoder()
CHAMADA_NO_TEXTO_RE = re.compile(r'buscar[_ ]documentos|ler[_ ]trecho|\bcalcular\s*[{(]|<tool_call>|\bresponder\s*[{(]|^\s*(buscar|pesquisar|consultar)\b', re.IGNORECASE)

def _responder_no_texto(txt: str):
    """Recupera a resposta quando o modelo ESCREVE a chamada de responder como texto
    (ex.: 'Responder {"resposta": ..., "citacoes": [...]}' ou '<tool_call>{"name": "responder", ...}</tool_call>').
    Testa cada '{' do texto, para não confundir com chaves de LaTeX ou de outro trecho."""
    achado = None
    for i, ch in enumerate(txt):
        if ch != '{':
            continue
        try:
            j, _ = _JSON.raw_decode(txt[i:])
        except Exception:
            continue
        if isinstance(j, dict) and isinstance(j.get('arguments'), dict):   # formato {"name": ..., "arguments": {...}}
            j = j['arguments']
        if isinstance(j, dict) and 'resposta' in j and str(j['resposta']).strip():
            cit = j.get('citacoes') or []
            achado = {'resposta': str(j['resposta']).strip(), 'citacoes': cit if isinstance(cit, list) else [cit]}
    return achado   # o último JSON válido com "resposta" (a resposta final)

def _tool_calls_dict(m, passo):
    return [{'id': tc.id or f'call_{passo}_{j}', 'type': 'function',
             'function': {'name': tc.function.name, 'arguments': tc.function.arguments or '{}'}}
            for j, tc in enumerate(m.tool_calls or [])]

def _chamar(llm, msgs, temperature, seed, max_tokens=800, tools=TOOLS):
    kw = {'seed': seed} if seed is not None else {}
    return llm.client.chat.completions.create(model=llm.model, messages=msgs, tools=tools, tool_choice='auto',
                                              temperature=temperature, max_tokens=max_tokens, **kw)

def rodar_agente(pergunta: str, llm: LLM, max_passos: int = 6, temperature: float = 0.0, seed: int | None = 0,
                 system: str = SYSTEM_AGENTE) -> dict:
    msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': pergunta}]
    passos, final = [], None
    tok_in = tok_out = n_chamadas = 0
    t0 = time.time()

    for passo in range(max_passos + 1):
        if passo == max_passos:   # limite atingido: pede a resposta final
            msgs.append({'role': 'user', 'content': 'Limite de passos atingido. Chame responder agora com a melhor resposta possível.'})
        r = _chamar(llm, msgs, temperature, seed)
        n_chamadas += 1
        if r.usage:
            tok_in += r.usage.prompt_tokens or 0
            tok_out += r.usage.completion_tokens or 0
        m = r.choices[0].message

        if not m.tool_calls:   # respondeu em texto livre, sem chamar responder
            msgs.append({'role': 'assistant', 'content': m.content or ''})
            rec = _responder_no_texto(m.content or '')
            if rec:   # tentou chamar responder, mas escreveu como texto
                final = {**rec, 'com_responder': False, 'formato': 'json_no_texto'}
            else:
                txt = (m.content or '').strip()
                # escreveu uma chamada de ferramenta como texto (ex.: "Buscar documentos sobre ..."): decidiu agir, errou o formato
                fmt = 'chamada_no_texto' if CHAMADA_NO_TEXTO_RE.search(txt) else 'texto_livre'
                final = {'resposta': txt, 'citacoes': [], 'com_responder': False, 'formato': fmt}
            break

        tcs = _tool_calls_dict(m, passo)
        msgs.append({'role': 'assistant', 'content': m.content or '', 'tool_calls': tcs})
        for tc in tcs:
            nome = tc['function']['name']
            try:
                args = json.loads(tc['function']['arguments'] or '{}')
                if not isinstance(args, dict): raise ValueError
            except Exception:
                args = None
            if nome == 'responder' and args is not None:
                cit = args.get('citacoes') or []
                final = {'resposta': str(args.get('resposta', '')).strip(),
                         'citacoes': cit if isinstance(cit, list) else [cit], 'com_responder': True, 'formato': 'ferramenta'}
                break
            if args is None:
                saida, meta = f'Erro: argumentos inválidos para {nome} (use JSON).', {'erro': 'json'}
            else:
                saida, meta = executar_ferramenta(nome, args)
            passos.append({'passo': passo, 'ferramenta': nome, 'args': args, **meta})
            msgs.append({'role': 'tool', 'tool_call_id': tc['id'], 'content': saida})
        if final:
            break

    if final is None:
        final = {'resposta': '', 'citacoes': [], 'com_responder': False, 'formato': 'sem_resposta'}
    return {
        'config': llm.nome, 'modo': 'agente', 'pergunta': pergunta, **final,
        'passos': passos,
        'n_buscas': sum(p['ferramenta'] == 'buscar_documentos' for p in passos),
        'n_leituras': sum(p['ferramenta'] == 'ler_trecho' for p in passos),
        'n_calculos': sum(p['ferramenta'] == 'calcular' for p in passos),
        'n_chamadas_llm': n_chamadas, 'latencia_s': round(time.time() - t0, 2),
        'tokens_entrada': tok_in, 'tokens_saida': tok_out, 'mensagens': msgs,
    }

def mostrar(t: dict, max_chars: int = 300):
    print(f"[{t['config']} | {t['modo']}] {t['pergunta']}")
    for p in t['passos']:
        alvo = p['args'] if p['ferramenta'] != 'buscar_documentos' else {'consulta': p['args'].get('consulta')}
        ach = f" -> {len(p.get('chunk_ids', []))} trechos" if 'chunk_ids' in p else ''
        print(f"   • {p['ferramenta']}({alvo}){ach}")
    print(f"   = {t['resposta'][:max_chars]}")
    print(f"   formato: {t.get('formato', '-')} | citações: {t['citacoes']} | buscas: {t['n_buscas']} | chamadas LLM: {t['n_chamadas_llm']} | "
          f"{t['latencia_s']}s | tokens: {t['tokens_entrada']}+{t['tokens_saida']}")
