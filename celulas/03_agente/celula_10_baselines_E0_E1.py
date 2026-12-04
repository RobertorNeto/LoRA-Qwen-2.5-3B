# ===== Célula 10: Baselines sem agente (E0 e E1) =====
# Projeto Final RNAP — Etapa 3: Agente
# E0: o modelo responde de memória, sem nenhuma busca.
# E1: RAG clássico — sempre busca os k trechos mais parecidos com a pergunta e responde numa única chamada.
# Mesmo formato de saída do agente, para a avaliação tratar todos igual.

import re

SYSTEM_SEM_RAG = """Você tira dúvidas de estudantes sobre as normas da Universidade de Brasília (UnB).
Responda em português, de forma curta (até 5 frases), sem LaTeX. Se não souber com segurança, diga que não sabe."""

SYSTEM_RAG = """Você tira dúvidas de estudantes sobre as normas da Universidade de Brasília (UnB).
Responda em português, de forma curta (até 5 frases), sem LaTeX, usando APENAS os trechos das normas fornecidos.
Ao final, escreva uma linha "Fontes:" com o doc_id e o artigo de cada trecho usado, no formato doc_id/Art. N.
Se os trechos não trouxerem a resposta, diga que a informação não consta nas normas consultadas."""

def _citacoes_do_texto(txt: str) -> list[dict]:
    """Lê a linha 'Fontes: trancamentos/Art. 3, ira_mp/Art. 2' (formato pedido no E1)."""
    cits = []
    for doc, art in re.findall(r'([a-z_]+)\s*/\s*Art\.?\s*(\d+)', txt.split('Fontes:')[-1] if 'Fontes:' in txt else ''):
        cits.append({'doc_id': doc, 'artigo': int(art)})
    return cits

def _uma_chamada(llm, msgs, temperature, seed, max_tokens=600):
    kw = {'seed': seed} if seed is not None else {}
    t0 = time.time()
    r = llm.client.chat.completions.create(model=llm.model, messages=msgs, temperature=temperature,
                                           max_tokens=max_tokens, **kw)
    u = r.usage
    return (r.choices[0].message.content or '').strip(), time.time() - t0, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)

def rodar_sem_rag(pergunta: str, llm: LLM, temperature: float = 0.0, seed: int | None = 0) -> dict:
    msgs = [{'role': 'system', 'content': SYSTEM_SEM_RAG}, {'role': 'user', 'content': pergunta}]
    txt, lat, ti, to = _uma_chamada(llm, msgs, temperature, seed)
    msgs.append({'role': 'assistant', 'content': txt})
    return {'config': llm.nome, 'modo': 'sem_rag', 'pergunta': pergunta, 'resposta': txt, 'citacoes': [],
            'com_responder': False, 'formato': 'texto_livre', 'passos': [], 'n_buscas': 0, 'n_leituras': 0, 'n_calculos': 0,
            'n_chamadas_llm': 1, 'latencia_s': round(lat, 2), 'tokens_entrada': ti, 'tokens_saida': to, 'mensagens': msgs}

def rodar_rag_classico(pergunta: str, llm: LLM, k: int = K_BUSCA, temperature: float = 0.0, seed: int | None = 0) -> dict:
    t0 = time.time()
    contexto, meta = executar_ferramenta('buscar_documentos', {'consulta': pergunta, 'k': k})
    msgs = [{'role': 'system', 'content': SYSTEM_RAG},
            {'role': 'user', 'content': f'Trechos das normas:\n\n{contexto}\n\nPergunta: {pergunta}'}]
    txt, _, ti, to = _uma_chamada(llm, msgs, temperature, seed)
    msgs.append({'role': 'assistant', 'content': txt})
    return {'config': llm.nome, 'modo': 'rag_classico', 'pergunta': pergunta,
            'resposta': txt.split('Fontes:')[0].strip(), 'citacoes': _citacoes_do_texto(txt), 'com_responder': False, 'formato': 'texto_livre',
            'passos': [{'passo': 0, 'ferramenta': 'buscar_documentos', 'args': {'consulta': pergunta, 'k': k}, **meta}],
            'n_buscas': 1, 'n_leituras': 0, 'n_calculos': 0, 'n_chamadas_llm': 1,
            'latencia_s': round(time.time() - t0, 2), 'tokens_entrada': ti, 'tokens_saida': to, 'mensagens': msgs}
