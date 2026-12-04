# ===== Célula 8: Ferramentas do agente (schemas + execução) =====
# Projeto Final RNAP — Etapa 3: Agente
# As 4 ferramentas no formato de function calling da OpenAI:
#   buscar_documentos(consulta, k) — busca híbrida (Etapa 2)
#   ler_trecho(doc_id, artigo, parte) — abre um artigo inteiro
#   calcular(expressao) — contas exatas (IRA, créditos, horas)
#   responder(resposta, citacoes) — resposta final estruturada (encerra o agente)

import ast, json, operator, threading

K_BUSCA = 5               # nº fixo de trechos por busca (igual para E1, E2, E3 e E4)
TEXTO_MAX_BUSCA = 700     # caracteres de cada resultado devolvidos ao modelo
TEXTO_MAX_ARTIGO = 3000
_lock_busca = threading.Lock()   # retrieval (embedder + Qdrant) protegido para rodar o agente em paralelo

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'buscar_documentos',
        'description': 'Busca os 5 trechos mais relevantes nas normas oficiais da UnB (resoluções de graduação, estatuto, regimento geral e '
                       'uma resolução de pós-graduação). Use quando a resposta depender de uma regra, prazo, valor ou '
                       'procedimento específico da UnB.',
        'parameters': {'type': 'object', 'properties': {
            'consulta': {'type': 'string', 'description': 'O que procurar, em português, com as palavras-chave do assunto.'}},
            'required': ['consulta']}}},
    {'type': 'function', 'function': {
        'name': 'ler_trecho',
        'description': 'Abre um artigo completo de um documento. Use para ler um artigo citado em outro trecho '
                       '(ex.: "conforme o art. 12") ou um artigo que veio cortado na busca.',
        'parameters': {'type': 'object', 'properties': {
            'doc_id': {'type': 'string', 'description': 'Identificador do documento, como aparece nos resultados da busca (ex.: "trancamentos").'},
            'artigo': {'type': 'integer', 'description': 'Número do artigo.'},
            'parte': {'type': 'string', 'description': 'Só para estatuto_regimento: "ESTATUTO" ou "REGIMENTO GERAL".'}},
            'required': ['doc_id', 'artigo']}}},
    {'type': 'function', 'function': {
        'name': 'calcular',
        'description': 'Calcula uma expressão aritmética (+, -, *, /, **, parênteses, round, min, max, sum). Use para qualquer conta.',
        'parameters': {'type': 'object', 'properties': {
            'expressao': {'type': 'string', 'description': 'Ex.: "(4*5 + 3*4) / (4 + 3)"'}},
            'required': ['expressao']}}},
    {'type': 'function', 'function': {
        'name': 'responder',
        'description': 'Entrega a resposta final ao estudante. Sempre termine chamando esta ferramenta.',
        'parameters': {'type': 'object', 'properties': {
            'resposta': {'type': 'string', 'description': 'Resposta final, em português, direta e completa.'},
            'citacoes': {'type': 'array', 'description': 'Trechos usados. Vazio se a resposta não veio das normas.',
                         'items': {'type': 'object', 'properties': {
                             'doc_id': {'type': 'string'}, 'artigo': {'type': 'integer'}, 'parte': {'type': 'string'}}}}},
            'required': ['resposta', 'citacoes']}}},
]

# --- calcular: avaliação segura de aritmética (sem eval) ---
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {'round': round, 'min': min, 'max': max, 'sum': sum, 'abs': abs}

def calcular(expressao: str):
    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100: raise ValueError('expoente grande demais')
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS: return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, (ast.List, ast.Tuple)): return [ev(e) for e in n.elts]
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        raise ValueError('expressão não permitida')
    r = ev(ast.parse(expressao.replace(',', '.') if expressao.count(',') and '(' not in expressao else expressao, mode='eval').body)
    return round(r, 6) if isinstance(r, float) else r

# --- execução das ferramentas: devolve (texto para o modelo, metadados para a avaliação) ---
def executar_ferramenta(nome: str, args: dict) -> tuple[str, dict]:
    try:
        if nome == 'buscar_documentos':
            k = K_BUSCA   # o modelo não escolhe k: a comparação entre configurações fica só na decisão de buscar e no que buscar
            with _lock_busca:
                res = buscar_documentos(str(args.get('consulta', '')), k=k)
            if not res:
                return 'Nenhum trecho encontrado.', {'chunk_ids': []}
            linhas = []
            for i, r in enumerate(res, 1):
                parte = f" | parte: {r['parte']}" if r['parte'] else ''
                art = f"Art. {r['artigo']}" if r['artigo'] is not None else 'Preâmbulo'
                linhas.append(f"[{i}] {r['documento']} — {art} (doc_id: {r['doc_id']}{parte})\n{r['texto'][:TEXTO_MAX_BUSCA]}")
            return '\n\n'.join(linhas), {'chunk_ids': [r['chunk_id'] for r in res]}
        if nome == 'ler_trecho':
            art = int(str(args.get('artigo')).strip().rstrip('ºo.'))
            res = ler_trecho(str(args.get('doc_id', '')), art, args.get('parte') or None)
            if not res:
                return f"Artigo {art} não encontrado em '{args.get('doc_id')}'.", {'artigos': []}
            txt = '\n\n'.join(f"{r['documento']}{' — ' + r['parte'] if r['parte'] else ''} — Art. {art}\n{r['texto'][:TEXTO_MAX_ARTIGO]}" for r in res)
            return txt, {'artigos': [(r['doc_id'], r['parte'], art) for r in res]}
        if nome == 'calcular':
            return str(calcular(str(args.get('expressao', '')))), {}
        return f'Ferramenta desconhecida: {nome}', {}
    except Exception as e:
        return f'Erro ao executar {nome}: {e}', {'erro': str(e)}

print(executar_ferramenta('calcular', {'expressao': '(4*5 + 3*4) / (4 + 3)'}))
print(executar_ferramenta('buscar_documentos', {'consulta': 'trancamento geral de matrícula'})[0][:400])
