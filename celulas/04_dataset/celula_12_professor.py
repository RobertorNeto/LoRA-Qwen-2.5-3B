# ===== Célula 12: Modelo "professor" via API (OpenAI) =====
# Projeto Final RNAP — Etapa 4: Dataset
# O modelo grande é usado para: gerar as perguntas (Etapa 4), ser o juiz (Etapa 5), ser o E3 (teto de qualidade)
# e gerar as trajetórias de treino do LoRA (Etapa 7).
#
# Antes de rodar:
#  1. Crie uma chave em https://platform.openai.com/api-keys
#  2. No Colab, clique no ícone de chave (Secrets) na barra lateral, adicione OPENAI_API_KEY com a chave
#     e ative "Acesso ao notebook".
#  3. Confira em https://platform.openai.com/docs/models o modelo que quer usar e ajuste PROFESSOR_MODELO.
#     Prefira um modelo SEM raciocínio interno (família gpt-4.1, por exemplo): ele aceita temperature e
#     devolve logprobs, que o juiz da Etapa 5 usa. Modelos de raciocínio (o-series / gpt-5) funcionam para gerar
#     perguntas, mas não para o juiz probabilístico.

import json, re, time, random
from google.colab import userdata

PROFESSOR_MODELO = 'gpt-4.1-mini'     # bom custo-benefício para gerar ~1.100 perguntas; 'gpt-4.1' é mais forte
PROFESSOR = LLM('professor', PROFESSOR_MODELO, OpenAI(api_key=userdata.get('OPENAI_API_KEY')))

def _extrair_json(txt: str):
    txt = re.sub(r'^```(?:json)?|```$', '', txt.strip(), flags=re.MULTILINE).strip()
    ini, fim = txt.find('{'), txt.rfind('}')
    if ini < 0 or fim < 0:
        raise ValueError(f'sem JSON na resposta: {txt[:200]}')
    return json.loads(txt[ini:fim + 1])

_SEM_TEMPERATURA = set()   # modelos que recusam o parâmetro temperature (modelos de raciocínio)

def chamar_json(llm: LLM, system: str, user: str, temperature: float = 0.7, tentativas: int = 6) -> dict:
    """Chama o modelo e devolve o JSON da resposta. Repete com espera crescente em erro/limite de taxa (429)."""
    for t in range(tentativas):
        kw = {} if llm.model in _SEM_TEMPERATURA else {'temperature': temperature}
        try:
            r = llm.client.chat.completions.create(
                model=llm.model, response_format={'type': 'json_object'}, **kw,
                messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}])
            return _extrair_json(r.choices[0].message.content or '')
        except Exception as e:
            if 'temperature' in str(e).lower() and llm.model not in _SEM_TEMPERATURA:
                _SEM_TEMPERATURA.add(llm.model)   # tenta de novo já sem temperature, sem esperar
                continue
            if t == tentativas - 1:
                raise
            espera = min(60, 2 ** t * 3) + random.random() * 2
            print(f'  [tentativa {t + 1}] {type(e).__name__}: {str(e)[:120]} — esperando {espera:.0f}s')
            time.sleep(espera)

print(chamar_json(PROFESSOR, 'Responda apenas com JSON.', 'Devolva {"ok": true, "modelo": "<seu nome>"}'))
