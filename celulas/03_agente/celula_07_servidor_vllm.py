# ===== Célula 7: Servidor vLLM com o Qwen2.5-3B-Instruct =====
# Projeto Final RNAP — Etapa 3: Agente
# Sobe o vLLM em segundo plano com API compatível com a da OpenAI e tool calling nativo do Qwen (parser "hermes").
# O LoRA já fica habilitado no servidor, para carregarmos os adaptadores na Etapa 7 sem reiniciar.
# A primeira vez baixa o modelo (~6 GB) e leva uns 3-5 min. Log em /content/vllm.log.

import subprocess, time, requests
from dataclasses import dataclass
from openai import OpenAI

MODELO_LOCAL = 'Qwen/Qwen2.5-3B-Instruct'
PORTA = 8000
VLLM_LOG = '/content/vllm.log'

def vllm_no_ar() -> bool:
    try:
        return requests.get(f'http://localhost:{PORTA}/v1/models', timeout=2).ok
    except Exception:
        return False

import torch
_gpu = torch.cuda.get_device_name(0)
_cc = torch.cuda.get_device_capability(0)
DTYPE = 'bfloat16' if _cc >= (8, 0) else 'float16'   # T4 (7.5) não tem bfloat16
print(f'GPU: {_gpu} | dtype: {DTYPE}')
if _cc < (8, 0):
    print('AVISO: você está numa GPU sem bfloat16 (provavelmente T4). Funciona, mas é bem mais lenta e o treino do '
          'LoRA na Etapa 7 vai precisar da L4. Recomendo trocar para L4 em Ambiente de execução → Alterar tipo.')

if not vllm_no_ar():
    cmd = ['python', '-m', 'vllm.entrypoints.openai.api_server',
           '--model', MODELO_LOCAL, '--served-model-name', 'qwen-base', '--port', str(PORTA),
           '--dtype', DTYPE, '--max-model-len', '8192',
           '--gpu-memory-utilization', '0.55',          # deixa espaço para o BGE-M3 na mesma GPU
           '--enable-auto-tool-choice', '--tool-call-parser', 'hermes',
           '--enable-lora', '--max-lora-rank', '64', '--max-loras', '2',
           '--seed', '0']
    vllm_proc = subprocess.Popen(cmd, stdout=open(VLLM_LOG, 'w'), stderr=subprocess.STDOUT)
    t0 = time.time()
    while not vllm_no_ar():
        if vllm_proc.poll() is not None:
            print(open(VLLM_LOG).read()[-4000:])
            raise RuntimeError('O vLLM parou. Veja o final do log acima.')
        if time.time() - t0 > 900:
            raise TimeoutError('vLLM não subiu em 15 min. Veja /content/vllm.log')
        time.sleep(15)
        print(f'  subindo o vLLM... {int(time.time() - t0)}s')

print('vLLM no ar. Modelos servidos:', [m['id'] for m in requests.get(f'http://localhost:{PORTA}/v1/models').json()['data']])

@dataclass
class LLM:
    nome: str        # rótulo que vai nos resultados (ex.: 'qwen3b', 'professor')
    model: str       # nome do modelo na API
    client: OpenAI

LOCAL = LLM('qwen3b', 'qwen-base', OpenAI(base_url=f'http://localhost:{PORTA}/v1', api_key='EMPTY'))
