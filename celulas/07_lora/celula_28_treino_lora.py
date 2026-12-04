# ===== Célula 28: Treino dos dois LoRAs (filtrado e sem filtro) =====
# Projeto Final RNAP — Etapa 7: LoRA
# Precisa de GPU L4 (ou A100). Antes de treinar, DESLIGA o vLLM para liberar a memória da GPU
# (a célula 29 sobe ele de novo, já com os adaptadores).
# Loss só nos turnos do assistente (decisões e respostas); trechos devolvidos pelas ferramentas e a pergunta
# não entram na loss — o modelo aprende a AGIR, não a decorar as normas.
# Tempo estimado na L4: ~30-60 min por adaptador. Se o adaptador já existir no Drive, ele é pulado.

!pip install -q peft
import gc, math, subprocess, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from peft import LoraConfig, get_peft_model

import sys
subprocess.run(['pkill', '-f', 'vllm.entrypoints'], check=False)   # libera a GPU
time.sleep(15)
sys.last_traceback = sys.last_value = sys.last_type = None          # um erro anterior pode prender um modelo na memória
embedder.to('cpu')                                                  # BGE-M3 fora da GPU durante o treino (~2,3 GB)
gc.collect(); torch.cuda.empty_cache()
print('GPU livre (GB):', round(torch.cuda.mem_get_info()[0] / 1e9, 1))

SFT_DIR = PROJ / 'modelos'   # criado na célula 27 (redefinido aqui para rodar sem ela)
MAX_LEN = 4096
HP = dict(r=16, alpha=32, dropout=0.05, lr=2e-4, epocas=2, batch=1, acumulacao=16)
DTYPE_T = torch.bfloat16 if torch.cuda.get_device_capability(0) >= (8, 0) else torch.float16
tok = AutoTokenizer.from_pretrained(MODELO_LOCAL)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

ASSIST_RE = re.compile(r'<\|im_start\|>assistant\n(.*?<\|im_end\|>)', re.DOTALL)

def rotular(texto: str, offsets) -> list[bool]:
    """True para tokens dentro de um turno do assistente (conteúdo + <|im_end|>)."""
    spans = [m.span(1) for m in ASSIST_RE.finditer(texto)]
    return [any(a <= ini and fim <= b for a, b in spans) and fim > ini for ini, fim in offsets]

def preparar(arquivo):
    exemplos, longos = [], 0
    for ex in carregar_jsonl(arquivo):
        texto = tok.apply_chat_template(ex['messages'], tools=TOOLS, tokenize=False)
        enc = tok(texto, return_offsets_mapping=True, add_special_tokens=False)
        if len(enc['input_ids']) > MAX_LEN:
            longos += 1; continue
        mask = rotular(texto, enc['offset_mapping'])
        exemplos.append({'input_ids': enc['input_ids'],
                         'labels': [i if m else -100 for i, m in zip(enc['input_ids'], mask)]})
    print(f'  {len(exemplos)} exemplos (descartados por tamanho: {longos}) | '
          f'tokens com loss: {np.mean([sum(l != -100 for l in e["labels"]) / len(e["labels"]) for e in exemplos]):.0%}')
    return exemplos

def colar(batch):
    n = max(len(b['input_ids']) for b in batch)
    pad = lambda xs, v: [x + [v] * (n - len(x)) for x in xs]
    return {'input_ids': torch.tensor(pad([b['input_ids'] for b in batch], tok.pad_token_id)),
            'attention_mask': torch.tensor(pad([[1] * len(b['input_ids']) for b in batch], 0)),
            'labels': torch.tensor(pad([b['labels'] for b in batch], -100))}

def treinar_lora(nome: str):
    destino = SFT_DIR / nome
    if (destino / 'adapter_config.json').exists():
        print(f'{nome}: já treinado, pulando.'); return
    print(f'== {nome} ==')
    dados = preparar(SFT_DIR / f'dados_sft_{nome.replace("lora_", "")}.jsonl')
    modelo = tr = None
    try:
        modelo = AutoModelForCausalLM.from_pretrained(MODELO_LOCAL, dtype=DTYPE_T, attn_implementation='sdpa').cuda()
        modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); modelo.enable_input_require_grads()
        modelo = get_peft_model(modelo, LoraConfig(r=HP['r'], lora_alpha=HP['alpha'], lora_dropout=HP['dropout'], task_type='CAUSAL_LM',
                                                   target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
        modelo.print_trainable_parameters()
        passos_total = math.ceil(len(dados) / (HP['batch'] * HP['acumulacao'])) * HP['epocas']
        args = TrainingArguments(output_dir=f'/content/tmp_{nome}', per_device_train_batch_size=HP['batch'],
                                 gradient_accumulation_steps=HP['acumulacao'], num_train_epochs=HP['epocas'], learning_rate=HP['lr'],
                                 lr_scheduler_type='cosine', warmup_steps=max(1, int(0.03 * passos_total)), logging_steps=5,
                                 save_strategy='no', bf16=DTYPE_T == torch.bfloat16, fp16=DTYPE_T == torch.float16,
                                 report_to='none', seed=SEED, remove_unused_columns=False)
        tr = Trainer(model=modelo, args=args, train_dataset=dados, data_collator=colar)
        t0 = time.time(); tr.train()
        modelo.save_pretrained(destino); tok.save_pretrained(destino)
        hist = [h for h in tr.state.log_history if 'loss' in h]
        (destino / 'treino_log.json').write_text(json.dumps({'hp': HP, 'n_exemplos': len(dados),
            'minutos': round((time.time() - t0) / 60, 1), 'loss': hist}, indent=1))
        print(f'  salvo em {destino} | {round((time.time() - t0) / 60, 1)} min | loss final: {hist[-1]["loss"] if hist else "?"}')
    finally:   # libera a GPU mesmo se o treino der erro
        del modelo, tr; gc.collect(); torch.cuda.empty_cache()

treinar_lora('lora_filtrado')
treinar_lora('lora_sem_filtro')
