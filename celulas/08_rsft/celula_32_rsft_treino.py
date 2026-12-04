# ===== Célula 32: E5 (RSFT) — continua o treino do adaptador do E4 =====
# Projeto Final RNAP — Etapa 8: RSFT
# Parte do lora_filtrado (E4) e treina 1 época nas trajetórias aprovadas do próprio modelo, com taxa menor
# (1e-4) para refinar sem esquecer o que aprendeu. Usa as funções da célula 28 (preparar, colar, tok, HP);
# se a sessão reiniciou, rode a 28 antes (ela pula os treinos já feitos).
# Tempo: ~30-50 min na L4.

import sys
from peft import PeftModel

subprocess.run(['pkill', '-f', 'vllm.entrypoints'], check=False); time.sleep(15)
sys.last_traceback = sys.last_value = sys.last_type = None
embedder.to('cpu'); gc.collect(); torch.cuda.empty_cache()
print('GPU livre (GB):', round(torch.cuda.mem_get_info()[0] / 1e9, 1))

HP_RSFT = {**HP, 'lr': 1e-4, 'epocas': 1}

def treinar_rsft():
    destino = SFT_DIR / 'lora_rsft'
    if (destino / 'adapter_config.json').exists():
        print('lora_rsft: já treinado, pulando.'); return
    dados = preparar(SFT_DIR / 'dados_sft_rsft.jsonl')
    modelo = tr = None
    try:
        base = AutoModelForCausalLM.from_pretrained(MODELO_LOCAL, dtype=DTYPE_T, attn_implementation='sdpa').cuda()
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}); base.enable_input_require_grads()
        modelo = PeftModel.from_pretrained(base, str(SFT_DIR / 'lora_filtrado'), is_trainable=True)   # começa do E4
        modelo.print_trainable_parameters()
        passos_total = math.ceil(len(dados) / (HP_RSFT['batch'] * HP_RSFT['acumulacao'])) * HP_RSFT['epocas']
        args = TrainingArguments(output_dir='/content/tmp_lora_rsft', per_device_train_batch_size=HP_RSFT['batch'],
                                 gradient_accumulation_steps=HP_RSFT['acumulacao'], num_train_epochs=HP_RSFT['epocas'],
                                 learning_rate=HP_RSFT['lr'], lr_scheduler_type='cosine',
                                 warmup_steps=max(1, int(0.03 * passos_total)), logging_steps=5, save_strategy='no',
                                 bf16=DTYPE_T == torch.bfloat16, fp16=DTYPE_T == torch.float16,
                                 report_to='none', seed=SEED, remove_unused_columns=False)
        tr = Trainer(model=modelo, args=args, train_dataset=dados, data_collator=colar)
        t0 = time.time(); tr.train()
        modelo.save_pretrained(destino); tok.save_pretrained(destino)
        hist = [h for h in tr.state.log_history if 'loss' in h]
        (destino / 'treino_log.json').write_text(json.dumps({'hp': HP_RSFT, 'parte_de': 'lora_filtrado', 'n_exemplos': len(dados),
            'minutos': round((time.time() - t0) / 60, 1), 'loss': hist}, indent=1))
        print(f'  salvo em {destino} | {round((time.time() - t0) / 60, 1)} min | loss final: {hist[-1]["loss"] if hist else "?"}')
    finally:
        del modelo, tr; gc.collect(); torch.cuda.empty_cache()

treinar_rsft()
