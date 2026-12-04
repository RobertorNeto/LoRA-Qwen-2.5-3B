# ===== Célula 1: Setup =====
# Projeto Final RNAP — notebook principal (Etapas 2, 3 e 4: índice, agente e dataset)
# Ambiente: GPU L4 (Ambiente de execução → Alterar tipo → L4).
# O vLLM instala a versão de PyTorch que ele precisa. Se o Colab pedir para REINICIAR a sessão,
# reinicie e rode esta célula de novo (a segunda instalação é instantânea), depois siga normalmente.

from google.colab import drive
drive.mount('/content/drive')
%cd /content
!pip install -q vllm openai rank_bm25 qdrant-client sentence-transformers snowballstemmer
