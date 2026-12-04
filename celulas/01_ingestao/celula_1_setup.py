# ===== Célula 1: 1. Setup =====
# Projeto Final RNAP — Etapa 1: Ingestão do corpus

from google.colab import drive
drive.mount('/content/drive')
%cd /content
!pip install -q pymupdf
# OCR para PDFs escaneados (tesseract em português)
!apt-get -qq update > /dev/null && apt-get -qq install -y tesseract-ocr-por > /dev/null
!tesseract --list-langs | grep por
