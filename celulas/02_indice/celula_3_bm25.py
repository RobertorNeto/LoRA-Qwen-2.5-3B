# ===== Célula 3: Índice esparso (BM25) =====
# Projeto Final RNAP — Etapa 2: Índice híbrido
# Tokenização para português: minúsculas, sem acentos, sem stopwords e com stemming (Snowball),
# para que "trancamento", "trancar" e "trancada" caiam no mesmo radical.

import re, unicodedata
import snowballstemmer
from rank_bm25 import BM25Okapi

# Stemmer Snowball para português (sem download de dados) e stopwords comuns
_stemmer = snowballstemmer.stemmer('portuguese')
_STOP = set("""a ao aos as ate com como da das de dela delas dele deles depois do dos e ela elas ele eles em entre era
essa essas esse esses esta estas este estes eu foi for ha isso isto ja la lhe lhes mais mas me mesmo meu minha muito
na nas nao nem no nos nossa nosso num numa o os ou para pela pelas pelo pelos por qual quando que quem se seja sem
ser seu seus so sua suas tambem te tem ter um uma umas uns voce vos""".split())

def sem_acento(t: str) -> str:
    return unicodedata.normalize('NFKD', t).encode('ascii', 'ignore').decode()

def tokenizar(t: str) -> list[str]:
    toks = re.findall(r'[a-z0-9]+', sem_acento(t.lower()))
    return [w if w.isdigit() else _stemmer.stemWord(w) for w in toks if w not in _STOP and len(w) > 1]

bm25 = BM25Okapi([tokenizar(c['texto_indexado']) for c in chunks])

def busca_bm25(consulta: str, n: int = CANDIDATOS) -> list[tuple[str, float]]:
    scores = bm25.get_scores(tokenizar(consulta))
    top = sorted(range(len(chunks)), key=lambda i: -scores[i])[:n]
    return [(chunks[i]['chunk_id'], float(scores[i])) for i in top if scores[i] > 0]

print(tokenizar('Quantos semestres posso trancar a matrícula na graduação?'))
print(busca_bm25('trancamento de matrícula', 3))
