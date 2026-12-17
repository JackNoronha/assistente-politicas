"""Assistente de políticas: RAG com busca híbrida, citações, recusa e controle de acesso.

Uso como módulo:   from rag import responder
Uso no terminal:   python rag.py   (faz perguntas em modo interativo)
"""
import hashlib
import json
import math
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path

import anthropic
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()  # lê ANTHROPIC_API_KEY do arquivo .env

# ---- Configuração -----------------------------------------------------------
MODEL = "claude-sonnet-5-5"          # modelo que gera a resposta
EMBEDDINGS = "paraphrase-multilingual-MiniLM-L12-v2"  # PT, FR, EN
PASTA_DOCS = Path(__file__).parent / "politicas"
PASTA_INDICE = Path(__file__).parent / ".indice"      # cache dos embeddings
TAMANHO, SOBREPOSICAO = 800, 150     # chunking, em caracteres
K = 4                                # trechos enviados ao modelo
LIMIAR = 0.45                        # similaridade mínima (calibrado com poucos casos; revisar)
RECUSA = "Não encontrei essa informação nas políticas."
INDISPONIVEL = "O serviço de respostas está indisponível no momento."
SEM_RESPOSTA = "SEM_RESPOSTA"        # sinal que o modelo devolve quando não sabe

SYSTEM = ("Responda APENAS com base nos trechos fornecidos e cite-os como [n]. "
          "Responda só o que foi perguntado, no idioma da pergunta. "
          f"Se os trechos não contiverem a resposta, responda exatamente: {SEM_RESPOSTA}")

# Palavras muito comuns, ignoradas na busca por palavras-chave (PT, FR, EN).
_VAZIAS = ("""a o as os um uma de do da dos das em no na nos nas e ou que qual quais
quem quando quanto quantos quantas como onde por para com sem se eu meu minha meus minhas
posso pode tem ter ha é e são ser foi esta está este isso the of to in on is are what how
many much can i my for and or le la les un une des du de et ou que quel quelle quels
combien est sont par pour avec sans je mon ma mes peut""")

client = anthropic.Anthropic()       # já tenta de novo sozinho em erros passageiros
modelo = SentenceTransformer(EMBEDDINGS)


# ---- Texto ------------------------------------------------------------------
def sem_acentos(texto: str) -> str:
    decomposto = unicodedata.normalize("NFD", texto.lower())
    return "".join(c for c in decomposto if unicodedata.category(c) != "Mn")


VAZIAS = set(sem_acentos(_VAZIAS).split())   # a lista também perde os acentos


def normalizar(texto: str) -> list[str]:
    """Minúsculas, sem acentos, só palavras: 'Férias' e 'ferias' viram o mesmo termo."""
    return [p for p in re.findall(r"\w+", sem_acentos(texto)) if p not in VAZIAS]


def cortar(texto: str, tamanho: int = TAMANHO, sobreposicao: int = SOBREPOSICAO) -> list[str]:
    trechos, inicio = [], 0
    while inicio < len(texto):
        trechos.append(texto[inicio:inicio + tamanho])
        if inicio + tamanho >= len(texto):
            break
        inicio += tamanho - sobreposicao
    return trechos


# ---- Indexação (com cache em disco e permissões) ----------------------------
def carregar_acesso(pasta: Path) -> dict[str, list[str]]:
    """Lê politicas/acesso.json: {"arquivo.txt": ["grupo", ...]}. Sem entrada = público."""
    arquivo = pasta / "acesso.json"
    return json.loads(arquivo.read_text(encoding="utf-8")) if arquivo.exists() else {}


def indexar(pasta: Path = PASTA_DOCS) -> tuple[list[dict], np.ndarray]:
    acesso = carregar_acesso(pasta)
    docs = [{"fonte": p.name, "texto": p.read_text(encoding="utf-8")}
            for p in sorted(pasta.glob("*.txt"))]
    chunks = [{"fonte": d["fonte"], "texto": t, "termos": normalizar(t),
               "grupos": acesso.get(d["fonte"], ["todos"])}
              for d in docs for t in cortar(d["texto"])]
    if not chunks:
        raise RuntimeError(f"Nenhum trecho encontrado em {pasta}. Os arquivos estão vazios?")

    # A impressão digital muda se o texto, o modelo ou o chunking mudarem.
    base = json.dumps([EMBEDDINGS, TAMANHO, SOBREPOSICAO, [c["texto"] for c in chunks]])
    digital = hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]
    arquivo = PASTA_INDICE / f"emb-{digital}.npy"
    if arquivo.exists():
        emb = np.load(arquivo)
    else:
        emb = modelo.encode([c["texto"] for c in chunks], normalize_embeddings=True)
        PASTA_INDICE.mkdir(exist_ok=True)
        for antigo in PASTA_INDICE.glob("emb-*.npy"):
            antigo.unlink()
        np.save(arquivo, emb)
    return chunks, emb


CHUNKS, EMB = indexar()


# ---- Busca híbrida ----------------------------------------------------------
def bm25(termos: list[str], indices: list[int], k1: float = 1.5, b: float = 0.75) -> np.ndarray:
    """Nota por palavras-chave de cada trecho permitido (0 = nenhuma palavra em comum)."""
    docs = [CHUNKS[i]["termos"] for i in indices]
    media = sum(len(d) for d in docs) / len(docs)
    notas = np.zeros(len(docs))
    for termo in set(termos):
        df = sum(termo in d for d in docs)
        if df == 0:
            continue
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for j, d in enumerate(docs):
            f = Counter(d)[termo]
            notas[j] += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(d) / media))
    return notas


def pontuar(pergunta: str, grupos: tuple[str, ...]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Filtra por permissão ANTES de buscar; devolve índices, cossenos e notas BM25."""
    indices = [i for i, c in enumerate(CHUNKS) if set(c["grupos"]) & set(grupos)]
    if not indices:
        return [], np.zeros(0), np.zeros(0)
    q = modelo.encode([pergunta], normalize_embeddings=True)[0]
    return indices, EMB[indices] @ q, bm25(normalizar(pergunta), indices)


def fundir(cos: np.ndarray, chave: np.ndarray, k: int) -> list[int]:
    """Reciprocal Rank Fusion: combina as posições nas duas listas, não as notas."""
    pontos = np.zeros(len(cos))
    for pos, j in enumerate(np.argsort(-cos)):
        pontos[j] += 1 / (60 + pos + 1)
    for pos, j in enumerate(np.argsort(-chave)):
        if chave[j] > 0:                      # só conta quem tem palavra em comum
            pontos[j] += 1 / (60 + pos + 1)
    return [int(j) for j in np.argsort(-pontos)[:k]]


def buscar(pergunta: str, k: int = K, grupos: tuple[str, ...] = ("todos",)) -> list[tuple[dict, float]]:
    """Devolve os k melhores trechos que o usuário pode ver, com a similaridade de cosseno."""
    indices, cos, chave = pontuar(pergunta, grupos)
    return [(CHUNKS[indices[j]], float(cos[j])) for j in fundir(cos, chave, k)] if indices else []


# ---- Resposta ---------------------------------------------------------------
def _resultado(resposta: str, **extra) -> dict:
    padrao = {"resposta": resposta, "fontes": [], "nota": 0.0, "recusou": False, "motivo": None,
              "erro": False, "tokens_entrada": 0, "tokens_saida": 0, "segundos": 0.0}
    return {**padrao, **extra}


def responder(pergunta: str, grupos: tuple[str, ...] = ("todos",)) -> dict:
    """Devolve resposta, fontes, nota, recusa (e motivo), erro, tokens e tempo."""
    inicio = time.perf_counter()
    indices, cos, chave = pontuar(pergunta, grupos)

    # Recusa barata: nada parecido por significado E nenhuma palavra em comum.
    if not indices or (cos.max() < LIMIAR and chave.max() == 0):
        nota = float(cos.max()) if indices else 0.0
        return _resultado(RECUSA, nota=nota, recusou=True, motivo="limiar",
                          segundos=time.perf_counter() - inicio)

    achados = [(CHUNKS[indices[j]], float(cos[j])) for j in fundir(cos, chave, K)]
    fontes = list(dict.fromkeys(c["fonte"] for c, _ in achados))
    nota = max(n for _, n in achados)
    contexto = "\n\n".join(f"[{i + 1}] ({c['fonte']}) {c['texto']}"
                           for i, (c, _) in enumerate(achados))
    try:
        r = client.messages.create(
            model=MODEL, max_tokens=1000, system=SYSTEM,
            messages=[{"role": "user",
                       "content": f"<trechos>\n{contexto}\n</trechos>\n\nPergunta: {pergunta}"}],
        )
    except anthropic.APIError as e:
        # Modo degradado: sem texto gerado, mas com os documentos mais prováveis.
        aviso = f"{INDISPONIVEL} Documentos mais relevantes: {', '.join(fontes)}."
        return _resultado(aviso, fontes=fontes, nota=nota, erro=True,
                          motivo=type(e).__name__, segundos=time.perf_counter() - inicio)

    texto = "".join(b.text for b in r.content if b.type == "text").strip()
    comum = {"nota": nota, "tokens_entrada": r.usage.input_tokens,
             "tokens_saida": r.usage.output_tokens, "segundos": time.perf_counter() - inicio}
    if SEM_RESPOSTA in texto or not texto:
        return _resultado(RECUSA, recusou=True, motivo="modelo", **comum)
    return _resultado(texto, fontes=fontes, **comum)


# ---- Modo interativo --------------------------------------------------------
if __name__ == "__main__":
    print(f"{len(CHUNKS)} trechos indexados. Pergunte (linha vazia para sair).")
    while pergunta := input("\n> ").strip():
        r = responder(pergunta)
        print(r["resposta"])
        print(f"   [nota {r['nota']:.2f} | {r['tokens_entrada']}+{r['tokens_saida']} tokens"
              f" | {r['segundos']:.1f}s | motivo: {r['motivo']}]")
