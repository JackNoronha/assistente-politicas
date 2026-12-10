"""Assistente de políticas: RAG mínimo com citações e recusa por limiar.

Uso como módulo:   from rag import responder
Uso no terminal:   python rag.py   (faz perguntas em modo interativo)
"""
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
TAMANHO, SOBREPOSICAO = 800, 150     # chunking, em caracteres
K = 4                                # trechos enviados ao modelo
LIMIAR = 0.45                        # abaixo disso, recusa sem chamar o modelo
                                     # (calibrado com 5 perguntas; revisar)
RECUSA = "Não encontrei essa informação nas políticas."

SYSTEM = ("Responda APENAS com base nos trechos fornecidos e cite-os como [n]. "
          "Responda só o que foi perguntado, no idioma da pergunta. "
          "Se os trechos não contiverem a resposta, diga que não sabe.")

client = anthropic.Anthropic()
modelo = SentenceTransformer(EMBEDDINGS)


# ---- Indexação ---------------------------------------------------------------
def cortar(texto: str, tamanho: int = TAMANHO, sobreposicao: int = SOBREPOSICAO) -> list[str]:
    trechos, inicio = [], 0
    while inicio < len(texto):
        trechos.append(texto[inicio:inicio + tamanho])
        if inicio + tamanho >= len(texto):
            break
        inicio += tamanho - sobreposicao
    return trechos


def indexar(pasta: Path = PASTA_DOCS) -> tuple[list[dict], np.ndarray]:
    docs = [{"fonte": p.name, "texto": p.read_text(encoding="utf-8")}
            for p in sorted(pasta.glob("*.txt"))]
    chunks = [{"fonte": d["fonte"], "texto": t} for d in docs for t in cortar(d["texto"])]
    if not chunks:
        raise RuntimeError(f"Nenhum trecho encontrado em {pasta}. Os arquivos estão vazios?")
    emb = modelo.encode([c["texto"] for c in chunks], normalize_embeddings=True)
    return chunks, emb


CHUNKS, EMB = indexar()


# ---- Busca e resposta ---------------------------------------------------------
def buscar(pergunta: str, k: int = K) -> list[tuple[dict, float]]:
    """Devolve os k trechos mais próximos, com a similaridade de cosseno."""
    q = modelo.encode([pergunta], normalize_embeddings=True)[0]
    notas = EMB @ q
    return [(CHUNKS[i], float(notas[i])) for i in np.argsort(-notas)[:k]]


def responder(pergunta: str) -> dict:
    """Devolve a resposta, as fontes usadas, a melhor nota e se houve recusa."""
    achados = buscar(pergunta)
    melhor = achados[0][1]
    if melhor < LIMIAR:
        return {"resposta": RECUSA, "fontes": [], "nota": melhor, "recusou": True}

    contexto = "\n\n".join(f"[{i + 1}] ({c['fonte']}) {c['texto']}"
                           for i, (c, _) in enumerate(achados))
    r = client.messages.create(
        model=MODEL, max_tokens=600, system=SYSTEM,
        messages=[{"role": "user",
                   "content": f"<trechos>\n{contexto}\n</trechos>\n\nPergunta: {pergunta}"}],
    )
    texto = "".join(b.text for b in r.content if b.type == "text")
    return {"resposta": texto, "fontes": [c["fonte"] for c, _ in achados],
            "nota": melhor, "recusou": False}


# ---- Modo interativo ----------------------------------------------------------
if __name__ == "__main__":
    print(f"{len(CHUNKS)} trechos indexados. Pergunte (linha vazia para sair).")
    while pergunta := input("\n> ").strip():
        r = responder(pergunta)
        print(f"[nota {r['nota']:.2f}] {r['resposta']}")