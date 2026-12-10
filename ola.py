import anthropic
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

load_dotenv()                   # lê a chave do arquivo .env (Cap. 3)
client = anthropic.Anthropic()  # usa ANTHROPIC_API_KEY
MODEL = "claude-sonnet-5-5"     # ajuste para o modelo que sua conta oferece
modelo = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

def cortar(texto: str, tamanho: int = 800, sobreposicao: int = 150) -> list[str]:
    trechos, inicio = [], 0
    while inicio < len(texto):
        trechos.append(texto[inicio:inicio + tamanho])
        if inicio + tamanho >= len(texto):
            break
        inicio += tamanho - sobreposicao
    return trechos
# docs: lista de {"fonte": "nome-do-arquivo", "texto": "..."} (documentos públicos!)
from pathlib import Path
docs = [{"fonte": p.name, "texto": p.read_text(encoding="utf-8")}
        for p in sorted(Path("politicas").glob("*.txt"))]
print("documentos:", len(docs))

perguntas = [
    "Quantos dias de férias tem quem está há 3 anos na empresa?",   # resposta: 25 dias
    "Posso dividir minhas férias em três partes?",                  # sim, com aprovação
    "Combien de jours de télétravail sont permis par semaine?",     # FR: 3 dias
    "Qual é o limite para refeições em viagem?",                    # 60 dólares
    "Qual é o horário do refeitório?",                              # não está nos documentos
]

chunks = [{"fonte": d["fonte"], "texto": t} for d in docs for t in cortar(d["texto"])]
emb = modelo.encode([c["texto"] for c in chunks], normalize_embeddings=True)
def buscar(pergunta: str, k: int = 4) -> list[dict]:
    q = modelo.encode([pergunta], normalize_embeddings=True)[0]
    melhores = np.argsort(-(emb @ q))[:k]
    return [chunks[i] for i in melhores]

LIMIAR = 0.45   # calibrado com 5 perguntas; revisar quando o conjunto crescer

def responder(pergunta: str) -> str:
    q = modelo.encode([pergunta], normalize_embeddings=True)[0]
    notas = emb @ q
    if notas.max() < LIMIAR:
        return "Não encontrei essa informação nas políticas."   # sem chamar o modelo
    achados = [chunks[i] for i in np.argsort(-notas)[:4]]
    ...  # daqui para baixo, igual ao que você já tem
    contexto = "\n\n".join(f"[{i + 1}] ({c['fonte']}) {c['texto']}"
                            for i, c in enumerate(achados))
    r = client.messages.create(
        model=MODEL, max_tokens=600,
        system=("Responda APENAS com base nos trechos fornecidos e cite-os como [n]. "
                "Se os trechos não contiverem a resposta, diga que não sabe."),
        messages=[{"role": "user",
                   "content": f"<trechos>\n{contexto}\n</trechos>\n\nPergunta: {pergunta}"}],
    )
    return "".join(b.text for b in r.content if b.type == "text")

for p in perguntas:
    print("=" * 70)
    print("PERGUNTA:", p)
    q = modelo.encode([p], normalize_embeddings=True)[0]
    notas = emb @ q
    for i in np.argsort(-notas)[:3]:
        print(f"  {notas[i]:.2f}  {chunks[i]['fonte']}")
    print("RESPOSTA:", responder(p))