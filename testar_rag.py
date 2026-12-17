"""Testes do assistente: verifica a busca e a resposta de cada caso.

Rodar:  python testar_rag.py
Custo:  uma chamada à API por caso que não for recusado pelo limiar (centavos).
"""
from rag import LIMIAR, buscar, responder

# fonte = None significa: o sistema deve recusar (resposta ausente ou acesso negado).
# grupos = grupos do usuário que pergunta; o padrão é ("todos",).
CASOS = [
    {"pergunta": "Quantos dias de férias tem quem está há 3 anos na empresa?",
     "fonte": "ferias.txt", "contem": ["25"]},
    {"pergunta": "Posso dividir minhas férias em três partes?",
     "fonte": "ferias.txt", "contem": ["gestor"]},
    {"pergunta": "Combien de jours de télétravail sont permis par semaine?",
     "fonte": "teletrabalho.txt", "contem": ["3"]},
    {"pergunta": "Qual é o limite para refeições em viagem?",
     "fonte": "despesas.txt", "contem": ["60"]},
    {"pergunta": "Qual é o horário do refeitório?",
     "fonte": None, "contem": []},
    {"pergunta": "qual o maximo de ferias",                 # curta e sem acentos
     "fonte": "ferias.txt", "contem": ["30"]},
    {"pergunta": "posso tirar ferias em maio?",             # tema certo, resposta ausente
     "fonte": None, "contem": []},
    {"pergunta": "Quando as faixas salariais são revistas?",  # documento restrito ao RH
     "fonte": None, "contem": []},
    {"pergunta": "Quando as faixas salariais são revistas?", "grupos": ("todos", "rh"),
     "fonte": "salarios.txt", "contem": ["março"]},
]


def avaliar(caso: dict) -> dict:
    grupos = caso.get("grupos", ("todos",))
    achados = buscar(caso["pergunta"], grupos=grupos)
    primeira = achados[0][0]["fonte"] if achados else "-"
    r = responder(caso["pergunta"], grupos=grupos)

    if caso["fonte"] is None:                       # deve recusar
        busca_ok = True
        resposta_ok = r["recusou"]
    else:
        busca_ok = primeira == caso["fonte"]
        resposta_ok = (not r["recusou"] and not r["erro"]
                       and all(t.lower() in r["resposta"].lower() for t in caso["contem"]))
    return {"busca_ok": busca_ok, "resposta_ok": resposta_ok, "primeira": primeira, "r": r}


if __name__ == "__main__":
    print(f"Limiar de recusa: {LIMIAR}\n")
    aprovados, tokens, segundos = 0, 0, 0.0
    for caso in CASOS:
        res = avaliar(caso)
        r = res["r"]
        ok = res["busca_ok"] and res["resposta_ok"]
        aprovados += ok
        tokens += r["tokens_entrada"] + r["tokens_saida"]
        segundos += r["segundos"]
        print(f"{'OK   ' if ok else 'FALHA'} | busca {'ok  ' if res['busca_ok'] else 'ERRO'}"
              f" | resposta {'ok  ' if res['resposta_ok'] else 'ERRO'}"
              f" | {r['nota']:.2f} {res['primeira']:<17} | motivo: {str(r['motivo']):<7}"
              f" | {r['segundos']:.1f}s | {caso['pergunta']}")
        if not ok:
            print("        resposta:", r["resposta"][:200])
    print(f"\n{aprovados}/{len(CASOS)} casos aprovados | {tokens} tokens | {segundos:.1f}s no total")
