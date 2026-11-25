from dotenv import load_dotenv
import anthropic

load_dotenv()  # lê a chave do arquivo .env

MODEL = "claude-sonnet-5-5"

client = anthropic.Anthropic()

# Experimento 1.A: quantos tokens custa a mesma frase em cada idioma?
frases = {"en": "How do I cancel my insurance policy?",
          "pt": "Como eu cancelo minha apólice de seguro?",
          "fr": "Comment puis-je annuler ma police d'assurance?"}
for idioma, frase in frases.items():
    r = client.messages.create(model=MODEL, max_tokens=1,
                               messages=[{"role": "user", "content": frase}])
    print(idioma, r.usage.input_tokens)
# Há uma sobrecarga fixa por chamada: compare as DIFERENÇAS entre os idiomas.