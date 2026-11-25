import anthropic
from dotenv import load_dotenv
load_dotenv()                   # lê a chave do arquivo .env (Cap. 3)
client = anthropic.Anthropic()  # usa ANTHROPIC_API_KEY
MODEL = "claude-sonnet-5-5"     # ajuste para o modelo que sua conta oferece
resp = client.messages.create(
    model=MODEL,
    max_tokens=500,
    system="Você é um assistente de uma instituição financeira. Responda em francês.",
    messages=[{"role": "user", "content": "Explique o que é um REER em 3 frases."}],
)
texto = "".join(b.text for b in resp.content if b.type == "text")
print(texto)
print("tokens entrada/saída:", resp.usage.input_tokens, resp.usage.output_tokens)