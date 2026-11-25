from dotenv import load_dotenv
import anthropic

load_dotenv()  # lê a chave do arquivo .env

MODEL = "claude-sonnet-5-5"

client = anthropic.Anthropic()

resposta = client.messages.create(
    model=MODEL,
    max_tokens=200,
    messages=[
        {"role": "user", "content": "Explique em duas frases o que é um token em um LLM."}
    ],
)

print(resposta.content[0].text)
print("Tokens de entrada:", resposta.usage.input_tokens)
print("Tokens de saída:", resposta.usage.output_tokens)