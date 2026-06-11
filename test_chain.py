import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from app.chain import ask
from app.retriever import similarity_search


def separador(titulo: str):
    print(f"\n{'=' * 55}")
    print(f"  {titulo}")
    print("=" * 55)


separador("TESTE 1 - Retriever (sem LLM)")

query = "o que e RAG?"
print(f"\nQuery: '{query}'\n")

chunks = similarity_search(query)
for i, chunk in enumerate(chunks, 1):
    print(f"[Chunk {i}] {chunk['source'].split(chr(92))[-1].split('/')[-1]}, p.{chunk['page']}")
    print(f"  {chunk['content'][:150].strip()}...")
    print()


separador("TESTE 2 - Pipeline completo (com LLM)")

perguntas = [
    "O que e FAISS e para que serve?",
    "Quais sao as boas praticas em RAG?",
    "Como o FastAPI e usado em projetos de IA?",
]

for pergunta in perguntas:
    print(f"\n> {pergunta}")
    resultado = ask(pergunta)
    print(f"  {resultado['answer']}")
    if resultado["sources"]:
        for src in resultado["sources"]:
            print(f"  [{src['file']}, pagina {src['page']}]")


separador("TESTE 3 - Fallback (pergunta fora do contexto)")

pergunta_fora = "Qual e a capital da Franca?"
print(f"\n> {pergunta_fora}")
resultado = ask(pergunta_fora)
print(f"  {resultado['answer']}")
print("\nSe a resposta disse 'Nao encontrei essa informacao', o fallback esta funcionando.")
