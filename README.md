# Policy Assistant: a minimal RAG prototype

> **Résumé en français.** Assistant qui répond aux questions des employés à partir des
> politiques internes, en citant ses sources. Il retrouve les passages pertinents par
> recherche sémantique multilingue (français, portugais, anglais), puis un LLM rédige la
> réponse. Si aucun passage n'est assez proche de la question, l'assistant refuse de
> répondre sans même appeler le modèle. Projet d'apprentissage, avec des documents fictifs.

A question-answering assistant over company policy documents. It retrieves the relevant
passages by meaning, asks an LLM to answer **only** from those passages, and cites them.
When nothing relevant is found, it refuses instead of guessing.

This is a learning project, built step by step. It uses **fictional policy documents**
(a made-up "Seguradora Exemplo") and no employer code or data.

## How it works

```mermaid
flowchart LR
  Q[Question] --> E[Embed question]
  E --> S[Cosine similarity<br/>vs. indexed chunks]
  S --> T{Best score<br/>≥ threshold?}
  T -- no --> R[Refuse<br/>no LLM call]
  T -- yes --> C[Top-k chunks<br/>numbered as context]
  C --> L[LLM answers<br/>from context only]
  L --> A[Answer with citations]
```

1. **Indexing.** Each `.txt` file in `politicas/` is split into overlapping chunks
   (800 characters, 150 overlap) and embedded with a multilingual sentence-transformers
   model (`paraphrase-multilingual-MiniLM-L12-v2`). Vectors are normalized, so a dot
   product is the cosine similarity.
2. **Retrieval.** The question is embedded the same way, and the top 4 chunks are kept.
3. **Refusal gate.** If the best similarity is below `0.45`, the assistant answers
   "information not found" **without calling the LLM**: cheaper, faster, and it does not
   depend on the model following instructions.
4. **Generation.** Otherwise, the chunks are sent as numbered context. The system prompt
   requires the model to use only that context, cite it as `[n]`, answer in the question's
   language, and say when it does not know.

## Results on the current test set

From `python testar_rag.py` (5 cases):

| Question | Expected source | Top score (correct) | Best wrong score | Result |
|---|---|---|---|---|
| Vacation days after 3 years (PT) | ferias.txt | 0.67 | 0.48 | 25 days, cited |
| Split vacation in three parts (PT) | ferias.txt | 0.53 | 0.35 | Yes, with manager approval |
| Remote-work days per week (**FR**) | teletrabalho.txt | 0.65 | 0.59 | 3 days, answered in French |
| Meal limit when travelling (PT) | despesas.txt | 0.58 | 0.45 | 60 dollars/day |
| Cafeteria hours (not in documents) | none | n/a | 0.36 | Refused, no LLM call |

**What these numbers taught me**

- Cross-lingual retrieval works: a French question finds a Portuguese document.
- The margin can be thin. In the French case the wrong document scored 0.59 against
  0.65 for the right one, mostly because all documents share the same opening line.
- A fixed threshold cannot filter individual chunks (a wrong chunk at 0.59 outscores a
  right one at 0.53 in another question). It only works as a **refusal gate** on the
  best score. With these 5 cases, 0.45 separates answerable (≥ 0.53) from unanswerable
  (0.36), but 5 cases is far too few to trust that number.

## Run it locally (Windows, PowerShell)

```powershell
git clone https://github.com/JackNoronha/assistente-politicas.git
cd assistente-politicas
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
"ANTHROPIC_API_KEY=your_key_here" | Out-File -Encoding utf8 .env
python testar_rag.py      # run the test cases
python rag.py             # ask questions interactively
```

The first run downloads the embedding model (about 470 MB). The API key stays in `.env`,
which is git-ignored.

## Project structure

```
rag.py            # indexing, retrieval, refusal gate, answer generation
testar_rag.py     # test cases: checks retrieval and answer for each question
politicas/        # fictional policy documents (.txt)
requirements.txt  # pinned dependencies
```

## Design decisions

| Decision | Why | Alternative considered |
|---|---|---|
| RAG instead of fine-tuning | Answers must cite sources and follow policy changes without retraining | Fine-tuning: no citations, retrain on every change |
| Multilingual embedding model | Employees ask in French, documents may be in another language | English-only model: cross-lingual retrieval fails |
| Refusal gate before the LLM | Saying "not found" is safer than a fluent wrong answer, and costs nothing | Relying only on the prompt to refuse |
| In-memory NumPy index | Three documents; the simplest thing that works | pgvector or Azure AI Search, planned when the corpus grows |

## Known limitations

- **Tiny evaluation set** (5 cases). The threshold and the results are not yet reliable.
- **Answer checks are crude**: the test looks for an expected string ("25", "60").
  An LLM-as-judge with a rubric is planned.
- **Semantic search only.** No keyword (BM25) search, so exact codes or acronyms may be
  missed. No reranking.
- **Naive chunking** by character count, which can cut a sentence in half.
- **No access control.** In a real deployment, retrieval must only return documents the
  user is allowed to read (security trimming).
- **Index rebuilt at every start**, which is fine for three files, not for a real corpus.
- Fictional documents, written to make the expected answers unambiguous.

## Roadmap

- [ ] Grow the test set to 25+ cases (French and English questions, acronyms, adversarial prompts)
- [ ] Hybrid search (BM25 + vectors, merged with reciprocal rank fusion)
- [ ] Permission filter on retrieval
- [ ] LLM-as-judge evaluation, run in CI
- [ ] Logging of latency, tokens and cost per question
- [ ] FastAPI endpoint and deployment on Azure Container Apps (secrets in Key Vault, managed identity)
- [ ] Architecture documentation: C4 diagrams and decision records in `docs/`

## Troubleshooting

- **`ImportError: DLL load failed ... Application Control policy`** (Windows Smart App
  Control blocking a compiled dependency of `transformers`): installing
  `kernels==0.19.1` solved it in my setup. The pinned `requirements.txt` already includes it.
- **Symlink warnings from `huggingface_hub`** on Windows are harmless; the cache works,
  using a bit more disk space.