Policy Assistant: a small RAG prototype

Résumé en français. Assistant qui répond aux questions des employés à partir des politiques internes, en citant ses sources. Il combine une recherche sémantique multilingue et une recherche par mots-clés, ne montre à chaque utilisateur que les documents auxquels il a accès, et refuse de répondre lorsque l'information est absente. Projet d'apprentissage, avec des documents fictifs.

A question-answering assistant over company policy documents. It retrieves the relevant passages, asks an LLM to answer only from those passages, and cites them. When the answer is not in the documents, or the user is not allowed to see them, it refuses instead of guessing.

This is a learning project, built step by step. It uses fictional policy documents (a made-up "Seguradora Exemplo") and no employer code or data.

How it works
no
yes
yes
no
Question + user groups
Keep only chunks the user may read
Hybrid search cosine + BM25, fused by RRF
Similar enough or shared keyword?
Refuse no LLM call
LLM answers from top-k chunks only
Model says no answer?
Refuse
Answer with citations
Indexing. Each .txt file in politicas/ is split into overlapping chunks and embedded with a multilingual sentence-transformers model. Embeddings are cached on disk under .indice/, keyed by a hash of the texts, the model and the chunk settings, so the index is rebuilt only when something changes.
Access control. politicas/acesso.json maps a document to the groups allowed to read it. Chunks are filtered before retrieval, so a restricted passage can never reach the model's context for an unauthorized user.
Hybrid retrieval. Cosine similarity (meaning) and BM25 (keywords, lower-cased and accent-stripped) each rank the chunks; reciprocal rank fusion merges the two rankings.
Refusal, in two stages. The code refuses without calling the LLM when the best similarity is below 0.45 and no keyword matches. Otherwise the LLM answers, and is instructed to return a fixed marker when the context does not contain the answer; the code turns that marker into a refusal.
Generation. The model must use only the numbered context, cite it as [n], and answer in the question's language.
Degraded mode and metrics. If the LLM API fails, the assistant returns the most relevant document names instead of crashing. Every answer reports input and output tokens and elapsed time.
Results on the current test set

From python testar_rag.py: 9/9 cases pass, 4,055 tokens and 6.2 s in total (two cases are refused without any LLM call).

Question	User	Top cosine	Decided by	Result
Vacation days after 3 years (PT)	employee	0.67	LLM	25 days, cited
Split vacation in three parts (PT)	employee	0.53	LLM	Yes, with manager approval
Remote-work days per week (FR)	employee	0.65	LLM	3 days, answered in French
Meal limit when travelling (PT)	employee	0.58	LLM	60 dollars/day
Cafeteria hours (not in documents)	employee	0.36	threshold	Refused, no LLM call
"qual o maximo de ferias" (short, no accents)	employee	0.27	LLM	30 days
Vacation in May? (right topic, no answer)	employee	0.41	LLM marker	Refused
When are salary bands reviewed?	employee	0.41	threshold	Refused (restricted document)
When are salary bands reviewed?	HR	0.71	LLM	March

What these numbers taught me

Cross-lingual retrieval works: a French question finds a Portuguese document.
Semantic search alone failed on a real question. "qual o maximo de ferias" scored 0.27, below an unanswerable question (0.36), so no similarity threshold could separate them. Adding keyword search with accent normalization fixed it.
That fix has a cost: a question on the right topic with no answer ("vacation in May?") now reaches the LLM, which refuses it. Fewer false refusals, a few more paid calls.
Access control changes the outcome of the same question: refused for an employee, answered for HR.
Run it locally (Windows, PowerShell)
powershell
git clone https://github.com/JackNoronha/assistente-politicas.git
cd assistente-politicas
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
"ANTHROPIC_API_KEY=your_key_here" | Out-File -Encoding utf8 .env
python testar_rag.py      # run the test cases
python rag.py             # ask questions interactively

The first run downloads the embedding model (about 470 MB). The API key stays in .env, which is git-ignored.

Project structure
rag.py                 # indexing, access filter, hybrid search, refusal, generation
testar_rag.py          # test cases: checks retrieval and answer for each question
politicas/             # fictional policy documents (.txt)
politicas/acesso.json  # which groups may read which document
requirements.txt       # pinned dependencies
Design decisions
Decision	Why	Alternative considered
RAG instead of fine-tuning	Answers must cite sources and follow policy changes without retraining	Fine-tuning: no citations, retrain on every change
Hybrid search (cosine + BM25, RRF)	Semantic search missed a short, unaccented question	Lowering the threshold: would also accept unanswerable questions
Filter by permission before retrieval	A restricted chunk never enters the prompt	Filtering the answer afterwards: fragile
Refusal marker from the LLM	A fixed marker is testable; free-text "I don't know" is not	Parsing the wording of the answer
In-memory NumPy index, cached on disk	A handful of documents; the simplest thing that works	pgvector or Azure AI Search, planned when the corpus grows
Known limitations
Tiny evaluation set (9 cases). The threshold and the results are not yet reliable.
Answer checks are crude: the test looks for an expected string ("25", "60"). An LLM-as-judge with a rubric is planned.
Access control is open by default: a document with no entry in acesso.json is public. A production system should deny by default, and take the user's groups from an identity provider, not from a function argument.
Keyword search does not cross languages, and its stop-word list is hand-written.
Naive chunking by character count, which can cut a sentence in half. No reranking.
Fictional documents, written to make the expected answers unambiguous.
Roadmap
[ ] Grow the test set to 25+ cases (French and English questions, acronyms, adversarial prompts)
[ ] LLM-as-judge evaluation, run in CI
[ ] Structured logs (question, sources, versions, cost) for traceability
[ ] FastAPI endpoint and deployment on Azure Container Apps (secrets in Key Vault, managed identity)
[ ] Architecture documentation: C4 diagrams and decision records in docs/
Troubleshooting
ImportError: DLL load failed ... Application Control policy (Windows Smart App Control blocking a compiled dependency of transformers): installing kernels==0.19.1 solved it in my setup. The pinned requirements.txt already includes it.
Symlink warnings from huggingface_hub on Windows are harmless; the cache works, using a bit more disk space.