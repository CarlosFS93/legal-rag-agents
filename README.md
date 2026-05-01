# LexAssist — Legal Procedure Classifier

A demo classifier that maps free-text Spanish queries (for example, *"me han despedido y
quiero impugnarlo"* — "I've been fired and I want to challenge it") to the correct
judicial procedure from a catalog of 47 Spanish legal procedures. It combines vector
retrieval over `text-embedding-3-large` embeddings with four specialised LLM agents that
resolve ambiguity, scope, and clarification.

## About this repository

> **The original project is in Spanish.** The classifier was built for a Spanish-jurisdiction
> use case: the procedures, the catalog, and the end-user conversation all happen in
> Spanish. This repository is a **translated portfolio version**: the codebase, comments,
> documentation, and LLM prompts have been translated to English so that an
> English-speaking reader can review the project without context loss. The user-facing
> messages and the procedure catalog stay in Spanish on purpose — translating them would
> break the demo, and the prompts explicitly instruct the LLM to keep replying in Spanish
> to the end user.

Concretely:

| Layer                          | Language | Why                                            |
|--------------------------------|----------|------------------------------------------------|
| Code, identifiers, comments    | English  | So a reviewer can read the project end-to-end. |
| LLM prompts                    | English  | Same reason — and modern LLMs are bilingual.   |
| Catalog (`procedures_catalog`) | Spanish  | Real-world Spanish legal procedures.           |
| Inference-cue examples         | Spanish  | They are triggers for the Spanish input.       |
| End-user messages              | Spanish  | The end user is a Spanish speaker.             |

## Workflow

```mermaid
flowchart LR
    A[User input] --> B[Embed and retrieve top-k]
    B --> C{Top score above threshold}

    C -- No --> D{Relevance agent: legal-related}
    D -- No --> E[Out of scope - end]
    D -- Yes --> F[Ask user to rephrase]
    F -. up to 2x .-> A

    C -- Yes --> G{Ambiguous candidates}
    G -- No --> H[Return identified procedure]

    G -- Yes --> I{Disambiguator agent: enough info}
    I -- Yes --> H
    I -- No --> J[Ask discriminating question]
    J --> K{Question detector: reply or follow-up}
    K -- Reply --> I
    K -- Question --> L[Clarifier agent: explain term]
    L -. up to 3x .-> K
```

The original Spanish architecture diagram is preserved at
[`assets/workflow_original.png`](assets/workflow_original.png) for reference.

## How it works

### Retrieval
At startup, every catalog entry (`Trámite` plus `Descripción`) is embedded once with
`text-embedding-3-large`. At query time the user message is embedded and ranked against
the catalog by cosine similarity. Three thresholds shape the candidate set:

| Threshold       | Default | Role                                                          |
|-----------------|---------|---------------------------------------------------------------|
| `MIN_SCORE`     | `0.35`  | Top hit below this — query is treated as off-catalog.         |
| `RETRIEVAL_GAP` | `0.07`  | Candidates within this gap of the top hit enter the pool.     |
| `AMBIGUITY_GAP` | `0.05`  | Two top candidates inside this gap — disambiguator fires.     |

### Four LLM agents
- **Disambiguator** (`gpt-4.1`) — receives the ambiguous candidates and either
  classifies or returns one targeted follow-up question.
- **Relevance** (`gpt-4.1-mini`) — for off-catalog queries, decides whether the user
  is even asking about a legal matter.
- **Question detector** (`gpt-4.1-mini`) — when the user replies to a follow-up,
  decides whether the reply is an answer or a counter-question.
- **Clarifier** (`gpt-4.1`) — explains legal terminology in plain language when the
  user is confused by a follow-up question.

### Loop budgets
- Up to **5 disambiguation rounds** before the system gives up and returns a
  not-classifiable message naming the top remaining candidates.
- Up to **2 rephrase rounds** when the top score stays below `MIN_SCORE`.
- Up to **3 clarifications** per disambiguation round.

## Project layout

```
.
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── src/
│   ├── classifier.py             ← LegalProcedureClassifier (production pipeline)
│   ├── app_streamlit.py          ← Streamlit demo UI
│   └── build_embeddings.py       ← One-shot script to (re)build the embeddings file
├── data/
│   ├── procedures_catalog.xlsx   ← Procedure catalog (47 rows, in Spanish)
│   └── catalog_embeddings.npy    ← Precomputed catalog embeddings
├── notebooks/
│   └── walkthrough.ipynb         ← Annotated notebook walkthrough
└── assets/
    └── workflow_original.png     ← Original architecture diagram (Spanish)
```

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env       # then fill in API_KEY and BASE_URL
```

The pipeline targets any OpenAI-compatible endpoint (the original deployment used
Azure OpenAI). Set `BASE_URL` accordingly, for example
`https://<your-resource>.openai.azure.com/openai/v1/`.

If you change the catalog, regenerate embeddings (run from the project root):

```bash
python src/build_embeddings.py
```

## Running

All commands assume you are in the project root.

**Streamlit demo (recommended):**
```bash
streamlit run src/app_streamlit.py
```

**CLI:**
```bash
python src/classifier.py
```

**Notebook walkthrough:**
```bash
jupyter notebook notebooks/walkthrough.ipynb
```

## Notes

- Demo data only — not legal advice.
- The classifier is intentionally bilingual at the seams: English code and prompts on
  top of Spanish data, with explicit "reply in Spanish" instructions in the prompts so
  the user-facing conversation stays in Spanish.
