"""
Legal procedure classifier.

Takes a free-text query in Spanish, retrieves the closest procedures from a
catalog using cosine similarity over precomputed embeddings, and routes the
result through one of four LLM agents (disambiguator, relevance filter,
question detector, clarifier) until a single procedure can be identified
or the query is declared out of scope.

The catalog and the user-facing messages remain in Spanish because the
underlying procedures are Spanish-jurisdiction artefacts and the end user
is a Spanish speaker. The codebase, prompts, and operator surface are in
English; the prompts explicitly instruct the LLM to reply in Spanish so the
end-user experience stays consistent.
"""

import logging
import os

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

logger = logging.getLogger(__name__)


class LegalProcedureClassifier:

    # Maximum cosine-distance gap from top hit to still be a retrieval candidate.
    RETRIEVAL_GAP = 0.07
    # Below this gap, two top hits are considered ambiguous (LLM disambiguates).
    AMBIGUITY_GAP = 0.05
    # Top hit must clear this absolute score, otherwise we treat as "off-catalog".
    MIN_SCORE = 0.35

    MAX_DISAMBIGUATION_ROUNDS = 5
    MAX_LOW_SCORE_RETRIES = 2
    MAX_CLARIFICATIONS = 3

    # User-facing messages stay in Spanish: the end user is a Spanish speaker.
    MSG_NOT_CLASSIFIABLE = (
        "Lamentamos no haber podido clasificar su consulta de forma automática. "
        "No ha sido posible diferenciar con una precisión razonable entre las categorías "
        "{categorias}. "
        "Le facilitamos el siguiente correo electrónico para que pueda derivar su consulta "
        "a un profesional especializado: consulta.tramites@ejemplo.com"
    )

    MSG_LOW_SCORE = (
        "No hemos encontrado ninguna categoría que se ajuste a su consulta. "
        "Le facilitamos el siguiente correo electrónico para que pueda derivar su consulta "
        "a un profesional especializado: consulta.tramites@ejemplo.com"
    )

    MSG_OUT_OF_SCOPE = (
        "Este es un asistente de clasificación de trámites judiciales. "
        "Solo podemos ayudarle con consultas relacionadas con procedimientos legales y judiciales. "
        "Si tiene alguna consulta de este tipo, por favor reformule su mensaje."
    )

    MSG_REPHRASE = (
        "No hemos podido identificar su trámite. "
        "¿Podría ser más específico o expresar su consulta en otras palabras?"
    )

    def __init__(self, api_key, base_url, catalog_path, embeddings_path,
                 emb_model="text-embedding-3-large",
                 cls_model="gpt-4.1",
                 rel_model="gpt-4.1-mini"):
        self.client = OpenAI(api_key=api_key, base_url=base_url)
        self.emb_model = emb_model
        self.cls_model = cls_model
        self.rel_model = rel_model

        self.catalog_df = pd.read_excel(catalog_path)
        self.catalog_df = self.catalog_df.dropna(subset=["Trámite"]).reset_index(drop=True)

        self.embeddings = np.load(embeddings_path)
        assert len(self.catalog_df) == self.embeddings.shape[0], (
            f"Mismatch: catalog has {len(self.catalog_df)} rows "
            f"but embeddings has {self.embeddings.shape[0]}"
        )
        logger.info(
            f"Classifier ready: {len(self.catalog_df)} procedures, embeddings {self.embeddings.shape}"
        )

    # --- Public API ---

    def is_user_question(self, system_question, user_reply):
        result = self._question_detector_agent(system_question, user_reply)
        return "IS_QUESTION" in result

    def clarify(self, system_question, user_doubt, ambiguous_hits):
        return self._clarifier_agent(system_question, user_doubt, ambiguous_hits)

    def classify(self, message, extra_context=None,
                 disambiguation_rounds=0, low_score_retries=0):
        full_message = message
        if extra_context:
            full_message = f"{message}\n\n{extra_context}"

        result = self._classify_internal(full_message)

        if result["type"] in ("direct", "disambiguated"):
            logger.info(f"Classified ({result['type']}): {result['procedure']}")
            return {
                "type": "classified",
                "procedure": result["procedure"],
                "message": (
                    f"Según la información proporcionada, su consulta corresponde "
                    f"al trámite: {result['procedure']}."
                ),
                "confidence": result["type"],
                "scores": self._top_scores(result["hits"]),
                "disambiguation_rounds": disambiguation_rounds,
                "low_score_retries": low_score_retries,
            }

        if result["type"] == "needs_info":
            if disambiguation_rounds < self.MAX_DISAMBIGUATION_ROUNDS:
                logger.info(f"Disambiguation needed (round {disambiguation_rounds + 1})")
                return {
                    "type": "question",
                    "procedure": None,
                    "message": result["question"],
                    "confidence": None,
                    "scores": self._top_scores(result["hits"]),
                    "ambiguous_hits": result["ambiguous_hits"],
                    "disambiguation_rounds": disambiguation_rounds + 1,
                    "low_score_retries": low_score_retries,
                }
            names = [
                str(row["Trámite"])
                for _, row in result["ambiguous_hits"].iterrows()
                if pd.notna(row["Trámite"])
            ][:3]
            joined = " y ".join([", ".join(names[:-1]), names[-1]]) if len(names) > 1 else names[0]
            msg = self.MSG_NOT_CLASSIFIABLE.format(categorias=joined)
            logger.info(f"Not classifiable after {disambiguation_rounds} disambiguation rounds")
            return {
                "type": "not_classifiable",
                "procedure": None,
                "message": msg,
                "confidence": None,
                "scores": self._top_scores(result["hits"]),
                "disambiguation_rounds": disambiguation_rounds,
                "low_score_retries": low_score_retries,
            }

        if result["type"] == "low_score":
            relevance = self._relevance_agent(full_message)
            if "NOT_RELEVANT" in relevance:
                logger.info("Query is out of scope")
                return {
                    "type": "out_of_scope",
                    "procedure": None,
                    "message": self.MSG_OUT_OF_SCOPE,
                    "confidence": None,
                    "scores": self._top_scores(result["hits"]),
                    "disambiguation_rounds": disambiguation_rounds,
                    "low_score_retries": low_score_retries,
                }
            if low_score_retries < self.MAX_LOW_SCORE_RETRIES:
                logger.info(f"Low score, asking for rephrase (retry {low_score_retries + 1})")
                return {
                    "type": "rephrase",
                    "procedure": None,
                    "message": self.MSG_REPHRASE,
                    "confidence": None,
                    "scores": self._top_scores(result["hits"]),
                    "disambiguation_rounds": disambiguation_rounds,
                    "low_score_retries": low_score_retries + 1,
                }
            logger.info(f"Low score after {low_score_retries} rephrase attempts")
            return {
                "type": "not_classifiable",
                "procedure": None,
                "message": self.MSG_LOW_SCORE,
                "confidence": None,
                "scores": self._top_scores(result["hits"]),
                "disambiguation_rounds": disambiguation_rounds,
                "low_score_retries": low_score_retries,
            }

    # --- Private ---

    def _top_scores(self, hits, n=3):
        return [
            {"procedure": row["Trámite"], "score": round(float(row["score"]), 4)}
            for _, row in hits.head(n).iterrows()
        ]

    def _embed_query(self, text):
        resp = self.client.embeddings.create(model=self.emb_model, input=text)
        return np.array(resp.data[0].embedding, dtype=np.float32)

    def _cosine_sim(self, query_vec, mat):
        q = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        M = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)
        return M @ q

    def _retrieve_top_k(self, message, k=16):
        q_vec = self._embed_query(message)
        sims = self._cosine_sim(q_vec, self.embeddings)
        idx_sorted = np.argsort(-sims)

        top_score = sims[idx_sorted[0]]
        mask = (top_score - sims[idx_sorted]) < self.RETRIEVAL_GAP
        idx = idx_sorted[mask]

        if len(idx) < 3:
            idx = idx_sorted[:3]
        elif len(idx) > k:
            idx = idx[:k]

        hits = self.catalog_df.iloc[idx].copy()
        hits["score"] = sims[idx]
        return hits

    # The four LLM agents.
    # Prompts are in English so an English-speaking reader can follow the logic.
    # Inputs (the user message, the catalog descriptions) are in Spanish, and
    # the prompts instruct the LLM to reply in Spanish so the end user keeps
    # receiving Spanish output. Inference-cue examples are also kept in Spanish
    # because they are triggers for Spanish input.

    def _disambiguator_agent(self, message, ambiguous_hits):
        candidates_detail = "\n\n".join(
            f"- {row['Trámite']} (score: {row['score']:.4f})\n  Description: {row['Descripción']}"
            for _, row in ambiguous_hits.iterrows()
        )

        prompt = f"""You are an expert agent on Spanish legal procedures, classifying user queries.
You are in an iterative loop: on each turn you may either CLASSIFY or ask ONE QUESTION.
The user's message is in Spanish; if you ask a question, ask it in Spanish.

## CANDIDATE CATEGORIES
{candidates_detail}

## CLIENT MESSAGE (includes the original message and any additional information they have provided)
\"\"\"{message}\"\"\"

## INSTRUCTIONS

### Step 1: Extract every known fact
Read the ENTIRE message, including any "Información adicional" sections.
Internally list every relevant data point, including implicit ones.
Inference cues (Spanish triggers → legal domain):
- "finiquito" or "me despidieron" → employment relationship
- "mi casero" → tenancy
- "accidente de tráfico" → tort / non-contractual liability
- "me deben dinero de un trabajo" → employment relationship
Do not ignore information just because the user does not use precise legal terminology.

### Step 2: Evaluate each candidate
For each category, decide:
- DISCARDED: at least one known fact is INCOMPATIBLE with this category.
- CONFIRMED: every defining criterion is confirmed by the facts.
- PENDING: not incompatible, not yet confirmed.

### Step 3: Decide

Case A — exactly ONE category remains CONFIRMED or PENDING (all others DISCARDED):
→ Reply with CLASSIFY.
→ Only if you can internally justify, with concrete facts from the message,
  why every other category is discarded. Not by guess, not by probability.

Case B — SEVERAL categories remain PENDING:
→ Identify the criterion that BEST separates the pending categories.
→ Formulate ONE clear, direct question about that criterion.
→ Pick the question that discards as many categories as possible with one answer.
→ Do NOT ask about something that can already be inferred from the message.

Case C — one category looks more probable but you cannot DISCARD the others with concrete facts:
→ This is Case B. Do NOT classify by probability. Ask.

## RESPONSE FORMAT
Reply ONLY with one of these two options (no explanations, no reasoning shown):

CLASSIFY: <exact category name>

or

QUESTION: <one clear, direct question, written in Spanish>""".strip()

        resp = self.client.chat.completions.create(
            model=self.cls_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    def _relevance_agent(self, message):
        prompt = f"""You are a relevance filter for an assistant that classifies Spanish judicial procedures.
Decide whether the following user message (written in Spanish) is related to legal or judicial
matters: procedures, lawsuits, inheritances, debts, contracts, claims, or any legal topic.

User message:
\"\"\"{message}\"\"\"

Reply with EXACTLY one of:
- RELEVANT — the message is related to legal or judicial matters, even loosely.
- NOT_RELEVANT — the message has no relation to legal or judicial matters.""".strip()

        resp = self.client.chat.completions.create(
            model=self.rel_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    def _question_detector_agent(self, system_question, user_reply):
        prompt = f"""You are a classifier. The system has asked the user a follow-up question
(written in Spanish) to disambiguate their legal procedure. Decide whether the user's reply
is a QUESTION (a doubt, a request for clarification, or "I don't understand") or an ANSWER
(supplies information, even partial or imprecise).

System question:
\"\"\"{system_question}\"\"\"

User reply:
\"\"\"{user_reply}\"\"\"

Reply with EXACTLY one of:
- IS_QUESTION — the user is asking, requesting clarification, or saying they don't understand.
- IS_ANSWER — the user supplies information or actually responds to what was asked.""".strip()

        resp = self.client.chat.completions.create(
            model=self.rel_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        return resp.choices[0].message.content.strip()

    def _clarifier_agent(self, system_question, user_doubt, ambiguous_hits):
        candidates_detail = "\n\n".join(
            f"- {row['Trámite']}\n  Description: {row['Descripción']}"
            for _, row in ambiguous_hits.iterrows()
        )

        prompt = f"""You are an expert assistant on Spanish legal procedures. The system asked the
user a follow-up question to classify their procedure, but the user did not understand and is
asking back. Reply to the user IN SPANISH (they are a Spanish speaker).

Your task:
1. Answer the user's doubt directly, in clear and simple Spanish.
2. If the user asks about a specific legal term, briefly explain it in plain language.
3. Do NOT repeat the question the system already asked. The user has already seen it.
   Just clarify whatever they did not understand.

System question (for your context — do NOT repeat it):
\"\"\"{system_question}\"\"\"

User doubt:
\"\"\"{user_doubt}\"\"\"

Categories the system is trying to distinguish:
{candidates_detail}

Reply with the clarification only, briefly and directly, in Spanish.""".strip()

        resp = self.client.chat.completions.create(
            model=self.cls_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        return resp.choices[0].message.content.strip()

    def _classify_internal(self, message):
        hits = self._retrieve_top_k(message)
        scores = hits["score"].values

        if scores[0] < self.MIN_SCORE:
            return {"procedure": None, "type": "low_score", "hits": hits}

        ambiguous_mask = (scores[0] - scores) < self.AMBIGUITY_GAP
        n_ambiguous = ambiguous_mask.sum()

        if n_ambiguous > 1:
            ambiguous_hits = hits[ambiguous_mask]
            logger.debug(f"Ambiguity detected: {n_ambiguous} candidates")
            for _, row in ambiguous_hits.iterrows():
                logger.debug(f"  {row['score']:.4f} | {row['Trámite']}")

            result = self._disambiguator_agent(message, ambiguous_hits)

            if result.startswith("CLASSIFY:"):
                procedure = result.replace("CLASSIFY:", "").strip().split("\n")[0].strip()
                return {"procedure": procedure, "type": "disambiguated", "hits": hits}
            if result.startswith("QUESTION:"):
                question = result.replace("QUESTION:", "").strip()
                return {
                    "procedure": None,
                    "question": question,
                    "type": "needs_info",
                    "hits": hits,
                    "ambiguous_hits": ambiguous_hits,
                }

        return {"procedure": hits.iloc[0]["Trámite"], "type": "direct", "hits": hits}


# --- Test CLI ---

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)

    api_key = os.environ.get("API_KEY")
    base_url = os.environ.get("BASE_URL")

    if not api_key or not base_url:
        print("API_KEY and BASE_URL must be set in your .env file")
        exit(1)

    classifier = LegalProcedureClassifier(
        api_key=api_key,
        base_url=base_url,
        catalog_path=os.environ.get("CATALOG_PATH", "data/procedures_catalog.xlsx"),
        embeddings_path=os.environ.get("EMBEDDINGS_PATH", "data/catalog_embeddings.npy"),
    )

    print("\n=== Legal Procedure Classifier ===")
    print("Type 'exit' to quit.\n")

    while True:
        query = input("Your query: ").strip()
        if query.lower() in ("exit", "quit"):
            break

        context = None
        disamb_rounds = 0
        low_score = 0

        while True:
            result = classifier.classify(
                message=query,
                extra_context=context,
                disambiguation_rounds=disamb_rounds,
                low_score_retries=low_score,
            )

            print(f"\n{result['message']}")

            if result["type"] == "classified":
                break

            if result["type"] == "question":
                current_question = result["message"]
                ambiguous_hits = result["ambiguous_hits"]
                clarifications = 0

                while True:
                    reply = input("\nYour reply: ").strip()

                    if classifier.is_user_question(current_question, reply) and \
                            clarifications < classifier.MAX_CLARIFICATIONS:
                        clarifications += 1
                        explanation = classifier.clarify(current_question, reply, ambiguous_hits)
                        print(f"\n{explanation}")
                    elif classifier.is_user_question(current_question, reply):
                        print("\nNo more clarifications available.")
                        print("Please reply with whatever information you have.")
                    else:
                        break

                context = f"{context or ''}\nInformación adicional del cliente: {reply}".strip()
                disamb_rounds = result["disambiguation_rounds"]
                continue

            if result["type"] == "rephrase":
                query = input("\nYour reply: ").strip()
                context = None
                low_score = result["low_score_retries"]
                continue

            # not_classifiable or out_of_scope: terminal
            break

        print()
