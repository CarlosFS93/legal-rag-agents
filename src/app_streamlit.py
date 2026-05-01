"""
LexAssist — Streamlit demo for the legal procedure classifier.

Run:
    streamlit run app_streamlit.py
"""

import os
import sys
import logging

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from classifier import LegalProcedureClassifier

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


st.set_page_config(
    page_title="LexAssist · Legal Procedure Classifier",
    page_icon="⚖️",
    layout="centered",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>
    #MainMenu, footer, [data-testid="stToolbar"] { display: none !important; }

    [data-testid="stSidebar"] { background-color: #1B2A3D !important; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {
        color: #C8D6E5 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2 {
        color: #FFFFFF !important;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_classifier():
    from dotenv import load_dotenv
    load_dotenv()

    api_key = os.environ.get("API_KEY")
    base_url = os.environ.get("BASE_URL")
    catalog_path = os.environ.get("CATALOG_PATH", "data/procedures_catalog.xlsx")
    embeddings_path = os.environ.get("EMBEDDINGS_PATH", "data/catalog_embeddings.npy")

    if not api_key or not base_url:
        return None

    try:
        return LegalProcedureClassifier(
            api_key=api_key,
            base_url=base_url,
            catalog_path=catalog_path,
            embeddings_path=embeddings_path,
        )
    except Exception as e:
        logger.error(f"Error initializing classifier: {e}")
        return None


classifier = load_classifier()


def init_session():
    defaults = {
        "messages": [],
        "state": "awaiting_query",
        "original_query": None,
        "context": None,
        "disamb_rounds": 0,
        "low_score_retries": 0,
        "current_question": None,
        "clarifications": 0,
        "ambiguous_hits_data": [],
        "pending_example": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_conversation():
    for k, v in {
        "messages": [], "state": "awaiting_query",
        "original_query": None, "context": None,
        "disamb_rounds": 0, "low_score_retries": 0,
        "current_question": None, "clarifications": 0,
        "ambiguous_hits_data": [], "pending_example": None,
    }.items():
        st.session_state[k] = v


init_session()


with st.sidebar:
    st.markdown("## ⚖️ LexAssist")
    st.caption("Legal procedure classifier")
    st.divider()

    if st.button("🔄 New conversation", use_container_width=True):
        reset_conversation()
        st.rerun()

    st.divider()

    if classifier:
        st.success("System online", icon="✅")
    else:
        st.error("Classifier unavailable")

    st.divider()
    st.caption("Demo prototype · v1.0")


def render_result_card(data):
    result_type = data.get("type", "")
    procedure = data.get("procedure", "")
    message = data.get("message", "")
    scores = data.get("scores", [])

    if result_type == "classified":
        border_color, label_color, label = "#2E7D5B", "#2E7D5B", "✓ PROCEDURE IDENTIFIED"
    elif result_type == "out_of_scope":
        border_color, label_color, label = "#C0392B", "#C0392B", "✗ OUT OF SCOPE"
    else:
        border_color, label_color, label = "#B8860B", "#B8860B", "⚠ NOT CLASSIFIABLE"

    procedure_html = (
        f'<div style="font-size:18px;font-weight:600;color:#1A1A2E;margin:6px 0 10px;">{procedure}</div>'
        if procedure else ""
    )

    scores_html = ""
    if scores:
        rows = ""
        for s in scores:
            pct = round(s["score"] * 100)
            rows += f'''
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:5px;font-size:13px;">
                <span style="flex:1;color:#5A5A72;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;"
                      title="{s['procedure']}">{s['procedure']}</span>
                <div style="width:100px;height:5px;background:#E2DDD5;border-radius:3px;overflow:hidden;">
                    <div style="width:{pct}%;height:100%;background:#2D5F8A;border-radius:3px;"></div>
                </div>
                <span style="width:34px;text-align:right;color:#8E8EA0;font-size:12px;font-weight:500;">{pct}%</span>
            </div>'''
        scores_html = f'''
        <div style="margin-top:12px;padding-top:12px;border-top:1px solid #E2DDD5;">
            <div style="font-size:10px;font-weight:600;text-transform:uppercase;letter-spacing:0.05em;color:#8E8EA0;margin-bottom:8px;">
                Similarity scores
            </div>
            {rows}
        </div>'''

    return f'''
    <div style="background:white;border-radius:12px;padding:18px 20px;border:1px solid #E2DDD5;
                border-left:3.5px solid {border_color};box-shadow:0 1px 4px rgba(0,0,0,0.04);margin:4px 0;">
        <div style="font-size:10px;font-weight:700;letter-spacing:0.07em;color:{label_color};margin-bottom:4px;">
            {label}
        </div>
        {procedure_html}
        <div style="font-size:13.5px;color:#5A5A72;line-height:1.6;">{message}</div>
        {scores_html}
    </div>'''


def get_ambiguous_hits_df():
    import pandas as pd
    data = st.session_state.get("ambiguous_hits_data", [])
    if data:
        return pd.DataFrame(data)
    return pd.DataFrame(columns=["Trámite", "Descripción"])


def process_message(user_input):
    state = st.session_state.state

    if state == "awaiting_query":
        return _process_new_query(user_input)
    if state == "awaiting_reply":
        return _process_reply(user_input)
    if state == "awaiting_rephrase":
        return _process_rephrase(user_input)

    reset_conversation()
    return _process_new_query(user_input)


def _process_new_query(message):
    st.session_state.original_query = message
    st.session_state.context = None
    st.session_state.disamb_rounds = 0
    st.session_state.low_score_retries = 0

    result = classifier.classify(
        message=message, extra_context=None,
        disambiguation_rounds=0, low_score_retries=0,
    )
    return _handle_result(result)


def _process_reply(user_reply):
    current_question = st.session_state.current_question or ""
    is_question = classifier.is_user_question(current_question, user_reply)

    if is_question and st.session_state.clarifications < classifier.MAX_CLARIFICATIONS:
        st.session_state.clarifications += 1
        ambiguous_hits = get_ambiguous_hits_df()
        explanation = classifier.clarify(current_question, user_reply, ambiguous_hits)
        return {"type": "clarification", "message": explanation, "finished": False}

    if is_question:
        return {
            "type": "notice",
            "message": "No more clarifications available right now. Please reply with whatever information you have.",
            "finished": False,
        }

    prev_context = st.session_state.context or ""
    st.session_state.context = (
        f"{prev_context}\nInformación adicional del cliente: {user_reply}".strip()
    )

    result = classifier.classify(
        message=st.session_state.original_query,
        extra_context=st.session_state.context,
        disambiguation_rounds=st.session_state.disamb_rounds,
        low_score_retries=st.session_state.low_score_retries,
    )
    return _handle_result(result)


def _process_rephrase(new_message):
    st.session_state.original_query = new_message
    st.session_state.context = None

    result = classifier.classify(
        message=new_message, extra_context=None,
        disambiguation_rounds=st.session_state.disamb_rounds,
        low_score_retries=st.session_state.low_score_retries,
    )
    return _handle_result(result)


def _handle_result(result):
    result_type = result["type"]
    scores = result.get("scores", [])

    if result_type == "classified":
        st.session_state.state = "awaiting_query"
        return {
            "type": "classified", "procedure": result["procedure"],
            "message": result["message"], "scores": scores, "finished": True,
        }

    if result_type == "question":
        st.session_state.state = "awaiting_reply"
        st.session_state.current_question = result["message"]
        st.session_state.disamb_rounds = result["disambiguation_rounds"]
        st.session_state.low_score_retries = result["low_score_retries"]
        st.session_state.clarifications = 0

        if "ambiguous_hits" in result and result["ambiguous_hits"] is not None:
            st.session_state.ambiguous_hits_data = [
                {"Trámite": str(row.get("Trámite", "")), "Descripción": str(row.get("Descripción", ""))}
                for _, row in result["ambiguous_hits"].iterrows()
            ]

        return {"type": "question", "message": result["message"], "scores": scores, "finished": False}

    if result_type == "rephrase":
        st.session_state.state = "awaiting_rephrase"
        st.session_state.low_score_retries = result["low_score_retries"]
        return {"type": "rephrase", "message": result["message"], "scores": scores, "finished": False}

    st.session_state.state = "awaiting_query"
    return {"type": result_type, "message": result["message"], "scores": scores, "finished": True}


if st.session_state.pending_example:
    example = st.session_state.pending_example
    st.session_state.pending_example = None

    st.session_state.messages.append({"role": "user", "content": example})
    response = process_message(example)
    st.session_state.messages.append({"role": "assistant", "content": response})

    if response.get("finished"):
        st.session_state.state = "awaiting_query"


# Welcome screen
if not st.session_state.messages:
    st.markdown("")
    st.markdown(
        '<div style="text-align:center;padding:20px 0 8px;">'
        '<div style="width:56px;height:56px;background:#2D5F8A;border-radius:14px;'
        'display:inline-flex;align-items:center;justify-content:center;'
        'box-shadow:0 4px 16px rgba(45,95,138,0.25);font-size:26px;">⚖️</div>'
        '</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<h2 style="text-align:center;font-weight:600;margin-bottom:4px;">Legal Procedure Assistant</h2>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p style="text-align:center;color:#5A5A72;font-size:15px;max-width:500px;margin:0 auto 28px;line-height:1.6;">'
        'Describe your legal situation in your own words and the system will identify '
        'the matching judicial procedure. Queries are processed in Spanish.'
        '</p>',
        unsafe_allow_html=True,
    )

    examples = [
        "Quiero reclamar una deuda que no me pagan",
        "Me han despedido y quiero impugnarlo",
        "Necesito tramitar una herencia",
        "Quiero divorciarme de mutuo acuerdo",
    ]

    col1, col2 = st.columns(2)
    for i, ex in enumerate(examples):
        with (col1 if i % 2 == 0 else col2):
            if st.button(ex, key=f"ex_{i}", use_container_width=True):
                st.session_state.pending_example = ex
                st.rerun()

    st.markdown("")

# Message history
for msg in st.session_state.messages:
    avatar = "⚖️" if msg["role"] == "assistant" else "👤"
    with st.chat_message(msg["role"], avatar=avatar):
        if msg["role"] == "assistant" and isinstance(msg["content"], dict):
            data = msg["content"]
            if data["type"] in ("classified", "not_classifiable", "out_of_scope"):
                st.markdown(render_result_card(data), unsafe_allow_html=True)
            else:
                st.markdown(data["message"])
        else:
            st.markdown(msg["content"])

placeholder_map = {
    "awaiting_query": "Describe your legal query...",
    "awaiting_reply": "Type your reply...",
    "awaiting_rephrase": "Rephrase your query...",
}
placeholder = placeholder_map.get(st.session_state.state, "Type your message...")

if classifier:
    if user_input := st.chat_input(placeholder):
        st.session_state.messages.append({"role": "user", "content": user_input})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="⚖️"):
            with st.spinner("Analyzing..."):
                response = process_message(user_input)

            if response["type"] in ("classified", "not_classifiable", "out_of_scope"):
                st.markdown(render_result_card(response), unsafe_allow_html=True)
            else:
                st.markdown(response["message"])

        st.session_state.messages.append({"role": "assistant", "content": response})

        if response.get("finished"):
            st.session_state.state = "awaiting_query"
else:
    st.error("⚠️ Classifier unavailable. Set `API_KEY` and `BASE_URL` in your `.env` file.")
