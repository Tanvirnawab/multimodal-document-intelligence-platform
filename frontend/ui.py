"""Document workspace. Talks to the API over HTTP and imports no backend code."""
import os

import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")
HEADERS = {"X-API-Key": os.environ.get("API_ACCESS_KEY", "")}
VISUALS = ("chart", "diagram", "image")
STATUS = {"queued": "Waiting", "processing": "Processing", "ready": "Ready", "failed": "Failed"}
CONFIDENCE = {"High": "green", "Medium": "orange", "Low": "red"}

st.set_page_config(page_title="Document Intelligence", page_icon=":material/find_in_page:", layout="wide")
state = st.session_state
state.setdefault("chat_id", None)
state.setdefault("messages", [])
state.setdefault("view", None)  # {"doc_id", "page", "highlight"}


def safe(text: str) -> str:
    """Text from documents, the model or the user, for Markdown. Dollar signs would start LaTeX and swallow financial
    figures. Images load by themselves, so a hostile document could use one to send evidence to another server."""
    return text.replace("$", r"\$").replace("![", r"!\[")


def api(method: str, path: str, **options) -> httpx.Response:
    """Call the API. Shows a message and stops the page when it cannot be reached."""
    try:
        response = httpx.request(method, API_URL + path, headers=HEADERS, timeout=300, **options)
    except httpx.HTTPError:
        st.error("The document service is not reachable. Start the API, then reload this page.")
        st.stop()
    if response.status_code == 401:
        st.error("The API rejected the access key. Set API_ACCESS_KEY for this interface.")
        st.stop()
    return response


def problem(response: httpx.Response) -> str:
    try:
        detail = response.json()["detail"]
    except (ValueError, KeyError):
        return "Something went wrong in the document service. Check its log."
    return detail if isinstance(detail, str) else "The request was not valid."


def open_page(doc_id: str, page: int | None, highlight: str = "") -> None:
    state.view = {"doc_id": doc_id, "page": page or 1, "highlight": highlight}
    state.page_input = page or 1


def open_chat(chat_id: str | None) -> None:
    state.chat_id = chat_id
    state.messages = api("GET", f"/chats/{chat_id}").json() if chat_id else []


# Library

def upload_panel() -> None:
    with st.expander("Add documents", icon=":material/upload_file:", expanded=not state.documents):
        st.caption("On the free Gemini tier, Google may use submitted content to improve its products. "
                   "Upload only documents you are allowed to share.")
        with st.form("upload", clear_on_submit=True, border=False):
            files = st.file_uploader("PDF, DOCX or image", accept_multiple_files=True,
                                     type=["pdf", "docx", "png", "jpg", "jpeg", "tif", "tiff", "webp", "bmp"])
            submitted = st.form_submit_button("Upload", type="primary", width="stretch")
        if submitted:
            failed = False
            for file in files:
                response = api("POST", "/documents", files={"file": (file.name, file.getvalue())})
                if response.is_error:
                    failed = True
                    st.error(safe(f"{file.name}: {problem(response)}"))
            if files and not failed:
                st.rerun()


@st.fragment(run_every=3)
def progress_panel(active_ids: list[str]) -> None:
    """Refreshes itself while documents are processing."""
    active = [doc for doc in api("GET", "/documents").json() if doc["id"] in active_ids]
    if any(doc["status"] in ("ready", "failed") for doc in active) or len(active) < len(active_ids):
        st.rerun(scope="app")
    for doc in active:
        done, total = doc["pages_done"], doc["pages"]
        label = f"{doc['name']}: {STATUS[doc['status']].lower()}"
        if doc["status"] == "processing" and total:
            label += ", indexing" if done >= total else f", page {done} of {total}"
        st.progress(min(done / total, 1.0) if total else 0.0, text=safe(label))


def library() -> list[str]:
    """Shows the library and returns the IDs of documents selected for questions."""
    st.subheader("Library")
    upload_panel()
    active = [doc["id"] for doc in state.documents if doc["status"] in ("queued", "processing")]
    if active:
        progress_panel(active)
    selected = []
    for doc in state.documents:
        if doc["status"] in ("queued", "processing"):
            continue
        with st.container(border=True):
            ready = doc["status"] == "ready"
            if st.checkbox(safe(doc["name"]), key=f"use-{doc['id']}", disabled=not ready, value=False):
                selected.append(doc["id"])
            if ready:
                st.caption(f"{doc['pages']} pages" if doc["paginated"] and doc["pages"] else "Cited by section, not page")
            else:
                st.error(safe(f"Could not be processed: {doc['error']}"))
            if doc["page_errors"]:
                st.warning(f"Pages not read: {', '.join(doc['page_errors'])}")
            left, right = st.columns(2)
            left.button("Open", key=f"open-{doc['id']}", disabled=not ready, width="stretch",
                        on_click=open_page, args=(doc["id"], 1))
            with right.popover("Delete", width="stretch"):
                st.write("Delete this document and everything extracted from it? Answers already in your chats are kept.")
                if st.button("Delete document", key=f"delete-{doc['id']}", type="primary"):
                    api("DELETE", f"/documents/{doc['id']}")
                    if state.view and state.view["doc_id"] == doc["id"]:
                        state.view = None
                    st.rerun()
    if state.documents:
        st.caption("Tick documents to limit questions to them. Tick several to compare them.")
    return selected


def chat_list() -> None:
    st.subheader("Chats")
    st.button("New chat", icon=":material/add:", on_click=open_chat, args=(None,), width="stretch")
    for chat in api("GET", "/chats").json()[:20]:
        st.button(safe(chat["title"]), key=f"chat-{chat['id']}", on_click=open_chat, args=(chat["id"],), width="stretch",
                  type="secondary" if chat["id"] != state.chat_id else "primary")


# Answers

def show_answer(answer: dict, key: str) -> None:
    if answer["error"]:
        st.warning(safe(answer["text"]))
    else:
        st.markdown(safe(answer["text"]))
        with st.expander(f"Confidence: :{CONFIDENCE[answer['confidence']]}[{answer['confidence']}]"):
            for reason in answer["reasons"]:
                st.write(safe(f"- {reason}"))
            for calc in answer["calculations"]:
                if calc["verified"]:
                    st.caption(safe(f"{calc['operation'].replace('_', ' ')}: {'; '.join(calc['inputs'])} gives "
                                    f"{calc['display']}"))
    for item in answer["citations"] or (answer["evidence"] if answer["error"] else []):
        name = item["label"].capitalize() or item["type"].capitalize()
        place = f"page {item['page']}" if item["page"] else " > ".join(item["section"]) or "no page"
        st.button(safe(f"[{item['number']}] {name}, {place}, {item['doc_name']}"), key=f"{key}-{item['number']}",
                  icon=":material/find_in_page:", disabled=item["page"] is None, on_click=open_page,
                  args=(item["doc_id"], item["page"], ",".join(item["element_ids"])))


def chat(selected: list[str]) -> None:
    st.subheader("Ask your documents")
    history = st.container(height=640, border=False)
    with history:
        if not state.messages:
            st.caption("Ask about text, tables or charts. Each answer lists the pages it relies on; select one to see "
                       "the evidence highlighted." if state.documents else "Add a document to begin.")
        for number, message in enumerate(state.messages):
            with st.chat_message(message["role"]):
                if message["role"] == "user":
                    st.write(safe(message["text"]))
                else:
                    show_answer(message, f"m{number}")
    ready = any(doc["status"] == "ready" for doc in state.documents)
    question = st.chat_input("Ask a question" if ready else "Waiting for a processed document", disabled=not ready)
    if question:
        with history, st.spinner("Finding evidence"):
            response = api("POST", "/ask", json={"question": question, "chat_id": state.chat_id, "doc_ids": selected or None})
        if response.is_error:
            st.error(problem(response))
        else:
            open_chat(response.json()["chat_id"])
            citations = state.messages[-1]["citations"]
            if citations and citations[0]["page"]:
                state.next_view = (citations[0]["doc_id"], citations[0]["page"], ",".join(citations[0]["element_ids"]))
            st.rerun()


# Source viewer

def table_frame(table: dict) -> pd.DataFrame:
    rows = [[""] * table["n_cols"] for _ in range(table["n_rows"])]
    for cell in table["cells"]:
        for row in range(cell["row"], min(cell["row"] + cell["row_span"], table["n_rows"])):
            for col in range(cell["col"], min(cell["col"] + cell["col_span"], table["n_cols"])):
                rows[row][col] = cell["text"]
    return pd.DataFrame(rows, columns=[f"c{n}" for n in range(table["n_cols"])])


def turn(step: int) -> None:
    open_page(state.view["doc_id"], state.view["page"] + step)


def page_tab(doc: dict) -> None:
    if not doc["paginated"]:
        st.info("This DOCX has no fixed pages. Install LibreOffice and upload it again to see pages.")
        return
    page, total = state.view["page"], doc["pages"]
    previous, number, following = st.columns([1, 2, 1], vertical_alignment="bottom")
    previous.button("Previous", disabled=page <= 1, on_click=turn, args=(-1,), width="stretch")
    number.number_input(f"Page (of {total})", 1, total, key="page_input",
                        on_change=lambda: open_page(state.view["doc_id"], state.page_input))
    following.button("Next", disabled=page >= total, on_click=turn, args=(1,), width="stretch")
    response = api("GET", f"/documents/{doc['id']}/pages/{page}/image", params={"highlight": state.view["highlight"]})
    if response.is_error:
        st.error(problem(response))
    else:
        note = "evidence highlighted" if state.view["highlight"] else "no highlight"
        st.image(response.content, caption=safe(f"{doc['name']}, page {page}, {note}"), width="stretch")


def elements_tab(doc: dict, kinds: tuple[str, ...], empty: str) -> None:
    elements = [e for kind in kinds for e in api("GET", f"/documents/{doc['id']}/elements", params={"type": kind}).json()]
    if not elements:
        st.caption(empty)
        return
    names = {e["id"]: f"Page {e['page'] or '-'}: {e['caption'] or 'no caption'}"[:90] for e in elements}
    chosen = st.selectbox("Select", list(names), format_func=names.get, key=f"select-{kinds[0]}-{doc['id']}")
    element = next(e for e in elements if e["id"] == chosen)
    if element["table"]:
        if element["table"]["unit"]:
            st.caption(f"Amounts in {element['table']['unit']}s")
        st.dataframe(table_frame(element["table"]), hide_index=True, width="stretch")
    if element["crop"]:
        image = api("GET", f"/elements/{element['id']}/crop")
        if not image.is_error:
            st.image(image.content, caption="Original", width="stretch")
    if element["page"]:
        st.button("Show on page", key=f"show-{element['id']}", on_click=open_page,
                  args=(doc["id"], element["page"], element["id"]))


def reports_tab(doc: dict) -> None:
    st.caption("Each report is generated once and stored.")
    if st.button("Summarise document", width="stretch"):
        with st.spinner("Reading the document"):
            response = api("POST", f"/documents/{doc['id']}/summary")
        state[f"summary-{doc['id']}"] = {"error": problem(response)} if response.is_error else response.json()
    if summary := state.get(f"summary-{doc['id']}"):
        if "error" in summary:
            st.error(summary["error"])
        else:
            st.write(safe(summary["overview"]))
            for point in summary["key_points"]:
                pages = f" (page {', '.join(map(str, point['pages']))})" if point["pages"] else ""
                st.write(safe(f"- {point['text']}{pages}"))
    if st.button("Analyse financials", width="stretch"):
        with st.spinner("Reading the financial statements"):
            response = api("POST", f"/documents/{doc['id']}/financials")
        if response.is_error:
            st.error(problem(response))
        else:
            state[f"financials-{doc['id']}"] = response.json()
    if answer := state.get(f"financials-{doc['id']}"):
        show_answer(answer, f"fin-{doc['id']}")


def viewer() -> None:
    st.subheader("Source")
    doc = next((d for d in state.documents if state.view and d["id"] == state.view["doc_id"]), None)
    if doc is None:
        st.caption("Open a document, or select a citation.")
        return
    page, tables, figures, reports = st.tabs(["Page", "Tables", "Figures", "Reports"])
    with page:
        page_tab(doc)
    with tables:
        elements_tab(doc, ("table",), "No tables were found in this document.")
    with figures:
        elements_tab(doc, VISUALS, "No charts or images were found in this document.")
    with reports:
        reports_tab(doc)


if target := state.pop("next_view", None):  # set after an answer; widgets can only be changed before they are drawn
    open_page(*target)
elif state.view:
    state.setdefault("page_input", state.view["page"])
state.documents = api("GET", "/documents").json()
with st.sidebar:
    chosen_documents = library()
    chat_list()
chat_column, viewer_column = st.columns([1, 1], gap="large")
with chat_column:
    chat(chosen_documents)
with viewer_column:
    viewer()
