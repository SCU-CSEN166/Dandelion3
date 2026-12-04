"""
Lightweight local web UI for the pipeline -- no terminal flags required.

Run from the webapp folder (so the cream theme in .streamlit/config.toml
is picked up):
    cd webapp && streamlit run app.py

Wraps the exact same ingest -> run_hidden_tests chain as run.py, with
drag-and-drop file upload in place of a command-line path, so someone who
isn't comfortable with the terminal can still run the pipeline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from ingest import load_messages  # noqa: E402
from run_hidden_tests import run_hidden_tests  # noqa: E402

AUDIO_EXTS = (".opus", ".ogg", ".m4a", ".mp3", ".wav", ".aac", ".amr", ".mp4")

st.set_page_config(page_title="Dandelion Africa Pipeline", page_icon="🌼", layout="centered")

st.markdown(
    """
    <style>
    section[data-testid="stFileUploaderDropzone"] {
        min-height: 260px;
        border-radius: 14px;
        border: 2px dashed #D9A62E;
    }
    section[data-testid="stFileUploaderDropzone"] svg {
        width: 2.5rem;
        height: 2.5rem;
    }
    section[data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size: 1.15rem;
    }
    .header-bar {
        background-color: #F2E6C9;
        border: 1px solid #D9A62E;
        padding: 1rem 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .header-bar h1 {
        margin: 0;
        color: #3B2F2F;
        font-size: 2rem;
    }
    </style>
    <div class="header-bar"><h1>Dandelion Africa Activity Pipeline</h1></div>
    """,
    unsafe_allow_html=True,
)
st.write(
    "Upload a WhatsApp chat export (`.txt`), a transcripts workbook (`.xlsx`), "
    "a `.json`/`.csv` of messages, or one or more voice-note recordings, and "
    "get back a structured, anonymized activity log."
)

with st.expander("Advanced settings"):
    asr_model = st.selectbox(
        "Whisper model (used for audio)",
        ["openai/whisper-small", "openai/whisper-large-v3"],
    )
    relevance_model = st.text_input("Relevance model", "facebook/bart-large-mnli")
    ner_model = st.text_input("Anonymization model", "dslim/bert-base-NER")
    embedding_model = st.text_input("Embedding model", "sentence-transformers/all-MiniLM-L6-v2")

SINGLE_FILE_EXTS = (".txt", ".xlsx", ".json", ".csv")

uploaded_files = st.file_uploader(
    "Drop file(s) here",
    type=["txt", "xlsx", "json", "csv"] + [ext.lstrip(".") for ext in AUDIO_EXTS],
    accept_multiple_files=True,
)

single_file_uploads = [f for f in uploaded_files or [] if f.name.lower().endswith(SINGLE_FILE_EXTS)]
if single_file_uploads and uploaded_files and len(uploaded_files) > 1:
    st.error("Upload either a single .txt/.xlsx/.json/.csv file, or one or more audio recordings -- not a mix.")
elif st.button("Run pipeline", type="primary", disabled=not uploaded_files):
    import tempfile

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        for f in uploaded_files:
            (tmp_path / f.name).write_bytes(f.getvalue())

        single = uploaded_files[0] if len(uploaded_files) == 1 else None
        input_path = (
            tmp_path / single.name
            if single and single.name.lower().endswith(SINGLE_FILE_EXTS)
            else tmp_path
        )

        with st.spinner("Loading input (the first run also downloads models -- can take a few minutes)..."):
            messages, media_only = load_messages(input_path, asr_model=asr_model)

        if not messages:
            st.warning("Nothing to process -- no text messages after ingestion.")
        else:
            if media_only:
                st.info(f"Set aside {len(media_only)} media-only message(s).")

            with st.spinner("Classifying, extracting, clustering, and anonymizing..."):
                results = run_hidden_tests(messages, relevance_model, ner_model, embedding_model)

            st.session_state["results"] = results

if "results" in st.session_state:
    results = st.session_state["results"]

    import pandas as pd

    df = pd.DataFrame(results)
    events_df = df[df["relevance"] == "Event"]
    canonical = events_df[events_df["duplicate_of"] == "none"]
    n_chitchat = len(df) - len(events_df)

    # Roll each duplicate report into the canonical event it was merged
    # into, so the same real-world activity only shows up once.
    duplicate_reports: dict = {}
    for _, row in events_df[events_df["duplicate_of"] != "none"].iterrows():
        duplicate_reports.setdefault(row["duplicate_of"], []).append(row["Message_id"])

    st.success(
        f"Done: {len(df)} message(s) -> {len(canonical)} event(s), "
        f"{n_chitchat} chit-chat, {len(events_df) - len(canonical)} duplicate report(s) merged in."
    )
    st.download_button(
        "Download full CSV (all rows, includes duplicates)",
        df.to_csv(index=False).encode("utf-8"),
        file_name="pipeline_output.csv",
        mime="text/csv",
    )

    tab_events, tab_chitchat = st.tabs([f"Events ({len(canonical)})", f"Chit-chat ({n_chitchat})"])

    with tab_events:
        if canonical.empty:
            st.caption("No activity events found.")
        else:
            export_df = canonical[["Message_id", "activity_type", "participants", "anonymized_text"]].copy()
            export_df["also_reported_in"] = canonical["Message_id"].map(
                lambda mid: ", ".join(str(i) for i in duplicate_reports.get(mid, []))
            )
            st.download_button(
                "Export events (CSV)",
                export_df.to_csv(index=False).encode("utf-8"),
                file_name="events.csv",
                mime="text/csv",
            )

        for _, row in canonical.iterrows():
            with st.container(border=True):
                title = row["activity_type"].strip().title() if row["activity_type"] else "Untitled activity"
                st.markdown(f"**{title}**")
                cols = st.columns(2)
                cols[0].metric("Participants", row["participants"] if row["participants"] != "" else "—")
                also_reported = duplicate_reports.get(row["Message_id"], [])
                cols[1].metric("Reports merged", 1 + len(also_reported))
                st.write(row["anonymized_text"])
                if also_reported:
                    ids = ", ".join(f"#{i}" for i in also_reported)
                    st.caption(f"Also reported in message(s) {ids} and merged in as the same event.")

    with tab_chitchat:
        if n_chitchat:
            chitchat_df = df.loc[df["relevance"] != "Event", ["Message_id", "confidence", "anonymized_text"]]
            chitchat_df = chitchat_df.rename(columns={"anonymized_text": "text"})
            st.dataframe(chitchat_df, hide_index=True, use_container_width=True)
        else:
            st.caption("No chit-chat messages found.")
