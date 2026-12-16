"""Streamlit interface for the release-readiness command center.

The interface submits structured evidence to the FastAPI backend, presents the
supervisor decision and specialist findings, and supports isolated session deletion.
"""

import os

import httpx
import streamlit as st


API_URL = os.getenv("RELEASE_API_URL", "http://127.0.0.1:8000").rstrip("/")

st.set_page_config(page_title="Release-readiness Command Center", layout="wide")
st.title("Release-readiness Command Center")
st.caption("Analyze repository, test, operational and documentation evidence before release.")

with st.sidebar:
    st.header("Session")
    session_id = st.text_input("Session ID", value="demo")
    max_agents = st.slider("Maximum specialist routes", 1, 4, 4)

    if st.button("Delete session memory", type="secondary"):
        try:
            response = httpx.delete(f"{API_URL}/sessions/{session_id}", timeout=10.0)
            response.raise_for_status()
            st.success("Session memory deleted.")
        except httpx.HTTPError as exc:
            st.error(f"Could not delete session memory: {exc}")

st.subheader("Release assessment")
task = st.text_input("Task", value="Assess release readiness")

col1, col2 = st.columns(2)
with col1:
    changed_files = st.text_area("Changed files (one per line)", value="")
    failed_tests = st.number_input("Failed tests", min_value=0, value=0, step=1)
    skipped_tests = st.number_input("Skipped tests", min_value=0, value=0, step=1)
with col2:
    rollback_plan = st.checkbox("Rollback plan documented", value=False)
    open_incidents = st.number_input("Open incidents", min_value=0, value=0, step=1)
    release_notes_updated = st.checkbox("Release notes updated", value=False)

if st.button("Analyze release", type="primary"):
    evidence = {
        "changed_files": [line.strip() for line in changed_files.splitlines() if line.strip()],
        "failed_tests": int(failed_tests),
        "skipped_tests": int(skipped_tests),
        "rollback_plan": rollback_plan,
        "open_incidents": int(open_incidents),
        "release_notes_updated": release_notes_updated,
    }
    payload = {
        "session_id": session_id,
        "task": task,
        "evidence": evidence,
        "max_agents": max_agents,
    }

    try:
        response = httpx.post(f"{API_URL}/analyze", json=payload, timeout=30.0)
        response.raise_for_status()
        result = response.json()

        decision = str(result.get("decision", "unknown")).upper()
        st.subheader(f"Decision: {decision}")

        findings = result.get("findings", [])
        if findings:
            st.table(
                [
                    {
                        "Agent": finding.get("agent"),
                        "Status": finding.get("status"),
                        "Summary": finding.get("summary"),
                    }
                    for finding in findings
                ]
            )

        st.write("**Routes:**", ", ".join(result.get("routes", [])) or "none")
        with st.expander("Execution trace"):
            st.json(result.get("trace", []))
    except httpx.HTTPError as exc:
        st.error(f"Analysis request failed: {exc}")
