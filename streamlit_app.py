"""Local Streamlit interface for finding job skill mentions."""

import streamlit as st

from extractor import extract_mentions
from matcher import find_skills


SAMPLE = (
    "Write contract tests using Pact. Maintain browser tests with Playwright. "
    "We offer free lunch."
)
EXTRACT = "Extract mentions (no fixed list)"
BASELINE = "Keywords only"
AI = "Keywords + AI"
MODE_DESCRIPTIONS = {
    EXTRACT: "Extract skill and tool phrases from the posting without a fixed list.",
    BASELINE: "Find keywords and aliases in the starter catalog, without AI.",
    AI: "Find catalog keywords and add AI suggestions based on meaning.",
}
HEADERS = ("Skill or tool", "Wording", "Match method", "Original evidence")


def main():
    st.title("Job Skills Finder")
    st.write("Paste an English job description to find skills and tools.")
    st.caption(
        "Results can miss or misclassify skills, and a mention is not necessarily "
        "a requirement. Review the original evidence and context; AI scores are not probabilities."
    )
    posting = st.text_area("Job description", value=SAMPLE, height=200)
    mode = st.radio("Matching mode", list(MODE_DESCRIPTIONS), index=0)
    st.caption(MODE_DESCRIPTIONS[mode])

    if not st.button("Find skills", type="primary"):
        return
    if not posting.strip():
        st.warning("Please enter a job description before finding skills.")
        return

    try:
        with st.spinner("Finding skills..."):
            rows = (
                extract_mentions(posting)
                if mode == EXTRACT
                else find_skills(posting, semantic=(mode == AI))
            )
    except ValueError as exc:
        message = str(exc)
        if message.startswith(("Posting exceeds ", "A token exceeds ")):
            st.error(message)
        else:
            st.error("Could not analyze the posting. Check the local model setup and try again.")
        return
    except Exception:
        st.error("Could not analyze the posting. Check the local model setup and try again.")
        return

    if not rows:
        if mode == EXTRACT:
            st.info("No skill phrases detected. The model may miss mentions, so review the posting too.")
        else:
            st.info("No matching skill found in the starter catalog. Review the posting too.")
        return

    result_type = "mention(s)" if mode == EXTRACT else "match(es)"
    st.write(f"Found {len(rows)} {result_type}.")
    st.dataframe(
        {header: [row[index] for row in rows] for index, header in enumerate(HEADERS)},
        hide_index=True,
    )


if __name__ == "__main__":
    main()
