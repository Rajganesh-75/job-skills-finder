# Job Skills Finder

**Which skills does this posting mention?** Paste an English job description. By default the app extracts phrases from the text itself, not just from a fixed catalog. Each row quotes a phrase and its source sentence. It analyzes the posting, not an applicant. No paid AI API calls, account, or GPU are needed.

## Run the Streamlit version

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt
.venv/bin/streamlit run streamlit_app.py
```

This screen offers the same three modes as the Gradio version: open-ended extraction, keywords only, and keywords plus AI. Select a mode and click Find skills again to compare. Press Ctrl+C in Terminal to stop it. The model may miss phrases; verify every result against its evidence.

## Run the Gradio version

```sh
.venv/bin/python3 app.py
```

Open the local URL printed by Gradio. Keep **Extract mentions (no fixed list)** selected and click **Find skills**. For comparison, try **Keywords only** or **Keywords + AI** on the same text; these older modes only return catalog labels/tools. Press Ctrl+C in Terminal to stop the app.

On a Mac or Linux machine with Python 3.12:

```sh
python3 -m venv .venv
.venv/bin/python3 -m pip install -r requirements.txt pytest
.venv/bin/python3 app.py
```

The first meaning-based match on a new computer needs an internet connection to download the public model. After it is cached, set `HF_HUB_OFFLINE=1` to force offline model loading. No model training, account, API key, or GPU is needed to run locally. The app does not send the posting to a Hugging Face inference service.

## Default: open-ended skill mentions

`extractor.py` runs [GLiNER small v2.1](https://huggingface.co/urchade/gliner_small-v2.1) on CPU. It asks for **types** of phrases (tools, technical skills, testing methods, programming languages, and soft skills), not an allowed list of skill names. It keeps only predictions whose text matches the original span at the predicted position. For instance, a tool not listed in `skills.csv` can still be returned. Read the evidence: a mention can be optional, preferred, or explicitly not required. The model can also miss, merge, or misclassify phrases. It does not infer a skill whose name never appears. Run this mode once online to cache its model and tokenizer before using it offline.

## Comparison modes: catalog-based matching

1. `matcher.py` reads 19 SDET skill descriptions, tool names, and alternate terms from `skills.csv`. It splits the posting into sentences or bullet lines.
2. The text matcher recognizes direct tool names such as **Playwright**, short forms such as **UAT**, and lists such as “functional, regression, and integration tests.” A bare word like “integration” is not enough on its own. Simple wording rules distinguish “must know Playwright” from “Playwright experience is not required.”
3. For eligible sentences with no direct match, `sentence-transformers/all-MiniLM-L6-v2` compares the meaning of the sentence with each skill description. The best suggestion is returned only if the similarity passes a starter cutoff and leads the next closest skill by at least 0.04. A score is **not** a probability. The model and catalog embeddings are reused between clicks.
4. Review the sentence next to the suggestion. The app does not assume a skill inferred by AI is required. Wording rules can miss context, especially headings such as “Preferred qualifications” on a separate line.

## SDET checks

```sh
.venv/bin/python3 -m pytest -q
```

`test_extractor.py` checks the open-ended path: source-span validation, blank/oversized input, and detecting a tool absent from the catalog with the real model. In `test_finder.py`, ten catalog checks cover required/negated/preferred wording, blank/oversized input, a real-model paraphrase, unrelated text, contextual list matching, and the reported three-line posting in both modes. The posting now yields 11 rows with evidence (integration testing appears in two sentences) and does not produce CI integration or exploratory testing. These regression fixtures aren't a measure of accuracy on unseen job descriptions.

### Earlier baseline comparison on four fictional examples (10-skill catalog)

| Sentence | Expected | Keywords only | Keywords + AI |
| --- | --- | --- | --- |
| Create checks that exercise native Android screens on a device. | Mobile test automation | — | Mobile test automation |
| Measure latency at a thousand concurrent requests per second. | Performance testing | — | Performance testing |
| Annual leave includes two extra days for volunteering. | No match | — | — |
| Use Jenkins to run checks automatically whenever a pull request is opened. | Jenkins and CI integration | Jenkins only | Jenkins only |

**Known miss in catalog modes only:** when a sentence names a tool, the catalog matcher skips the AI step on that sentence. It can miss a second, implied skill. It can also miss skills outside the small catalog. The next step is to hand-label a few real public SDET postings, compare the two modes, and record false positives and misses before expanding the catalog.

## Live demo

A hosted demo is available on Hugging Face Spaces: https://huggingface.co/spaces/rajganesh47/job-skills-finder

## Author

Built by V. Raj Ganesh, Senior Automation Engineer (SDET), as a practical example of AI-assisted quality engineering: evidence-backed extraction, explicit handling of negation and preferred-vs-required wording, and regression tests for the matcher.
