"""Launch with python3 app.py; no API key or remote inference endpoint is used."""
import gradio as gr

from extractor import extract_mentions
from matcher import find_skills

try:  # Hugging Face ZeroGPU Spaces need at least one @spaces.GPU function.
    import spaces
    gpu = spaces.GPU(duration=60)
except ImportError:  # Locally, the package isn't installed; run normally.
    def gpu(fn):
        return fn

SAMPLE = ('Write contract tests using Pact. Maintain browser tests with Playwright. '
          'We offer free lunch.')
EXTRACT = 'Extract mentions (no fixed list)'
AI = 'Keywords + AI'
BASELINE = 'Keywords only'
HEADERS = ['Skill or tool', 'Wording', 'Match method', 'Original evidence']


@gpu
def _run_ai(text, mode):
    return extract_mentions(text) if mode == EXTRACT else find_skills(text, semantic=True)


def analyze(text, mode):
    if not (text or '').strip():
        return [], 'Please paste a job description first.'
    try:
        rows = find_skills(text, semantic=False) if mode == BASELINE else _run_ai(text, mode)
    except ValueError as exc:
        return [], str(exc)
    except (ImportError, OSError, RuntimeError):
        if mode == BASELINE:
            raise
        import logging
        logging.getLogger(__name__).exception('AI matching unavailable')
        return [], ('The local AI model could not run. Check the installation and first-download '
                    'connection, or select Keywords only and click Find skills again.')
    if mode == EXTRACT:
        message = (f'{len(rows)} mention(s) found. Each phrase is quoted from the posting; mentioned does not mean required.'
                   if rows else 'No skill phrases detected. The model may miss mentions; review the posting too.')
    else:
        message = (f'{len(rows)} match(es). Read the original evidence before treating a skill as required.'
                   if rows else 'No matching skill found in the starter catalog.')
    return rows, message


with gr.Blocks(title='Job Skills Finder', analytics_enabled=False) as demo:
    gr.Markdown('# Job Skills Finder\nWhich skills does this posting mention? Paste an English job description. The default mode quotes skill and tool phrases straight from the text, even when they are not in the catalog. The two comparison modes search the starter catalog instead.')
    posting = gr.Textbox(label='Job description (editable sample)', value=SAMPLE, lines=5)
    mode = gr.Radio([EXTRACT, BASELINE, AI], value=EXTRACT, label='Matching mode')
    submit = gr.Button('Find skills', variant='primary')
    table = gr.Dataframe(headers=HEADERS, datatype=['str'] * 4, interactive=False, label='Matches')
    status = gr.Textbox(label='Status', interactive=False)
    submit.click(analyze, [posting, mode], [table, status], api_name='find_skills')

if __name__ == '__main__':
    demo.launch(share=False)
