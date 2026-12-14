"""Standalone experimental Figure 2A variant; does not edit manuscript assets."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[3]
source = ROOT/'manuscript/jamia_open_colleague_merged/generate_workflow_figures.py'
spec = importlib.util.spec_from_file_location('paper_figure_style', source)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
SVG, P = style.SVG, style.P

s = SVG(1840, 1030, revision=3)
s.text(40, 55, 'A', 32, 700, P['teal'])
s.text(85, 55, 'Codelist construction with Jev-guided concept expansion', 32, 700)
s.text(40, 98, 'Proposed experimental workflow · parallel ranking and iterative CodeMapper retrieval', 23, color=P['muted'])


def node(x, y, w, h, title, icon, lines, color=None, fill=None):
    color = color or P['teal']; fill = fill or P['teal_bg']
    s.rect(x, y, w, h, fill, color)
    s.icon(icon, x+20, y+23, 34, color)
    s.text(x+20, y+98, title, 27, 700, color)
    for i, line in enumerate(lines):
        s.text(x+20, y+138+i*31, line, 22)

# Preserve the approved figure's typography, palette, icons, and main left-to-right route.
node(40, 190, 230, 200, 'Inputs', 'doc', ['Reviewed EDF', 'Terminology corpus'], P['blue'], P['blue_bg'])
node(315, 190, 210, 200, 'Embed', 'embed', ['MiniLM/OpenAI', 'vectors'])
node(570, 190, 230, 200, 'Rank', 'rank', ['BM25 + cosine', 'All codes ranked'])
node(1010, 190, 230, 240, 'Classify', 'classify', ['Jev', 'Narrow / Exclude', 'Each code once'])
node(1285, 190, 240, 200, 'Review', 'review', ['Uncertain decisions', 'GPT review'])
node(1570, 190, 230, 200, 'Codelists', 'list', ['Labels + rationale', 'For expert review'], P['green'], P['green_bg'])
for a, b in [(270, 307), (525, 562), (800, 1002), (1240, 1277), (1525, 1562)]:
    s.arrow(a, 290, b, 290, P['teal'])
# Direct lexical input to ranking, as in the paper's Figure 2A.
s.path('M155 190 V139 H685 V182', P['teal'], arrow=True)
s.text(420, 129, 'Text for BM25', 21, color=P['muted'], anchor='middle')
s.text(901, 264, 'Ranked prefix', 21, 600, P['teal'], anchor='middle')
s.text(685, 428, 'Adaptive stopping', 22, color=P['muted'], anchor='middle')
s.text(685, 460, '+ chosen candidate ceiling', 22, color=P['muted'], anchor='middle')
s.text(1405, 428, 'Selected low-confidence decisions', 20, color=P['muted'], anchor='middle')
s.text(1405, 460, 'Same review settings as usual', 20, color=P['muted'], anchor='middle')

# Parallel retrieval: code collection is separate from Jev's expansion decisions.
s.text(315, 505, 'CODEMAPPER RETRIEVAL + JEV-GUIDED EXPANSION', 21, 700, P['blue'])
node(315, 550, 300, 200, 'Identify concepts', 'doc', ['From EDF text', 'UMLS-based matching'], P['blue'], P['blue_bg'])
node(660, 550, 300, 200, 'Expand + get codes', 'link', ['Explore related concepts', 'Collect terminology codes'], P['blue'], P['blue_bg'])
node(1040, 550, 350, 200, 'Guide next expansion', 'classify', ['Jev assesses new concepts', 'Select next-round seeds'], P['blue'], P['blue_bg'])
s.path('M155 390 V650 H307', P['blue'], arrow=True)
s.arrow(615, 650, 652, 650, P['blue'])
s.arrow(960, 650, 1032, 650, P['blue'])
# Every round contributes codes, regardless of whether its concepts seed another round.
s.path('M985 650 V370 H1002', P['blue'], arrow=True)
s.circle(985, 650, 4, P['blue'])
s.text(1435, 590, 'ALL valid retrieved codes', 23, 700, P['blue'])
s.text(1435, 628, 'From every round;', 23, color=P['blue'])
s.text(1435, 662, 'always sent to code-level Jev', 23, color=P['blue'])
s.path('M1435 560 V525 H985', P['blue'], 1.5)
s.text(1010, 466, 'Codes to classify', 20, 600, P['blue'])
# A bounded loop uses concept-level Jev decisions to choose the next search frontier.
s.path('M1215 750 V845 H810 V758', P['blue'], arrow=True)
s.text(1015, 884, 'Jev-selected concepts seed the next round', 23, 600, P['blue'], anchor='middle')
s.text(1015, 920, 'Stop when no new concepts remain or the chosen round limit is reached', 22, color=P['muted'], anchor='middle')

s.path('M40 945 H1800', P['line'], 1.5)
s.text(40, 978, 'Jev expansion decisions guide further search; code-level Jev decides Narrow / Exclude against the EDF.', 21, color=P['muted'])
s.text(40, 1012, 'Merge both routes, keep codes present in the selected terminology releases, and classify each unique code once.', 21, color=P['muted'])
s.save(Path(__file__).resolve().parent, 'jev_guided_expansion_pipeline')
