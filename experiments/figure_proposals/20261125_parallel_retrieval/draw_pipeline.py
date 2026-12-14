"""Standalone experimental Figure 2A variant; does not edit manuscript assets."""
from pathlib import Path
import importlib.util

ROOT = Path(__file__).resolve().parents[3]
source = ROOT/'manuscript/jamia_open_colleague_merged/generate_workflow_figures.py'
spec = importlib.util.spec_from_file_location('paper_figure_style', source)
style = importlib.util.module_from_spec(spec)
spec.loader.exec_module(style)
SVG, P = style.SVG, style.P

s = SVG(1840, 860, revision=3)
s.text(40, 55, 'A', 32, 700, P['teal'])
s.text(85, 55, 'Codelist construction with parallel concept retrieval', 32, 700)
s.text(40, 98, 'Proposed experimental workflow · ranking and CodeMapper supply complementary candidates', 23, color=P['muted'])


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

# Required parallel route starts at Inputs and rejoins before the Jev decisions.
s.text(315, 505, 'CODEMAPPER CONCEPT RETRIEVAL', 21, 700, P['blue'])
node(315, 535, 300, 200, 'Identify concepts', 'doc', ['From EDF text', 'UMLS-based matching'], P['blue'], P['blue_bg'])
node(660, 535, 300, 200, 'Expand + get codes', 'link', ['Related concepts', 'Selected terminologies'], P['blue'], P['blue_bg'])
s.path('M155 390 V635 H307', P['blue'], arrow=True)
s.arrow(615, 635, 652, 635, P['blue'])
s.path('M960 635 H985 V370 H1002', P['blue'], arrow=True)
s.text(1015, 565, 'ALL valid CodeMapper codes', 23, 700, P['blue'])
s.text(1015, 603, 'Always sent to Jev;', 23, color=P['blue'])
s.text(1015, 637, 'not limited by ranking cutoff', 23, color=P['blue'])
s.text(315, 773, 'Keep only codes present in the selected terminology releases.', 22, color=P['muted'])
s.path('M40 800 H1800', P['line'], 1.5)
s.text(40, 835, 'Combine both routes, deduplicate code–terminology pairs, and classify each code once. No mapping step after review.', 22, color=P['muted'])
s.save(Path(__file__).resolve().parent, 'parallel_retrieval_pipeline')
