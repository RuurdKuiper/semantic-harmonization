"""Archive actual client prompt builders; append model prompts without changing inference."""
from dataclasses import fields
from importlib.metadata import version
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch
import yaml
from experiments.figure8_summary_20261215.update import PAPER
from experiments.updated_edfs_20261125.common import ROOT,sha,word_paragraphs
from experiments.appendix_review_20261214.update import inventory
from src.data.loaders import EventDefinitionForm
from src.llm.prompts import classify_system_prompt,build_classify_prompt
from src.llm.classify import _jev_classify
from llm2jev import prompt as jpt_prompt
from experiments.matthewman_2026.experiment import build_classification_edf


def apply(target=PAPER):
    out=target/'prompts';out.mkdir(exist_ok=True)
    protected=['src/llm/prompts.py','src/llm/classify.py','src/llm/decisions.py','src/llm/jpt_runtime.py','src/llm/local.py','src/data/loaders.py','experiments/pipeline_design/study.py','experiments/matthewman_2026/experiment.py']
    protocol=json.loads((ROOT/'results/experiments/consistent_figures_20261214/protocol.json').read_text())
    for name in protected:
        if name in protocol['source_hashes']:assert sha(ROOT/name)==protocol['source_hashes'][name],name
    values={}
    for f in fields(EventDefinitionForm):
        if f.name=='name':values[f.name]='template'
        elif f.name=='preferred_name':values[f.name]='{PREFERRED_NAME}'
        elif f.default_factory is list:values[f.name]=['{'+f.name.upper()+'_ITEM}']
        else:values[f.name]='{'+f.name.upper()+'}'
    edf=EventDefinitionForm(**values)
    candidate=SimpleNamespace(code='{CODE}',vocabulary='{VOCABULARY}',description='{DESCRIPTION}')
    captured={}
    def capture(**kw):
        captured.update(kw)
        return {'answers':{k:{'choice':'Exclude','probabilities':{'Narrow':.1,'Exclude':.9},'confidence':.9} for k in kw['questions']}}
    with patch('src.llm.decisions.call_decisions',side_effect=capture):
        _jev_classify([candidate],edf,model='template',provider='jpt',use_possible_category=False,max_retries=1,batch_size=20,progress_callback=None,adaptive_stopping=None,run_info_callback=None)
    assert captured['state']=='Phenotype definition:\n'+edf.to_prompt_context(include_possible=False)
    question=captured['questions']['candidate_0']
    request={k:captured[k] for k in ['state','questions']}
    context=edf.to_prompt_context(include_possible=False)
    (out/'edf_context.txt').write_text(context+'\n')
    # The state is shown once; the JSON block preserves the exact question keys and wording.
    request['state']='Phenotype definition:\n{EDF_CONTEXT}'
    (out/'initial_typed_request.json').write_text(json.dumps(request,indent=2)+'\n')
    (out/'review_system.txt').write_text(classify_system_prompt(False)+'\n')
    user=build_classify_prompt(edf,[vars(candidate)],False)
    assert context in user
    user=user.replace(context,'{EDF_CONTEXT}')
    (out/'review_user.txt').write_text(user+'\n')
    jpt=(jpt_prompt.INSTRUCTION+'\n\nQuestion: '+question['instructions']+'\nOptions:\n'+
        '\n'.join(f'{label}. {name}: {description}' for label,(name,description) in zip(['A','B'],question['criteria'].items())))
    (out/'jpt_question.txt').write_text(jpt+'\n\nAssistant prefill: '+jpt_prompt.ANSWER+'\n')
    cfg=yaml.safe_load((ROOT/'results/experiments/benchmark_refresh_20261214/settings.yaml').read_text())
    bench=build_classification_edf('template','{PHENOTYPE_NAME}',cfg['benchmark']['policy'])
    (out/'benchmark_edf_context.txt').write_text(bench.to_prompt_context(include_possible=False)+'\n')
    lines=[r'\clearpage\hypertarget{app:model-prompts}{}',r'\section*{Model prompts for classification and selective review}',
        'This section reproduces the client-side prompt templates used in the frozen experiments. Braced uppercase terms are runtime substitutions, not additional instructions. Populated EDF fields supply the clinical context; empty fields are omitted and list items repeat as needed. Candidate batches contain up to 20 preliminary decisions or 10 review candidates. The same candidate format is used for ranked and additional parallel CodeMapper candidates. Retrieval uses deterministic ranking rather than an LLM prompt.',
        r'\subsection*{Shared EDF context}',
        'The renderer inserts the following headings and field values in this order. Possible rules remain visible as instructions to classify insufficiently specific cases as Exclude. The '+r'\hyperlink{app:example-edf}{populated AMI example} and \hyperlink{app:edf-fields}{field-use table} document the underlying EDF inputs.',
        r'\lstinputlisting{prompts/edf_context.txt}',
        r'\subsection*{Initial classification: Jev, OpenAI Decisions and JPT-4B}',
        'All three preliminary models receive the same state and binary choice criteria. The state begins with ``Phenotype definition:'' followed by the shared EDF context. The candidate question below repeats for each code in the batch; its index increases from zero. Jev and JPT use the state/questions representation. The OpenAI adapter sends state as input and represents each criterion as a choice with value and description. These are submitted request contents; provider-internal instructions are not exposed by the hosted APIs.',
        r'\lstinputlisting[language={}]{prompts/initial_typed_request.json}',
        r'\clearpage',r'\subsection*{Local JPT question rendering}',
        'The llm2jev chat renderer places the EDF state in a user message and the following instruction/question/options in a subsequent user message, followed by the model-specific chat-template assistant prefix and ``Answer:''. Thinking is disabled. A and B map to Narrow and Exclude, respectively; the runtime scores the option-label tokens rather than requesting a generated JSON codelist.',
        r'\lstinputlisting{prompts/jpt_question.txt}',
        r'\subsection*{Selective review: GPT-6 Luna, GPT-6.1 Sol and Qwen3.5-9B}',
        'Review uses the following shared system and user prompts. It is a fresh classification of the selected EDF/candidate batch: the earlier labels, confidences and explanations are not supplied to the reviewer. These values select candidates and are retained for comparison after review. The requested JSON response supplies one decision per candidate.',
        r'\noindent\textbf{System prompt}',r'\lstinputlisting{prompts/review_system.txt}',
        r'\noindent\textbf{User prompt}',r'\lstinputlisting{prompts/review_user.txt}',
        'For a multi-code batch, the code/vocabulary/description line repeats for each selected candidate. GPT review uses medium reasoning effort. Qwen uses its model chat template with thinking enabled and a 1,024-token thinking budget. Generation parameters and batch-recovery handling are recorded in the '+r'\hyperlink{app:execution-details}{execution appendix}.',
        r'\subsection*{Published-benchmark context}',
        'The phenotype-name benchmark retains the same question and review templates, replacing the detailed EDF with the following fixed generic context. Reference required/optional labels are used only for scoring and do not enter these prompts.',
        r'\lstinputlisting{prompts/benchmark_edf_context.txt}',
        'These are candidate-classification and review prompts, not prompts used to draft EDFs. They do not reconstruct undocumented historical EDF-generation conversations.','']
    (target/'model_prompts_appendix.tex').write_text('\n\n'.join(lines))
    path=target/'main.tex';text=path.read_text()
    if r'\usepackage{listings}' not in text:
        text=text.replace(r'\usepackage{longtable}',r'\usepackage{longtable}'+'\n'+r'\usepackage{listings}'+'\n'+r'\lstset{basicstyle=\ttfamily\footnotesize,columns=fullflexible,breaklines=true,breakatwhitespace=true,keepspaces=true,showstringspaces=false,aboveskip=6pt,belowskip=8pt}')
    path.write_text(text)
    path=target/'appendix.tex';text=path.read_text()
    if r'\input{model_prompts_appendix.tex}' not in text:
        text=text.replace(r'\input{execution_details_appendix.tex}',r'\input{model_prompts_appendix.tex}'+'\n\n'+r'\input{execution_details_appendix.tex}')
    path.write_text(text)
    path=target/'methods_merged.tex';text=path.read_text();anchor='Implementation settings and recovery procedures are reported in the '+r'\hyperlink{app:execution-details}{appendix}.'
    addition=' Classification and selective-review prompt templates are reproduced in the '+r'\hyperlink{app:model-prompts}{model-prompt appendix}.'
    if addition not in text:
        assert anchor in text;text=text.replace(anchor,anchor+addition,1)
    path.write_text(text)
    report=inventory(target)
    assert not report['unreferenced_elements'] and not report['references_to_absent_elements']
    (target/'appendix_reference_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    audit={'status':'complete','source_sha256':{name:sha(ROOT/name) for name in protected},
        'llm2jev_version':version('llm2jev'),'jpt_renderer_sha256':sha(Path(jpt_prompt.__file__)),
        'prompt_sha256':{p.name:sha(p) for p in out.iterdir()},'captured_initial_request':'Mocked decision transport; real prompt builder executed without model calls.',
        'new_model_calls':0,'scientific_inputs_unchanged':True}
    (target/'model_prompts_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    return audit


def main():
    figures={p.name:sha(p) for p in (PAPER/'figures').glob('*.pdf')}
    audit=apply()
    from experiments.figure_placement_20261215.update import apply as placement
    placement(PAPER,redraw_counts=False)
    with (PAPER/'model_prompts_build.log').open('w') as log:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','main.tex','review.tex'],cwd=PAPER,stdout=log,stderr=subprocess.STDOUT,check=True)
    for name in ['main.log','review.log']:
        text=(PAPER/name).read_text(errors='replace')
        assert not any(s in text for s in ['LaTeX Error','Undefined control sequence','undefined references','undefined citations','Float too large']),name
    assert all(sha(PAPER/'figures'/name)==value for name,value in figures.items())
    hashes={name:sha(PAPER/name) for name in ['main.pdf','review.pdf']}
    for name in ['final_results_audit.json','consistency_audit.json','sima_merge_audit.json']:
        path=PAPER/name;value=json.loads(path.read_text());value['pdf_sha256']=hashes
        value['model_prompts_update']='model_prompts_audit_20261215.json';path.write_text(json.dumps(value,indent=2)+'\n')
    audit.update(pdf_sha256=hashes,figures_unchanged=True)
    (PAPER/'model_prompts_audit_20261215.json').write_text(json.dumps(audit,indent=2)+'\n')
    print('Actual classification/review prompt templates added to appendix and cited; PDFs rebuilt.')

if __name__=='__main__':main()
