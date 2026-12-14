"""Isolated evaluation helpers; no writes to active definitions or manuscript outputs."""
from pathlib import Path
import csv
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pandas as pd
import yaml
from src.data.loaders import EventDefinitionForm, load_aesi_dataset
from src.data.preprocessing import standardize_code
from experiments.pipeline_design.study import save_json

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'results/experiments/updated_edfs_20261125'
AUDIT = ROOT/'artifacts/edf_update_audit/20261125/edf_audit.json'
STUDY = ROOT/'results/experiments/pipeline_design/20261008_cap10000'
EXT = ROOT/'results/experiments/embedding_comparison/20261022'
OLD = {'ADEM':'acute_disseminated_encephalomyelitis','Acute Myocardial Infarction ( AMI)':'acute_myocardial_infarction',
       'Acute Myocarditis':'myocarditis','Eczema vaccinatum':'eczema_vaccinatum','Erythema Multiforme':'erythema_multiforme',
       'Guillain barre syndrome (GBS)':'guillain_barre','Kidney disease':'kidney_disease','Type 1 Diabetes':'type_1_diabetes'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def key(code, vocabulary):
    return standardize_code(str(code),str(vocabulary)), str(vocabulary).strip().upper()


def word_paragraphs(path):
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(path) as z:
        rels=ET.fromstring(z.read('_rels/.rels'))
        target=next(x.attrib['Target'].lstrip('/') for x in rels if x.attrib.get('Type','').endswith('/officeDocument'))
        doc=ET.fromstring(z.read(target))
        return [''.join(t.text or '' for t in p.findall('.//w:t',ns)).strip() for p in doc.findall('.//w:p',ns)]


LIST_FIELDS={'synonyms','inclusion_criteria','exclusion_criteria','narrow_decision_rules','possible_decision_rules',
             'exclude_decision_rules','candidate_anchor_codes','ambiguities','references'}
ALIASES={'referredname':'preferred_name','preferredname':'preferred_name','variablerole':'variable_role',
         'definition':'definition','narrowdefinition':'narrow_definition','synonyms':'synonyms',
         'anatomicallocation':'anatomical_location','morphology':'morphology','temporalcharacteristics':'temporal_characteristics',
         'etiology':'etiology','candidateanchorcodes':'candidate_anchor_codes','narrowdecisionrules':'narrow_decision_rules',
         'possibledecisionrule':'possible_decision_rules','possibledecisionrules':'possible_decision_rules',
         'excludedecisionrules':'exclude_decision_rules','exclusiondecesionrule':'exclude_decision_rules',
         'exclusiondecisionrule':'exclude_decision_rules','exclusioncriteria':'exclusion_criteria',
         'inclusioncriteria':'inclusion_criteria','ambiguities':'ambiguities','reference':'references','references':'references',
         'populationrestrictions':'population_restrictions','diagnosticcertainty':'diagnostic_certainty',
         'administrativecontext':'administrative_context'}


def parse_word(path):
    sections={}; current=None; unassigned=[]
    for raw in word_paragraphs(path):
        if not raw:continue
        match=re.match(r'^([^:]{1,60}):\s*(.*)$',raw)
        field=ALIASES.get(re.sub('[^a-z]','',match[1].lower())) if match else ALIASES.get(re.sub('[^a-z]','',raw.lower()))
        if field:
            current=field;sections.setdefault(field,[])
            value=match[2].strip() if match else ''
            if value not in {'','>','>-','|'}:
                sections[field].append(value.lstrip('> ').strip())
        elif current:
            sections[current].append(raw)
        else:unassigned.append(raw)
    if unassigned:raise ValueError(f'Unassigned source text in {path}: {unassigned[:2]}')
    role=sections.pop('variable_role',[])
    values={}
    for field,lines in sections.items():
        if field in LIST_FIELDS:
            values[field]=[re.sub(r'^[-•]\s*','',line).strip() for line in lines if line.strip() not in {'-','•'}]
            if field.endswith('decision_rules'):
                joined=[]
                for line in values[field]:
                    if joined and not re.match(r'^(INCLUDE|EXCLUDE|POSSIBLE|DO NOT)\b',line):joined[-1]+=' '+line
                    else:joined.append(line)
                values[field]=joined
        else:values[field]=' '.join(lines).strip()
    if role:
        values['administrative_context']='Variable role: '+' '.join(role)+(('. '+values['administrative_context']) if values.get('administrative_context') else '')
    if not values.get('preferred_name') or not values.get('definition') or not values.get('narrow_decision_rules') or not values.get('exclude_decision_rules'):
        raise ValueError(f'Required definition/rules missing in {path}')
    EventDefinitionForm(name='validation',**values)
    return values,{'variable_role':' '.join(role),'parser':'Deterministic paragraph-to-field normalization; wording retained, no LLM rewriting.',
                   'source_sha256':sha(path),'sections':list(sections)}


def references(path):
    raw=pd.read_csv(path,dtype=str).fillna('')
    labels=raw.tags.str.strip().str.title()
    invalid=set(labels)-{'Narrow','Possible','Exclude',''}
    if invalid:raise ValueError(f'Invalid labels: {invalid}')
    pairs={}
    for r in raw.itertuples():
        k=key(r.code,r.coding_system);label=str(r.tags).strip().title()
        if k in pairs and pairs[k]!=label:raise ValueError(f'Conflicting normalized labels: {path}/{k}')
        pairs[k]=label
    unknown={k for k,v in pairs.items() if not v}
    return {k:v for k,v in pairs.items() if v},unknown


def score(records, labels, available, unknown=frozenset()):
    vocabs={v for _,v in labels}|{v for _,v in unknown}
    positives={k for k,label in labels.items() if label=='Narrow' and k in available}
    pred={key(r['code'],r['vocabulary']):r['label'] for r in records
          if str(r['vocabulary']).strip().upper() in vocabs and key(r['code'],r['vocabulary']) not in unknown}
    included={k for k,label in pred.items() if label=='Narrow'}
    if not included<=available:raise ValueError('Saved predictions contain out-of-corpus Narrow identifiers.')
    tp=len(included&positives);fp=len(included-positives);fn=len(positives-included)
    nc=len(positives-pred.keys());fc=sum(k in positives and v!='Narrow' for k,v in pred.items())
    return dict(tp=tp,fp=fp,fn=fn,tn=sum(k not in positives and v!='Narrow' for k,v in pred.items()),
                available_narrow=len(positives),unavailable_narrow=sum(v=='Narrow' and k not in available for k,v in labels.items()),
                unknown_reference_codes=len(unknown),unknown_predicted_narrow=sum(key(r['code'],r['vocabulary']) in unknown and r['label']=='Narrow' for r in records),
                fn_unclassified=nc,fn_classified=fc,recall=tp/(tp+fn) if tp+fn else 0.,precision=tp/(tp+fp) if tp+fp else 0.,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,classified=len(pred))


def corpus():
    frame=pd.read_parquet(EXT/'corpus.parquet')
    pairs=[key(c,v) for c,v in frame[['code','vocabulary']].itertuples(index=False,name=None)]
    if len(set(pairs))!=len(frame):raise ValueError('Duplicate normalized corpus keys.')
    return frame,set(pairs)


def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    inventory=json.loads(AUDIT.read_text())['phenotypes'];manifest={'cases':{},'source_hashes':{},'protected_hashes':{}}
    active=yaml.safe_load((ROOT/'configs/codemapper_experiment.yaml').read_text())
    for folder,entry in inventory.items():
        if not entry['latest_reference']:continue
        name=OLD.get(folder) or re.sub(r'[^a-z0-9]+','_',folder.lower()).strip('_')
        doc=ROOT/entry['folder']/entry['latest_edf'];ref=ROOT/entry['folder']/entry['latest_reference']
        manifest['source_hashes'].update({str(p.relative_to(ROOT)):sha(p) for p in [doc,ref]})
        item={'folder':folder,'edf_source':str(doc.relative_to(ROOT)),'reference_source':str(ref.relative_to(ROOT)),
              'is_new':folder not in OLD}
        if item['is_new']:
            edf,metadata=parse_word(doc);dest=OUT/'inputs/edfs'/f'{name}.yaml';dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_text(yaml.safe_dump(edf,sort_keys=False,allow_unicode=True))
            item.update(normalized_edf=str(dest.relative_to(ROOT)),normalization=metadata)
        else:item['old_reference']=active['paths']['aesi_datasets'][name]
        labels,unknown=references(ref);item['unlabeled_codes']=[list(k) for k in sorted(unknown)]
        manifest['cases'][name]=item
    protected=[ROOT/'configs/default.yaml',ROOT/'configs/codemapper_experiment.yaml',ROOT/'experiments/pipeline_design/config.yaml',
               STUDY/'frozen_pipelines.json',STUDY/'decision_metrics.csv',STUDY/'review_metrics.csv']
    protected+=list((ROOT/'data/edfs/yamls').glob('*.yaml'))
    for directory in ['jamia_open','jamia_open_colleague_merged']:
        protected += [ROOT/'manuscript'/directory/f for f in ['main.tex','main.pdf','review.pdf','study_results.tex']]
    manifest['protected_hashes']={str(p.relative_to(ROOT)):sha(p) for p in protected if p.exists()}
    manifest['corpus_source']=str((EXT/'corpus.parquet').relative_to(ROOT));manifest['corpus_sha256']=sha(EXT/'corpus.parquet')
    manifest['notes']=['Separate exploratory experiment; no model selection on new references.',
                       'Unlabeled reference identifiers are unscored, including in precision; no labels imputed.',
                       'Rescoring changes reference labels only. New runs use updated EDF wording.']
    path=OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:raise ValueError('Prepared inputs changed; use a new output directory.')
    save_json(path,manifest)
    return manifest
