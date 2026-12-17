"""Generate shared drum-kit descriptions offline and index them by kit and genre."""
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .common import L, QWEN, TEMPLATES, crop, digest, key, load_record, read, write
from .plan import notes, window

STAGES = ('references','annotate','review','candidates')
PROMPT = """Describe the timbre of the drum kit in this audio in one concise English sentence.

Focus on the kick's weight and attack, the snare's resonance and decay, the hi-hats' brightness and texture, and the overall room ambience.

Describe only audible characteristics. Do not mention tempo, rhythm, genre, performance style, brand names or model numbers.

Use specific acoustic adjectives and avoid generic descriptions."""


def jsonl(path,rows):
    write(path,''.join(json.dumps(r,allow_nan=False)+'\n' for r in rows))


def records(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def ordered_targets(targets,settings,seed):
    """The planner already computed active from MIDI inside each target crop."""
    groups = defaultdict(dict)
    for t in sorted(targets,key=lambda r:r['target']):
        if t['split']=='train':
            groups[t['kit_name']].setdefault(t['performance'],t)
    result = {}
    for kit,performances in sorted(groups.items()):
        rows = [performances[k] for k in sorted(performances)]
        random.Random(key(seed,kit)).shuffle(rows)
        if settings['prefer_complete_drum_set']:
            rows.sort(key=lambda t:not t['active'])
        result[kit] = rows
    return result


def reference(data,t):
    events = window(notes(data/t['midi_filename']),t['start'])
    pitches = {p for _,p,_ in events}
    return dict(reference_id=key('ref',t['target']),target=t['target'],performance=t['performance'],
                kit_name=t['kit_name'],audio_filename=t['audio_filename'],start=t['start'],
                end=t['start']+L,duration_samples=L,kick=bool(pitches & {35,36}),
                snare=bool(pitches & {37,38,40}),hats=bool(pitches & {42,44,46}))


DRUM = re.compile(r'\b(?:kicks?|bass drums?|snares?|hi[ -]?hats?|hats?|cymbals?|toms?|drums?|percussion)\b',re.I)
EXCLUDED = re.compile(r'\d|\b(?:bpm|tempo|rhythm\w*|groove|beats?|syncopat\w*|genre|'
                      r'funk|jazz|rock|blues|hip[ -]?hop|pop|reggae|techno|disco|swing|trap|edm|backbeat|pattern|'
                      r'roland|yamaha|zildjian|korg|alesis|ludwig|tama|pearl|brand|model)\b',re.I)


def clean(raw):
    """Return a sentence or a rejection reason. Leave acoustic wording untouched."""
    s = ' '.join(raw.split()).strip(' “”"’‘\'')
    s = re.sub(r'^(?:description|answer|timbre|drum kit timbre)\s*:\s*','',s,flags=re.I)
    s = s.strip(' “”"’‘\'').rstrip(' .!?;,:')
    if not s:
        return '', 'empty'
    if (len(s)>500 or any(c.isalpha() and not c.isascii() for c in s)
            or re.search(r'[{}\[\]<>]|[.!?]\s',s) or not re.search('[a-zA-Z]',s)):
        return '', 'malformed'
    if EXCLUDED.search(s):
        return '', 'metadata or rhythm'
    if not DRUM.search(s):
        return '', 'unrelated'
    words = re.findall('[a-z]+',s.lower())
    if (re.search(r'\b(\w+(?: \w+){0,5}) \1(?: |$)',' '.join(words))
            or max(Counter(words).values())>=6):
        return '', 'repeated fragment'
    generic = set(('a an the is are has have with and of on in this that it there audio contains '
                   'sounds sound like music musical instruments instrument kit drum drums kick snare '
                   'cymbals hi hats bass playing played can be heard features includes good nice '
                   'clear very typical standard normal great amazing some different various '
                   'percussion percussive recording clip timbre').split())
    if not set(words)-generic:
        return '', 'generic'
    return s+'.',None


class Ledger:
    """An atomic reservation counts even if the process stops during generate()."""
    def __init__(self,folder,settings,sha):
        self.settings = settings
        self.sha = sha
        self.fp = key(QWEN,sha,PROMPT,settings['max_new_tokens'],settings['do_sample'])
        self.path = folder/'raw.jsonl'
        self.calls = list(records(self.path)) if self.path.exists() else []
        if self.calls and self.calls[0].get('pipeline')!='kit-pool-v1':
            self.path.rename(folder/f'previous-{digest(self.path)}.jsonl')
            self.calls = []
        self.counts = Counter(c['purpose'] for c in self.calls)
        self.current = {c['target']:c for c in self.calls if c['fingerprint']==self.fp}
        self.query = None

    def available(self,purpose):
        limit = self.settings['max_primary_calls'] if purpose=='primary' else 128
        return len(self.calls)<self.settings['max_total_calls'] and self.counts[purpose]<limit

    def request(self,args,t,purpose):
        from .models import qwen
        tid = t['target']
        old = self.current.get(tid)
        if old:
            if old['raw_response'] is not None:
                return old
            purpose = 'retry'
        if args.review_only or not self.available(purpose):
            return None
        self.query = self.query or qwen(args.device,self.sha)
        x = crop(load_record(args.data_root,t),t['start'])
        call = dict(pipeline='kit-pool-v1',fingerprint=self.fp,purpose=purpose,model=QWEN,
                    model_revision=self.sha,processor_revision=self.sha,prompt=PROMPT,
                    target=tid,kit_name=t['kit_name'],reference_id=key('ref',tid),raw_response=None)
        self.calls.append(call)
        self.counts[purpose] += 1
        self.current[tid] = call
        jsonl(self.path,self.calls)
        call['raw_response'] = self.query(x)
        jsonl(self.path,self.calls)
        print('Qwen',len(self.calls),'/',self.settings['max_total_calls'],purpose,flush=True)
        return call


def annotate(args,groups,refs,ledger):
    """Replace failed/duplicate calls with unused performances in round-robin order."""
    n = ledger.settings['references_per_kit']
    accepted = defaultdict(set)
    cleaned = []
    def attempt(t,purpose):
        call = ledger.request(args,t,purpose)
        if not call:
            return
        ref = refs.get(t['target']) or reference(args.data_root,t)
        text,reason = clean(call['raw_response'])
        seen = accepted[t['kit_name']]
        if not reason:
            if text.casefold() in seen:
                reason = 'duplicate'
            else:
                seen.add(text.casefold())
        cleaned.append(dict(ref,raw_response=call['raw_response'],cleaned=text,
                            reason=reason,purpose=call['purpose']))
    for rows in groups.values():
        for t in rows[:n]:
            attempt(t,'primary')
    if not ledger.current and args.review_only:
        raise ValueError('No matching saved Qwen responses. Run captions without --review-only.')
    for i in range(n,max(map(len,groups.values()),default=0)):
        for kit,rows in groups.items():
            if len(accepted[kit])<n and i<len(rows):
                t = rows[i]
                if t['target'] in ledger.current or ledger.available('retry') and not args.review_only:
                    attempt(t,'retry')
    return cleaned


def review(folder,cleaned,cfg):
    path = folder/'reviewed.json'
    previous = read(path) if path.exists() else {}
    if previous and previous.get('pipeline')!='kit-pool-v1':
        path.rename(folder/f'previous-{digest(path)}.json')
        previous = {}
    options = defaultdict(list)
    for row in cleaned:
        if not row['reason']:
            options[row['kit_name']].append(row['reference_id'])
    required = set()
    for kit,ids in sorted(options.items()):
        rng = random.Random(key('review',cfg['seed'],kit))
        required.update(rng.sample(sorted(ids),min(len(ids),cfg['caption']['manual_review_per_kit'])))
    entries = {}
    for row in cleaned:
        rid = row['reference_id']
        old = previous.get('entries',{}).get(rid,{})
        stamp = key(rid,row['raw_response'],row['cleaned'])
        item = dict(row,required=rid in required,approved=False,correction=None,
                    standard=False,fingerprint=stamp)
        if old.get('fingerprint')==stamp:
            for field in ('approved','correction','standard'):
                item[field] = old[field]
        if type(item['approved']) is not bool or type(item['standard']) is not bool:
            raise ValueError(f'Invalid review status for {rid}')
        entries[rid] = item
    write(path,dict(pipeline='kit-pool-v1',entries=entries))
    jsonl(folder/'review_samples.jsonl',(entries[k] for k in sorted(required)))
    return entries


def pools(entries,kits,limit):
    pools = {kit:[] for kit in kits}
    provenance = defaultdict(list)
    standards,defaults = {},{}
    for rid,e in entries.items():
        kit = e['kit_name']
        sentence = e['cleaned'] if not e['reason'] else ''
        if e['approved'] and e['correction'] is not None:
            sentence,reason = clean(e['correction'])
            if reason and reason!='empty':
                raise ValueError(f'Invalid correction {rid}: {reason}')
        if not sentence:
            if e['standard']:
                raise ValueError(f'Standard description must be accepted: {rid}')
            continue
        if e['standard'] and not e['approved']:
            raise ValueError(f'Standard description requires manual approval: {rid}')
        pool = pools[kit]
        matched = next((s for s in pool if s.casefold()==sentence.casefold()),None)
        if matched is None:
            if len(pool)>=limit:
                raise ValueError(f'Too many approved descriptions for {kit}. Discard one before adding another.')
            pool.append(sentence)
            matched = sentence
        provenance[key(kit,matched)].append(rid)
        if e['approved']:
            defaults.setdefault(kit,matched)
            if e['standard']:
                if kit in standards:
                    raise ValueError(f'Multiple standards for {kit}')
                standards[kit] = matched
    return pools,defaults | standards,provenance


def strings(kit,genre,description):
    kit = ' '.join(kit.split())
    genre = ' '.join(genre.split())
    suffix = kit if re.search(r'\bkit$',kit,re.I) else kit+' kit'
    base = 'Solo '+(genre+' ' if genre else '')+'drums'
    return (f'{base} on the {suffix}. {description}',
            f'Solo drums on the {suffix}. {description}',
            f'{base}. {description}',description)


def assemble(targets,pool):
    mapping,lines = {},{}
    for kit,genre in sorted({(t['kit_name'],t['genre']) for t in targets if t['split']=='train'}):
        ids = []
        for desc in pool[kit]:
            for line in strings(kit,genre,desc):
                tid = key(line)
                lines[tid] = line
                ids.append(tid)
        mapping[key(kit,genre)] = dict(kit_name=kit,genre=genre,text_ids=ids)
    return mapping,lines


def report(root,groups,refs,ledger,entries,pool,lines):
    per_kit = {}
    for kit,ds in pool.items():
        rows = [r for r in entries.values() if r['kit_name']==kit]
        reviewed = [r for r in rows if r['approved']]
        valid = [r for r in rows if r['cleaned']]
        duplicates = sum(r['reason']=='duplicate' for r in valid)
        count = len(groups.get(kit,[]))
        calls = [c for c in ledger.calls if c['kit_name']==kit]
        per_kit[kit] = dict(selected_references=sum(r['kit_name']==kit for r in refs.values()),
            alm_calls=len(calls),interrupted_calls=sum(c['raw_response'] is None for c in calls),
            valid_responses=len(valid),
            rejected_responses=len(rows)-len(valid),duplicate_responses=duplicates,
            duplicate_rate=duplicates/len(valid) if valid else None,
            unique_descriptions=len(ds),training_targets=count,candidates_per_target=4*len(ds),
            expected_reuse=count/len(ds) if ds else None,
            manual_error_rate=sum(r['correction'] is not None and clean(r['correction'])[0]!=r['cleaned']
                                  for r in reviewed)/len(reviewed) if reviewed else None)
    write(root/'reports/caption_diversity.json',dict(kits=per_kit,total_calls=len(ledger.calls),
          calls=ledger.counts,empty_pools=[k for k,v in pool.items() if not v],
          unique_core=len({s.casefold() for ds in pool.values() for s in ds}),
          unique_captions=len(lines),text=None))


def signature(folder,cfg):
    return key(cfg['caption'],cfg['seed'],cfg['pins'][QWEN],PROMPT,digest(Path(__file__)),
               {name:digest(folder/name) for name in ('references.jsonl','raw.jsonl','cleaned.jsonl',
                'reviewed.json','kit_caption_pool.json','standard_descriptions.json','candidates.json')})


def select_automatic(pool,standard,targets,tokenizer):
    """Reject descriptions that overflow any training template. Preserve manual standards."""
    genres = defaultdict(set)
    for t in targets:
        if t['split']=='train':
            genres[t['kit_name']].add(t['genre'])
    rejected = {}
    for kit,descriptions in pool.items():
        eligible = []
        for desc in descriptions:
            lines = {line for genre in genres[kit] for line in strings(kit,genre,desc)}
            ids = tokenizer(sorted(lines),truncation=False,verbose=False)['input_ids'] if lines else []
            if ids and max(map(len,ids))<=64:
                eligible.append(desc)
        rejected[kit] = len(descriptions)-len(eligible)
        if kit in standard and standard[kit] not in eligible:
            raise ValueError(f'Manual standard for {kit} exceeds T5 limit. Review it before continuing.')
        pool[kit] = eligible
        if eligible:
            standard.setdefault(kit,eligible[0])
    return rejected


def captions(args,cfg,targets,sha):
    root = args.output_root
    folder = root/'captions'
    settings = cfg['caption']
    kits = [k['kit_name'] for k in cfg['kits']]
    groups = ordered_targets(targets,settings,cfg['seed'])
    n = settings['references_per_kit']
    refs = {t['target']:reference(args.data_root,t) for rows in groups.values() for t in rows[:n]}
    jsonl(folder/'references.jsonl',refs.values())
    write(root/'reports/references.json',{kit:dict(selected=min(n,len(groups.get(kit,[]))),
          shortage=max(0,n-len(groups.get(kit,[])))) for kit in kits})
    if args.through=='references':
        return
    ledger = Ledger(folder,settings,sha)
    cleaned = annotate(args,groups,refs,ledger)
    jsonl(folder/'cleaned.jsonl',cleaned)
    if args.through=='annotate':
        return
    entries = review(folder,cleaned,cfg)
    pool,standard,provenance = pools(entries,kits,n)
    automatic = getattr(args,'auto_select',False)
    rejected = {}
    if automatic:
        from huggingface_hub import model_info
        from transformers import AutoTokenizer
        from .common import T5
        if T5 not in cfg['pins']:
            cfg['pins'][T5] = model_info(T5).sha
        tokenizer = AutoTokenizer.from_pretrained(T5,revision=cfg['pins'][T5])
        rejected = select_automatic(pool,standard,targets,tokenizer)
        provenance = {key(kit,d):provenance[key(kit,d)] for kit,ds in pool.items() for d in ds}
        print('Automatic caption selection. No human approval is inferred.')
    write(folder/'kit_caption_pool.json',pool)
    write(folder/'provenance.json',provenance)
    mapping,lines = assemble(targets,pool)
    report(root,groups,refs,ledger,entries,pool,lines)
    pending = [rid for rid,e in entries.items() if e['required'] and not e['approved']]
    missing = sorted(set(kits)-standard.keys())
    write(root/'reports/review.json',dict(mode='automatic' if automatic else 'manual',
          overflow_rejections=rejected,pending=pending,missing_standards=missing,
          empty_pools=[kit for kit in kits if not pool[kit]]))
    if automatic and missing:
        raise ValueError(f'No usable caption for {missing}. Inspect reports/review.json and supply corrections.')
    if args.through=='review' or (pending and not automatic) or missing:
        print('Review captions/reviewed.json. See reports/review.json, then run captions --review-only --resume.')
        return
    write(folder/'standard_descriptions.json',standard)
    write(folder/'candidates.json',dict(templates=TEMPLATES,weights=cfg['training']['templates'],groups=mapping))
    return signature(folder,cfg)


def caption_table(root,cfg,targets):
    folder = root/'captions'
    fp = cfg['fingerprints'].get('captions')
    if not fp or fp!=signature(folder,cfg):
        raise ValueError('Incomplete or stale review. Run captions --resume.')
    pool = read(folder/'kit_caption_pool.json')
    standard = read(folder/'standard_descriptions.json')
    if set(pool)!={r['kit_name'] for r in cfg['kits']} or set(pool)!=set(standard):
        raise ValueError('Missing kit captions')
    for kit,ds in pool.items():
        if not (1<=len(ds)<=32 and len(set(s.casefold() for s in ds))==len(ds)
                and standard[kit] in ds and all(clean(s)==(s,None) for s in ds)):
            raise ValueError(f'Invalid pool for {kit}')
    mapping,lines = assemble(targets,pool)
    if read(folder/'candidates.json')!=dict(templates=list(TEMPLATES),weights=cfg['training']['templates'],groups=mapping):
        raise ValueError('Candidate mapping mismatch')
    for t in targets:
        kit = t['kit_name']
        group = key(kit,t['genre']) if t['split']=='train' else ''
        line = standard[kit]
        lines[key(line)] = line
        t.update(caption_group=group,caption='' if group else line,
                 caption_id='' if group else key(line),text_ids=[] if group else [key(line)])
    return lines
