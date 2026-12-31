"""Exercise the new archive reader with synthetic run identities inside an isolated copy."""
import tempfile,shutil,json
from pathlib import Path
import sys
arc=Path('/mnt/d/ExMekh-MTP5M/archivio120/articolo-20261215')
sys.path.insert(0,str(arc/'strumenti'))
from tabelle import export
from provenienza import load,sha
with tempfile.TemporaryDirectory() as td:
    dest=Path(td)/'registro'
    dest.mkdir()
    raw=dest/'risultati120'
    (dest.parent/'base').symlink_to(arc/'base',target_is_directory=True)
    shutil.copytree(arc/'registro/risultati120',raw,ignore=shutil.ignore_patterns('*.png','*.csv'))
    ref=raw/'search/seq2seq-L/trial-00'
    a=load(raw/'experiment.json')
    b=load(raw/'dual.json')['identity']
    (raw/'comparison').mkdir()
    selection=raw/'comparison/selected.json'
    selection.write_text('[]')
    for stage,name,identity in [('search','ssd-L/A-base-35',a),('search_b','ssd-L/B-lr-137',b),('final','ssd-L',dict(b,selection=sha(selection)))]:
        path=raw/stage/name
        path.mkdir(parents=True,exist_ok=True)
        meta=load(ref/'run.json')
        r=load(ref/'metrics.json')
        meta['identity']=identity
        meta['config'].update(arch='ssd',phase='final' if stage=='final' else 'search')
        r['config']=meta['config']
        if stage=='final':
            meta['size']=dict(train=4000000,val=500000,test=500000)
            r['origins']=4000000
            for x in r['history']:x['horizon_counts']=[16000000]+[0]*119
        (path/'run.json').write_text(json.dumps(meta))
        (path/'metrics.json').write_text(json.dumps(r))
    print(export(raw,dest)['epochs'],'epochs with simulated A, B and final metadata')
    export(raw,dest)
    print('repeat and lineage checks OK')

