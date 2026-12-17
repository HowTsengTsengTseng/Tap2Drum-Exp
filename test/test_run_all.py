import csv
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from scripts.pipeline_setup import select_kits
from tap2drum.captions import select_automatic
from tap2drum.common import ROOT


class PipelineLauncher(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_kits(self):
        src = self.dir/'kits.csv'
        dst = self.dir/'selected.csv'
        with src.open('w') as f:
            w = csv.writer(f)
            w.writerow(['kit_name','reference_ids','rationale','complete','audition_wavs'])
            for i in range(22):
                w.writerow([str(i),'a|b|c','',i>0,f'{i}|{i}|{i}'])
        with patch('scripts.pipeline_setup.spectrum',side_effect=lambda p:np.array([float(p.name)])):
            select_kits(self.dir,src,dst)
        with dst.open() as f:
            kits = {r['kit_name'] for r in csv.DictReader(f)}
        self.assertEqual(len(kits),16)
        self.assertNotIn('0',kits)
        select_kits(self.dir,src,dst)  # no re-selection or audio read

    def test_auto_captions(self):
        pool = {'A':['Too long.','Short.','Good.'],'B':['First.','Manual.']}
        standard = {'B':'Manual.'}
        targets = [dict(kit_name=k,split='train',genre='rock') for k in pool]
        def tokenize(lines,**kw):
            return {'input_ids':[[0]*(65 if 'rock' in line and 'Too long.' in line else 64) for line in lines]}
        rejected = select_automatic(pool,standard,targets,tokenize)
        self.assertEqual(rejected,{'A':1,'B':0})
        self.assertEqual(standard,{'A':'Short.','B':'Manual.'})
        self.assertEqual(pool['A'],['Short.','Good.'])

    def launch(self,fail=False):
        data = self.dir/'test data'
        data.mkdir(exist_ok=True)
        (data/'e-gmd-v1.0.0.csv').touch()
        tools = self.dir/'bin'
        tools.mkdir(exist_ok=True)
        for name,body in [('uv','exit 0'),('python',r'''
echo "$*" >> "$CALLS"
case "$*" in
    *pipeline_setup\ setup*) printf "%s\\n" "/tmp/dac file.pt" "$RUN_DIR" cuda ;;
    *extract_egmd_nmf*) exit "$NMF_STATUS" ;;
    *preprocess_egmd.py\ validate*) touch "$PROCESSED_ROOT/READY.json" ;;
esac
''')]:
            path = tools/name
            path.write_text('#!/bin/bash\n'+body)
            path.chmod(0o755)
        env = dict(os.environ,PATH=str(tools)+':'+os.environ['PATH'],UV_PROJECT_ENVIRONMENT=str(self.dir),
                   RUN_DIR=str(self.dir/'out'),PROCESSED_ROOT=str(self.dir/'cache'),MANUAL='0',
                   CALLS=str(self.dir/'calls'),NMF_STATUS='1' if fail else '0')
        result = subprocess.run(['bash',str(ROOT/'scripts/run_all.sh'),str(data)],cwd=self.dir,
                                env=env,capture_output=True,text=True,timeout=15)
        self.assertTrue((self.dir/'calls').exists(),result.stdout+result.stderr)
        return result,(self.dir/'calls').read_text()

    def test_launch_and_resume(self):
        r,calls = self.launch()
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        self.assertIn('--auto-select',calls)
        self.assertLess(calls.index('codec --'),calls.index('text --'))
        self.assertLess(calls.index('validate --'),calls.index('--check-data'))
        self.assertTrue('--session-hours' in calls.splitlines()[-1])
        ckpt = self.dir/'out/checkpoints/step_000500.pt'
        ckpt.parent.mkdir(parents=True)
        ckpt.touch()
        (self.dir/'calls').unlink()
        r,calls = self.launch()
        self.assertEqual(r.returncode,0,r.stdout+r.stderr)
        self.assertNotIn('preprocess_egmd',calls)
        self.assertIn('--resume latest',calls)

    def test_failed_nmf_blocks_training(self):
        r,calls = self.launch(fail=True)
        self.assertNotEqual(r.returncode,0)
        self.assertNotIn('validate --',calls)
        self.assertNotIn('train.train',calls)
