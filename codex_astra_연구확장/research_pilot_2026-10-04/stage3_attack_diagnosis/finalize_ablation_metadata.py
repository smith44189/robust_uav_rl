"""Finalize progress metadata after an immutable successful ablation run."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);a=p.parse_args()
    read=lambda f:json.loads(f.read_text(encoding='utf-8'))
    sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
    write=lambda f,v:f.write_text(json.dumps(v,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    r=a.run;result=read(r/'results.json')
    assert result['status']=='completed' and result['trained_arms']==12
    assert not (r/'metadata_finalization.json').exists(), 'Already finalized'
    inputs=read(r/'source_manifest.json')
    assert all(sha(Path(f))==h for f,h in inputs['sources'].items())
    before=read(r/'status.json');before_hash=sha(r/'status.json')
    final=dict(status='completed',completed_pairs=result['paired_seeds'],total_pairs=6,elapsed_s=result['elapsed_wall_s'])
    write(r/'status.json',final)
    write(r/'metadata_finalization.json',dict(finalized_utc=datetime.now(timezone.utc).isoformat(),
        reason='Frozen runner left its final progress entry as running 6/6. Canonical results.json already completed successfully.',
        previous_status=before,previous_status_sha256=before_hash,final_status=final,final_status_sha256=sha(r/'status.json'),
        unchanged_results_sha256=sha(r/'results.json'),all_frozen_input_hashes_unchanged=True,
        finalizer_sha256=sha(Path(__file__)),experiment_data_modified=False))
    write(r/'artifact_manifest.json',{str(f.relative_to(r)):sha(f) for f in sorted(r.rglob('*')) if f.is_file() and f.name!='artifact_manifest.json'})
    print('Completion metadata finalized; experiment data and frozen source unchanged.')

if __name__=='__main__':main()
