"""Store the verified v2 real-frame bank as its own SQLite database."""
import argparse,sqlite3
from pathlib import Path
import numpy as np
from .aligned import NEW
from .bank import DB,load,dump,sha,FeatureExtractor,write
from sem_research.feature_research.direction import read_data
from sem_research.features.extractor import source_hash


def build(root):
    out=root/'database'
    out.mkdir(exist_ok=True)
    old=load(DB/'run.json')
    assert sha(DB/'features.sqlite')==old['checksums']['features.sqlite']
    ext=FeatureExtractor.from_schema((root/'schema.json').read_text())
    target=out/'features.sqlite'
    if not target.exists():
        temp=out/'building.sqlite'
        src=sqlite3.connect((DB/'features.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        dst=sqlite3.connect(temp)
        src.backup(dst)
        src.close()
        assert tuple(r[1] for r in dst.execute('pragma table_info(features)'))[1:]==ext.feature_names()
        sets=','.join('"'+k+'"=?' for k in ext.feature_names()[18:])
        for v in range(1,41):
            vid=f'vol_{v:02}'
            with np.load(root/'real'/(vid+'.npz')) as file:arr=file['x'].reshape(-1,66)
            keys=dst.execute('SELECT frame_id FROM frame_index WHERE volume=? ORDER BY iz,ix,iy',(vid,)).fetchall()
            dst.executemany('UPDATE features SET '+sets+' WHERE frame_id=?',
                            (row[18:].tolist()+[i] for row,(i,) in zip(arr,keys,strict=True)))
        dst.commit()
        assert dst.execute('pragma integrity_check').fetchone()==('ok',)
        dst.close()
        temp.replace(target)
    (out/'schema.json').write_text(ext.schema.serialize(),encoding='utf-8')
    dump(out/'run.json',dict(run_id=root.name,source=source_hash(),schema=ext.digest,
             n_images=25346,n_features=66,n_cells=25346*66,invalid=0,parent_sha256=old['checksums']['features.sqlite'],
             archive_sha256=old['archive_sha256'],ordered_png_hashes_sha256=old['ordered_png_hashes_sha256'],
             checksums={k:sha(out/k) for k in ('features.sqlite','schema.json')}))
    data,_,_=read_data(out,Path('configs/folds_cv5.json'))
    for k in ['vol','pos','q0','q1','delta']:
        np.testing.assert_array_equal(data[k],np.load(root/'inputs'/(k+'.npy')))
    print('SQL integrity and all model input arrays verified.')


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--run',type=Path,default=NEW)
    build(cli.parse_args().run)
