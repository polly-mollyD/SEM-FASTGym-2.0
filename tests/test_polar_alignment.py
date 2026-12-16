import json
from dataclasses import replace
import numpy as np
import pytest
from sem_agent.features import Frame,Polar
from sem_research.features import FeatureConfig,FeatureExtractor


@pytest.mark.parametrize('shape',[(388,388),(185,201),(126,156)])
@pytest.mark.parametrize('dtype',[np.uint8,np.uint16,np.float32])
def test_centered_bins(shape,dtype):
    im=np.random.default_rng(16).uniform(0,65535 if dtype==np.uint16 else 255,shape).astype(dtype)
    ext=FeatureExtractor(replace(FeatureConfig(),groups=('F03',)))
    ref=Polar()
    actual=ext.extract(im)
    v,ok=ref.compute(Frame(im))
    np.testing.assert_array_equal(actual.values,v.astype('f4'))
    np.testing.assert_array_equal(actual.valid,ok)
    assert ext.schema.version==2 and tuple(ref.edges)==ext.schema.config.bands
    assert ext.schema.config.noise_multiplier==0


def test_v1_legacy_roundtrip():
    ext=FeatureExtractor(FeatureConfig(groups=('F03',),bands=(.025,.06,.12,.22,.38),
                                       noise_multiplier=3.,polar_convention='legacy'))
    meta=json.loads(ext.schema.serialize())
    assert meta['version']==1 and 'polar_convention' not in meta['config']
    saved=FeatureExtractor.from_schema(json.dumps(meta))
    assert saved.digest==ext.digest
    assert saved.digest!=FeatureExtractor(FeatureConfig(groups=('F03',))).digest


def test_non_denoised_power_without_threshold():
    ext=FeatureExtractor(FeatureConfig.load('configs/features.yaml'))
    assert ext.schema.config.polar_convention=='centered' and ext.schema.config.noise_multiplier==0
    im=np.zeros((388,388),dtype=np.uint8)
    im[194,194]=1
    r=ext.extract(im)
    expected=Polar().compute(Frame(im))[0]
    np.testing.assert_array_equal(r.values[30:62],expected.astype('f4'))
    assert np.all(r.values[30:62]>0)
