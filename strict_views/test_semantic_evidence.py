"""Tests for projection, label-free features, intervention geometry and paired controls."""
import unittest
import numpy as np
import torch

from .semantic_maps import spatial_maps, transform, compress
from .semantic_evidence import PAPER, CONDITIONS, SUBSETS, contrast_map, signals, subset, resolve
from .semantic_exposure import locations
from .semantic_probe import match
from .protocol import read, LABELS, HARD
from .conflict_report import Sample


class SemanticTests(unittest.TestCase):
    def test_projection_quantization_and_recentering(self):
        gen = torch.Generator().manual_seed(513)
        layer = torch.rand((8,12,4,4),generator=gen)
        w = torch.randn((12,5),generator=gen)
        b = torch.randn(5,generator=gen)
        pooled = layer.mean((2,3))
        maps = spatial_maps(layer,pooled,w)
        score = torch.nn.functional.normalize(pooled,dim=1)@w+b
        torch.testing.assert_close(maps.mean(1)+b,score)
        z,scale = compress(maps)
        frame = (score.numpy(),None,z.numpy(),scale.numpy())
        a,c = np.zeros(8,int),np.full(8,3)
        view = contrast_map(frame,a,c)
        np.testing.assert_allclose(view.mean(1),(score[:,3]-score[:,0]).numpy(),atol=1e-7)
        true = (maps[:,:,3]-maps[:,:,0]+b[3]-b[0]).numpy()
        self.assertTrue(np.all(abs(view-true)<=2*scale.numpy()[:,None]+1e-6))
        np.testing.assert_allclose(view,-contrast_map(frame,c,a))

    def test_equal_area_nonoverlapping_strips(self):
        x = torch.ones(1,3,128,128)
        masks = {k:transform(x,k)==0 for k in CONDITIONS[5:]}
        for mask in masks.values():
            self.assertEqual(mask.sum(),3*4096)
        self.assertFalse((masks['top']&masks['bottom']).any())
        self.assertFalse((masks['left']&masks['right']).any())
        self.assertFalse((masks['center']&masks['corners']).any())
        self.assertTrue(x.all())

    def test_exposure_locations(self):
        for a,b in zip(locations(4096),locations(4096)):
            h,w,y,x = a
            self.assertEqual(h*w,3840)
            self.assertTrue((y>=0).all() and (y+h<=128).all())
            self.assertTrue((x>=0).all() and (x+w<=128).all())
            np.testing.assert_array_equal(y,b[2])
            np.testing.assert_array_equal(x,b[3])

    def setUp(self):
        rng = np.random.default_rng(56)
        def frame():
            return (rng.normal(size=(17,5)),rng.normal(size=17),
                    rng.integers(-127,128,(17,16,5),dtype=np.int8),np.full(17,.05))
        self.a,self.b = frame(),frame()
        self.p = np.tile([.02,.56,.21,.10,.11],(17,1))
        self.q = np.tile([.01,.08,.53,.22,.16],(17,1))
        self.g = rng.normal(size=17)

    def test_swap_proposals(self):
        d,odds,x = signals(self.g,self.a,self.b,self.p,self.q,1)
        reverse,other,y = signals(-self.g,self.b,self.a,self.q,self.p,1)
        np.testing.assert_allclose(d,-reverse)
        np.testing.assert_allclose(odds,-other)
        for name in SUBSETS:
            np.testing.assert_allclose(subset(x,name),subset(y,name))

    def test_excluded_logits_and_residuals(self):
        _,_,before = signals(self.g,self.a,self.b,self.p,self.q,1,True)
        self.a[0][:,0] = 1.e6
        self.b[2][:,:,0] = 127
        _,_,after = signals(self.g,self.a,self.b,self.p,self.q,1,True)
        for name in before:
            np.testing.assert_array_equal(before[name],after[name])
        self.assertFalse(np.allclose(before['S'],before['wrong']))

    def test_supported_disagreement_only(self):
        with self.assertRaises(ValueError):
            signals(self.g,self.a,self.b,self.p,self.p,1)
        with self.assertRaises(ValueError):
            signals(self.g,self.a,self.b,self.p,np.roll(self.q,-2,axis=1),1)
        d,_,blocks = signals(self.g,self.a,self.b,self.p,self.q,1)
        fits = read(PAPER/'models.json')['models']['omit_hatch_train_18_x0_42']
        votes = resolve(self.g,self.a,self.b,self.p,self.q,1,fits,1.,fits['base'])
        same = (self.g>=0)==(d>=0)
        self.assertTrue(0<same.sum()<len(same))
        for name in SUBSETS:
            self.assertEqual(len(fits[name]['mu']),subset(blocks,name).shape[1])
            np.testing.assert_array_equal(votes[name][same],votes['gate'][same])

    def test_match_checks_every_source_memory(self):
        sample = Sample(HARD[LABELS[HARD-1]!=0])
        mask = sample.mask.copy()
        i = np.flatnonzero(mask[0])[0]
        z = np.zeros_like(mask,dtype=int)
        actions = np.stack([z,z,z])
        common = dict(mask=mask,old=z,new=z+1,current=z,step=z+1,memory=actions,
                      verifier=actions,unit=actions)
        other = {k:v.copy() for k,v in common.items()}
        other['memory'][2,0,i] = 7
        other['new'][1,i] = 2
        out = match(common,other,sample)
        self.assertEqual(out['common']['n'],mask.sum())
        self.assertEqual(out['pair']['n'],mask.sum()-1)
        self.assertEqual(out['step_memory']['n'],mask.sum()-2)
        self.assertEqual(out['step_memory']['unit']['delta']['pct'],0.)

    def test_equal_training_populations(self):
        primary = read(PAPER/'models.json')
        extra = read(PAPER/'exposure.json')
        self.assertEqual(primary['max_base_drift'],0.)
        self.assertEqual(len(primary['models']),36)
        self.assertEqual(primary['models'].keys(),extra['models'].keys())
        for k,fits in extra['models'].items():
            self.assertEqual(set(fits),set(SUBSETS))
            self.assertEqual(len(extra['counts'][k]),5)
            self.assertGreater(min(extra['counts'][k]),0)


if __name__=='__main__':
    unittest.main()
