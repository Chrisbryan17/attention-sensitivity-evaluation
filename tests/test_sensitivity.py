import unittest
import torch
import torch.nn.functional as F
from attention_sensitivity import AttentionTrace, exact_attention_sensitivity, fp_attention, D, KVHEADS, QHEADS, HIDDEN
torch.set_num_threads(1)

def fixture(seed=391, length=2):
    g=torch.Generator().manual_seed(seed)
    return AttentionTrace(0,torch.randn(KVHEADS,QHEADS//KVHEADS,length,D,generator=g),
        torch.randn(length,KVHEADS,D,generator=g),torch.randn(length,KVHEADS,D,generator=g))

class SensitivityTests(unittest.TestCase):
    def test_shapes_nonnegative(self):
        tr=fixture()
        s=exact_attention_sensitivity(tr)
        self.assertEqual(tuple(s.shape),(D,))
        self.assertTrue(torch.isfinite(s).all() and (s>=0).all())

    def test_identity_projection_matches_unprojected(self):
        tr=fixture(9,3)
        a=exact_attention_sensitivity(tr);b=exact_attention_sensitivity(tr,torch.eye(HIDDEN))
        torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-4)

    def test_projected_metric_matches_autograd_jvp(self):
        tr=fixture()
        w=torch.randn(HIDDEN,HIDDEN,generator=torch.Generator().manual_seed(81))*.01
        s=exact_attention_sensitivity(tr,w)
        def output(k):
            y,_=fp_attention(tr.q,k.transpose(0,1),tr.v.transpose(0,1),0)
            return F.linear(y.reshape(QHEADS,2,D).transpose(0,1).reshape(2,HIDDEN),w)
        for channel in [0,19,63]:
            total=0.
            for h in range(KVHEADS):
                for token in range(2):
                    direction=torch.zeros_like(tr.k);direction[token,h,channel]=1.
                    _,dy=torch.autograd.functional.jvp(output,tr.k,direction)
                    total+=dy.square().sum().item()
            self.assertAlmostEqual(total/KVHEADS,s[channel].item(),delta=2e-5)

    def test_zero_queries_have_zero_sensitivity(self):
        tr=fixture();tr.q.zero_()
        self.assertTrue(torch.equal(exact_attention_sensitivity(tr,torch.eye(HIDDEN)),torch.zeros(D)))

    def test_single_token_has_zero_key_sensitivity(self):
        tr=fixture(length=1)
        self.assertTrue(torch.equal(exact_attention_sensitivity(tr,torch.eye(HIDDEN)),torch.zeros(D)))

    def test_bad_projection_rejected(self):
        with self.assertRaises(ValueError):exact_attention_sensitivity(fixture(),torch.eye(3))

    def test_future_values_do_not_change_first_query(self):
        tr=fixture()
        a,_=fp_attention(tr.q,tr.k.transpose(0,1),tr.v.transpose(0,1),0)
        tr.k[1]*=123.;tr.v[1]*=-99.
        b,_=fp_attention(tr.q,tr.k.transpose(0,1),tr.v.transpose(0,1),0)
        torch.testing.assert_close(a[:,:,0],b[:,:,0],rtol=0,atol=0)

if __name__=='__main__':unittest.main()
