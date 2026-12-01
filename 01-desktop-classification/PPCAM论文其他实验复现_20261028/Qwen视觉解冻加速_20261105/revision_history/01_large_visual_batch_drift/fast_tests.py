import unittest,torch
from fast_common import selected
class Tests(unittest.TestCase):
    def test_scope(self):
        jobs=selected();self.assertEqual(len(jobs),9);self.assertEqual({j['id'] for j in jobs},{'U0','U3','U6'});self.assertEqual(sum(j['optimizer_updates'] for j in jobs),63180)
    def test_batched_sdpa_forward_backward(self):
        torch.set_num_threads(2);torch.manual_seed(4)
        tensors=[torch.randn(3,2,784,8,requires_grad=True) for _ in range(3)]
        copies=[x.detach().clone().requires_grad_(True) for x in tensors]
        slow=torch.cat([torch.nn.functional.scaled_dot_product_attention(*(x[i:i+1] for x in tensors),dropout_p=0.,is_causal=False) for i in range(3)])
        fast=torch.nn.functional.scaled_dot_product_attention(*copies,dropout_p=0.,is_causal=False)
        torch.testing.assert_close(slow,fast,atol=1e-6,rtol=1e-5);slow.square().mean().backward();fast.square().mean().backward()
        for x,y in zip(tensors,copies):torch.testing.assert_close(x.grad,y.grad,atol=1e-7,rtol=1e-4)
if __name__=='__main__':unittest.main()
