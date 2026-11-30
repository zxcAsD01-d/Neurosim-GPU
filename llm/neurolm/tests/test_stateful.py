"""State continuity, causal equivalence and gradients across chunk boundaries."""
import copy
import unittest

import torch
from torch.nn import functional as F

from neurolm.model import CorticoHippocampalLM, HippocampalUnit, SpatialNeurogenesisLM, ca3_chunkwise_ltp
from neurolm.stateful import forward_chunk, reference_scan, state_bytes
from neurolm.streaming import init_state, step


def tiny_model(device="cpu"):
    torch.manual_seed(73)
    model = CorticoHippocampalLM(SpatialNeurogenesisLM(41, 16, 2, 8))
    model.hippocampus.append(HippocampalUnit(16, 2, 4))
    torch.nn.init.normal_(model.hippocampus[0].ca1_out.weight, std=0.08)
    return model.to(device)


class StatefulTests(unittest.TestCase):
    def test_short_tail_with_fast_decay_has_finite_state_and_gradients(self):
        torch.manual_seed(127)
        q, key, value = [torch.randn(2, 2, 5, 4) for _ in range(3)]
        key = F.normalize(key, dim=-1)
        eta = torch.full((2, 2, 5), 0.3)
        decay = torch.tensor([0.1, 0.2], requires_grad=True)
        initial = torch.randn(2, 2, 4, 4, requires_grad=True)
        output, actual = ca3_chunkwise_ltp(q, key, value, eta, decay, initial_state=initial)
        expected, reads = initial, []
        for index in range(5):
            expected = decay.view(1, 2, 1, 1) * expected
            residual = value[:, :, index] - torch.einsum("bhij,bhj->bhi", expected, key[:, :, index])
            expected = expected + torch.einsum("bhi,bhj->bhij", 0.3 * residual, key[:, :, index])
            reads.append(torch.einsum("bhij,bhj->bhi", expected, q[:, :, index]))
        torch.testing.assert_close(output, torch.stack(reads, 2), atol=2e-6, rtol=2e-6)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        actual_grad = torch.autograd.grad(actual.square().sum(), (decay, initial), retain_graph=True)
        expected_grad = torch.autograd.grad(expected.square().sum(), (decay, initial))
        for left, right in zip(actual_grad, expected_grad):
            self.assertTrue(bool(left.isfinite().all()))
            torch.testing.assert_close(left, right, atol=2e-6, rtol=2e-6)

    def test_chunk_and_token_equivalence(self):
        model = tiny_model().eval()
        ids = torch.randint(0, 41, (2, 69))
        with torch.no_grad():
            expected = model.forward_hidden(ids)
            state, chunks = None, []
            for piece in ids.split(17, dim=1):
                hidden, state = forward_chunk(model, piece, state)
                chunks.append(hidden)
            actual = torch.cat(chunks, dim=1)
            torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
            token_state = init_state(model, 2)
            for token in ids.unbind(1):
                logits = step(model, token, token_state)
            torch.testing.assert_close(logits, F.linear(actual[:, -1], model.neocortex.in_embed.weight),
                                       atol=2e-5, rtol=2e-5)
            for left, right in zip(state.cortex + state.hippocampus,
                                   token_state.cortex + token_state.hippocampus):
                for a, b in zip(left, right):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
            self.assertEqual(state_bytes(state), state_bytes(init_state(model, 2)))

    def test_cross_chunk_gradients(self):
        full = tiny_model()
        chunked = copy.deepcopy(full)
        ids = torch.randint(0, 41, (2, 19))
        hidden, _ = forward_chunk(full, ids)
        hidden[:, -3:].square().sum().backward()
        _, state = forward_chunk(chunked, ids[:, :7], checkpoint_layers=True)
        hidden, _ = forward_chunk(chunked, ids[:, 7:], state, checkpoint_layers=True)
        hidden[:, -3:].square().sum().backward()
        for (name, left), (_, right) in zip(full.named_parameters(), chunked.named_parameters()):
            if left.grad is not None:
                self.assertIsNotNone(right.grad, name)
                torch.testing.assert_close(left.grad, right.grad, atol=3e-4, rtol=3e-4, msg=name)

    def test_bad_inputs(self):
        model = tiny_model()
        with self.assertRaises(ValueError):
            forward_chunk(model, torch.empty(2, 0, dtype=torch.long))
        with self.assertRaises(ValueError):
            forward_chunk(model, torch.ones(2, 4, dtype=torch.long), init_state(model, 1))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_scan_initial_and_terminal_gradients(self):
        from neurolm.kernels.stateful_nmda import StatefulNMDAScan
        torch.manual_seed(791)
        inputs = [torch.randn(2, 17, 19, device="cuda") * 0.3 for _ in range(3)]
        inputs += [torch.rand(19, device="cuda") * 0.7 + 0.15 for _ in range(3)]
        inputs += [torch.randn(19, device="cuda") * 0.2 for _ in range(4)]
        inputs += [torch.randn(2, 19, device="cuda") * 0.1 for _ in range(3)]
        reference = [tensor.clone().requires_grad_() for tensor in inputs]
        actual = [tensor.clone().requires_grad_() for tensor in inputs]
        expected_outputs = reference_scan(*reference)
        outputs = StatefulNMDAScan.apply(*actual)
        for a, b in zip(outputs, expected_outputs):
            torch.testing.assert_close(a, b, atol=3e-5, rtol=3e-5)
        sum(t.square().sum() for t in expected_outputs).backward()
        sum(t.square().sum() for t in outputs).backward()
        for index, (a, b) in enumerate(zip(actual, reference)):
            torch.testing.assert_close(a.grad, b.grad, atol=3e-4, rtol=3e-4, msg=str(index))


if __name__ == "__main__":
    unittest.main()
