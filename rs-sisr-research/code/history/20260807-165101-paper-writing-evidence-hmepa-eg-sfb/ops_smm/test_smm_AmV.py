import torch
from torch.autograd import Function

import smm_cuda


class SMMAmV(Function):
    @staticmethod
    def forward(ctx, a, b, index):
        ctx.save_for_backward(a, b, index)
        return smm_cuda.SMM_AmV_forward_cuda(
            a.contiguous(), b.contiguous(), index.contiguous()
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        a, b, index = ctx.saved_tensors
        grad_a, grad_b = smm_cuda.SMM_AmV_backward_cuda(
            grad_output.contiguous(),
            a.contiguous(),
            b.contiguous(),
            index.contiguous(),
        )
        return grad_a, grad_b, None


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("SMM_AmV test requires a CUDA GPU")

    device = torch.device("cuda")
    a_data = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        ],
        device=device,
        dtype=torch.float32,
    )
    b_data = torch.tensor(
        [
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
            [[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]],
        ],
        device=device,
        dtype=torch.float32,
    )
    index = torch.tensor(
        [
            [[0, 1], [1, 2], [0, 2]],
            [[2, 1], [1, 0], [0, 2]],
        ],
        device=device,
        dtype=torch.int32,
    )
    grad_output = torch.arange(
        1,
        a_data.size(0) * a_data.size(1) * b_data.size(2) + 1,
        device=device,
        dtype=torch.float32,
    ).view(a_data.size(0), a_data.size(1), b_data.size(2))

    a_cuda = a_data.clone().requires_grad_(True)
    b_cuda = b_data.clone().requires_grad_(True)
    output_cuda = SMMAmV.apply(a_cuda, b_cuda, index)
    output_cuda.backward(grad_output)

    a_reference = a_data.clone().requires_grad_(True)
    b_reference = b_data.clone().requires_grad_(True)
    batch_index = torch.arange(a_data.size(0), device=device)[:, None, None]
    selected_values = b_reference[batch_index, index.long()]
    output_reference = (a_reference.unsqueeze(-1) * selected_values).sum(dim=2)
    output_reference.backward(grad_output)

    torch.testing.assert_close(output_cuda, output_reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a_cuda.grad, a_reference.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_cuda.grad, b_reference.grad, rtol=1e-5, atol=1e-5)

    try:
        SMMAmV.apply(a_data, b_data, index.long())
    except RuntimeError as error:
        if "int32" not in str(error):
            raise
    else:
        raise AssertionError("SMM_AmV accepted an index tensor that was not int32")

    torch.cuda.synchronize()
    print("SMM_AmV forward/backward: PASS")


if __name__ == "__main__":
    main()
