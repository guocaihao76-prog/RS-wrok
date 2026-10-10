import torch
from torch.autograd import Function

import smm_cuda


class SMMQmK(Function):
    @staticmethod
    def forward(ctx, a, b, index):
        ctx.save_for_backward(a, b, index)
        return smm_cuda.SMM_QmK_forward_cuda(
            a.contiguous(), b.contiguous(), index.contiguous()
        )

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_output):
        a, b, index = ctx.saved_tensors
        grad_a, grad_b = smm_cuda.SMM_QmK_backward_cuda(
            grad_output.contiguous(),
            a.contiguous(),
            b.contiguous(),
            index.contiguous(),
        )
        return grad_a, grad_b, None


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("SMM_QmK test requires a CUDA GPU")

    device = torch.device("cuda")
    a_data = torch.tensor(
        [[[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12], [13, 14, 15]]],
        device=device,
        dtype=torch.float32,
    )
    b_data = torch.tensor(
        [[[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]],
        device=device,
        dtype=torch.float32,
    )
    index = torch.tensor(
        [[[0, 1], [1, 0], [2, 2], [0, 1], [1, 0]]],
        device=device,
        dtype=torch.int32,
    )
    grad_output = torch.arange(
        1,
        index.numel() + 1,
        device=device,
        dtype=torch.float32,
    ).view_as(index)

    a_cuda = a_data.clone().requires_grad_(True)
    b_cuda = b_data.clone().requires_grad_(True)
    output_cuda = SMMQmK.apply(a_cuda, b_cuda, index)
    output_cuda.backward(grad_output)

    a_reference = a_data.clone().requires_grad_(True)
    b_reference = b_data.clone().requires_grad_(True)
    dense_reference = torch.bmm(a_reference, b_reference)
    output_reference = dense_reference.gather(2, index.long())
    output_reference.backward(grad_output)

    torch.testing.assert_close(output_cuda, output_reference, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(a_cuda.grad, a_reference.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(b_cuda.grad, b_reference.grad, rtol=1e-5, atol=1e-5)

    try:
        SMMQmK.apply(a_data, b_data, index.long())
    except RuntimeError as error:
        if "int32" not in str(error):
            raise
    else:
        raise AssertionError("SMM_QmK accepted an index tensor that was not int32")

    torch.cuda.synchronize()
    print("SMM_QmK forward/backward: PASS")


if __name__ == "__main__":
    main()
