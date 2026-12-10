"""First-kind exponential coordinates for the five frozen latent groups."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Group:
    dimensions: int
    rank: int
    coordinates: tuple

    def identity(self, reference):
        return torch.zeros_like(reference)

    def inverse(self, value):
        return -value

    def exp(self, algebra):
        return algebra

    def log(self, value):
        return value

    def central_bracket(self, left, right):
        n = self.rank
        if n == 0:
            return torch.zeros_like(left[..., 0] + right[..., 0])
        products = left[..., :n] * right[..., n:2*n] - left[..., n:2*n] * right[..., :n]
        return products[..., 0] if n == 1 else products.sum(dim=-1)

    def product(self, left, right, use_bracket=True):
        summed = left + right
        if not self.rank or not use_bracket:
            return summed
        center = 2*self.rank
        changed = summed[..., center] + 0.5 * self.central_bracket(left, right)
        return torch.cat((summed[..., :center], changed.unsqueeze(-1), summed[..., center+1:]), dim=-1)

    def left_gradient(self, value, grad):
        n = self.rank
        if not n:
            return grad
        half_center_gradient = 0.5 * grad[..., 2*n:2*n+1]
        x = grad[..., :n] - value[..., n:2*n] * half_center_gradient
        y = grad[..., n:2*n] + value[..., :n] * half_center_gradient
        return torch.cat((x, y, grad[..., 2*n:]), dim=-1)


GROUPS = {
    "R3": Group(3, 0, ("x1", "y1", "z")),
    "H3": Group(3, 1, ("x1", "y1", "z")),
    "R5": Group(5, 0, ("u1", "u2", "u3", "u4", "u5")),
    "H3xR2": Group(5, 1, ("x1", "y1", "z", "u1", "u2")),
    "H5": Group(5, 2, ("x1", "x2", "y1", "y2", "z")),
}
