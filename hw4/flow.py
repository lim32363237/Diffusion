from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn


class AffineCoupling(nn.Module):
	def __init__(self, data_dim: int, hidden_dim: int, num_hidden_layers: int, mask: torch.Tensor):
		super().__init__()
		self.data_dim = data_dim
		self.hidden_dim = hidden_dim
		self.num_hidden_layers = num_hidden_layers
		self.register_buffer("mask", mask.view(1, data_dim))

		layers = [nn.Linear(data_dim, hidden_dim), nn.ReLU(inplace=True)]
		for _ in range(num_hidden_layers - 1):
			layers += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(inplace=True)]
		layers += [nn.Linear(hidden_dim, data_dim * 2)]
		self.net = nn.Sequential(*layers)
		self._initialize()

	def _initialize(self):
		for module in self.modules():
			if isinstance(module, nn.Linear):
				nn.init.xavier_uniform_(module.weight)
				nn.init.zeros_(module.bias)

		# Make each coupling layer near-identity at the beginning of training.
		nn.init.zeros_(self.net[-1].weight)
		nn.init.zeros_(self.net[-1].bias)

	def _get_scale_translate(self, x: torch.Tensor):
		x_masked = x * self.mask
		s, t = self.net(x_masked).chunk(2, dim=1)
		s = torch.tanh(s) * (1.0 - self.mask)
		t = t * (1.0 - self.mask)
		return s, t

	def forward(self, x: torch.Tensor):
		s, t = self._get_scale_translate(x)
		y = x * torch.exp(s) + t
		log_det = s.sum(dim=1)
		return y, log_det

	def inverse(self, y: torch.Tensor):
		s, t = self._get_scale_translate(y)
		x = (y - t) * torch.exp(-s)
		log_det = -s.sum(dim=1)
		return x, log_det


class Permutation(nn.Module):
	def __init__(self, permutation: torch.Tensor):
		super().__init__()
		inverse = torch.empty_like(permutation)
		inverse[permutation] = torch.arange(permutation.shape[0], device=permutation.device)
		self.register_buffer("permutation", permutation)
		self.register_buffer("inverse_permutation", inverse)

	def forward(self, x: torch.Tensor):
		return x[:, self.permutation], x.new_zeros(x.shape[0])

	def inverse(self, y: torch.Tensor):
		return y[:, self.inverse_permutation], y.new_zeros(y.shape[0])


class Flow(nn.Module):
	def __init__(
		self,
		image_resolution: int = 64,
		num_flow_steps: int = 8,
		hidden_dim: int = 1024,
		num_hidden_layers: int = 2,
		logit_eps: float = 1e-5,
	):
		super().__init__()
		assert image_resolution > 0, "image_resolution must be positive"
		assert num_flow_steps > 0, "num_flow_steps must be positive"
		assert hidden_dim > 0, "hidden_dim must be positive"
		assert num_hidden_layers > 0, "num_hidden_layers must be positive"
		assert 0.0 < logit_eps < 0.5, "logit_eps must be in (0, 0.5)"

		self.image_resolution = image_resolution
		self.num_flow_steps = num_flow_steps
		self.hidden_dim = hidden_dim
		self.num_hidden_layers = num_hidden_layers
		self.logit_eps = logit_eps

		self.data_dim = 3 * image_resolution * image_resolution

		self.flow_layers = nn.ModuleList()
		for i in range(num_flow_steps):
			base_mask = ((torch.arange(self.data_dim) + i) % 2 == 0).float()
			self.flow_layers.append(
				AffineCoupling(
					data_dim=self.data_dim,
					hidden_dim=hidden_dim,
					num_hidden_layers=num_hidden_layers,
					mask=base_mask,
				)
			)

			perm = torch.randperm(self.data_dim)
			self.flow_layers.append(Permutation(perm))

	@property
	def device(self):
		return next(self.parameters()).device

	def _logit_transform(self, x: torch.Tensor):
		u = (x + 1.0) * 0.5
		u = u * (1.0 - 2.0 * self.logit_eps) + self.logit_eps
		u = u.clamp(self.logit_eps, 1.0 - self.logit_eps)

		z = torch.log(u) - torch.log1p(-u)
		log_scale = math.log((1.0 - 2.0 * self.logit_eps) * 0.5)
		log_det = (log_scale - torch.log(u) - torch.log1p(-u)).sum(dim=1)
		return z, log_det

	def _inv_logit_transform(self, z: torch.Tensor):
		u = torch.sigmoid(z)
		x01 = (u - self.logit_eps) / (1.0 - 2.0 * self.logit_eps)
		x = x01 * 2.0 - 1.0
		return x.clamp(-1.0, 1.0)

	def _forward_flow(self, x: torch.Tensor):
		log_det = x.new_zeros(x.shape[0])
		h = x
		for layer in self.flow_layers:
			h, inc = layer(h)
			log_det = log_det + inc
		return h, log_det

	def _inverse_flow(self, z: torch.Tensor):
		log_det = z.new_zeros(z.shape[0])
		h = z
		for layer in reversed(self.flow_layers):
			h, inc = layer.inverse(h)
			log_det = log_det + inc
		return h, log_det

	def get_loss(self, x: torch.Tensor):
		batch_size = x.shape[0]
		x = x.view(batch_size, -1)
		z0, log_det0 = self._logit_transform(x)
		z, log_det_flow = self._forward_flow(z0)
		log_det = log_det0 + log_det_flow

		log_prob_z = -0.5 * (z.pow(2) + math.log(2.0 * math.pi)).sum(dim=1)
		log_prob_x = log_prob_z + log_det
		nll = -log_prob_x.mean() / self.data_dim
		return nll

	@torch.no_grad()
	def sample(self, batch_size: int, z: Optional[torch.Tensor] = None):
		if z is None:
			z = torch.randn(batch_size, self.data_dim, device=self.device)
		x_flat, _ = self._inverse_flow(z)
		x_flat = self._inv_logit_transform(x_flat)
		x = x_flat.view(batch_size, 3, self.image_resolution, self.image_resolution)
		return x

	def build_optimizer(self, lr: float = 1e-4):
		return torch.optim.Adam(self.parameters(), lr=lr)

	def save(self, file_path):
		hparams = {
			"image_resolution": self.image_resolution,
			"num_flow_steps": self.num_flow_steps,
			"hidden_dim": self.hidden_dim,
			"num_hidden_layers": self.num_hidden_layers,
			"logit_eps": self.logit_eps,
		}
		dic = {
			"hparams": hparams,
			"state_dict": self.state_dict(),
		}
		torch.save(dic, file_path)

	def load(self, file_path):
		dic = torch.load(file_path, map_location="cpu", weights_only=False)
		self.load_state_dict(dic["state_dict"])
