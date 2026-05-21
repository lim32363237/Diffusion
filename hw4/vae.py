from __future__ import annotations

from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from module import DownSample, Swish, UpSample


class ConvBlock(nn.Module):
	def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0):
		super().__init__()
		self.block = nn.Sequential(
			nn.GroupNorm(32, in_ch),
			Swish(),
			nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1),
			nn.GroupNorm(32, out_ch),
			Swish(),
			nn.Dropout(dropout),
			nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1),
		)
		self.shortcut = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()
		self.initialize()

	def initialize(self):
		for module in self.modules():
			if isinstance(module, (nn.Conv2d, nn.Linear)):
				nn.init.xavier_uniform_(module.weight)
				if module.bias is not None:
					nn.init.zeros_(module.bias)
		nn.init.xavier_uniform_(self.block[-1].weight, gain=1e-5)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.shortcut(x) + self.block(x)


class VAE(nn.Module):
	def __init__(
		self,
		image_resolution: int = 64,
		ch: int = 64,
		ch_mult: Sequence[int] = (1, 2, 2, 4),
		latent_dim: int = 256,
		dropout: float = 0.0,
		kl_weight: float = 1e-4,
	):
		super().__init__()
		assert image_resolution % 8 == 0, "image_resolution must be divisible by 8"
		self.image_resolution = image_resolution
		self.ch = ch
		self.ch_mult = tuple(ch_mult)
		self.latent_dim = latent_dim
		self.dropout = dropout
		self.kl_weight = kl_weight

		self.feature_resolution = image_resolution // 8

		self.head = nn.Conv2d(3, ch, kernel_size=3, stride=1, padding=1)

		self.down_blocks = nn.ModuleList()
		now_ch = ch
		for i, mult in enumerate(self.ch_mult):
			out_ch = ch * mult
			self.down_blocks.append(ConvBlock(now_ch, out_ch, dropout=dropout))
			now_ch = out_ch
			if i != len(self.ch_mult) - 1:
				self.down_blocks.append(DownSample(now_ch))

		self.bottleneck = ConvBlock(now_ch, now_ch, dropout=dropout)
		self.encoder_channels = now_ch
		self.flatten_dim = now_ch * self.feature_resolution * self.feature_resolution
		self.to_mu = nn.Linear(self.flatten_dim, latent_dim)
		self.to_logvar = nn.Linear(self.flatten_dim, latent_dim)

		self.from_latent = nn.Linear(latent_dim, self.flatten_dim)

		self.up_blocks = nn.ModuleList()
		self.up_channels = now_ch
		for i, mult in reversed(list(enumerate(self.ch_mult))):
			out_ch = ch * mult
			self.up_blocks.append(ConvBlock(self.up_channels, out_ch, dropout=dropout))
			self.up_channels = out_ch
			if i != 0:
				self.up_blocks.append(UpSample(self.up_channels))

		self.tail = nn.Sequential(
			nn.GroupNorm(32, self.up_channels),
			Swish(),
			nn.Conv2d(self.up_channels, 3, kernel_size=3, stride=1, padding=1),
		)

		self.initialize()

	def initialize(self):
		nn.init.xavier_uniform_(self.head.weight)
		nn.init.zeros_(self.head.bias)
		nn.init.xavier_uniform_(self.to_mu.weight)
		nn.init.zeros_(self.to_mu.bias)
		nn.init.xavier_uniform_(self.to_logvar.weight)
		nn.init.zeros_(self.to_logvar.bias)
		nn.init.xavier_uniform_(self.from_latent.weight)
		nn.init.zeros_(self.from_latent.bias)
		nn.init.xavier_uniform_(self.tail[-1].weight, gain=1e-5)
		nn.init.zeros_(self.tail[-1].bias)

	@property
	def device(self):
		return next(self.parameters()).device

	def encode(self, x: torch.Tensor):
		h = self.head(x)
		for layer in self.down_blocks:
			if isinstance(layer, DownSample):
				h = layer(h, None)
			else:
				h = layer(h)
		h = self.bottleneck(h)
		h = h.view(h.shape[0], -1)
		mu = self.to_mu(h)
		logvar = self.to_logvar(h)
		return mu, logvar

	def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
		std = torch.exp(0.5 * logvar)
		eps = torch.randn_like(std)
		return mu + eps * std

	def decode(self, z: torch.Tensor):
		h = self.from_latent(z)
		h = h.view(z.shape[0], self.encoder_channels, self.feature_resolution, self.feature_resolution)
		for layer in self.up_blocks:
			if isinstance(layer, UpSample):
				h = layer(h, None)
			else:
				h = layer(h)
		h = self.tail(h)
		return torch.tanh(h)

	def forward(self, x: torch.Tensor):
		mu, logvar = self.encode(x)
		z = self.reparameterize(mu, logvar)
		recon = self.decode(z)
		return recon, mu, logvar

	def get_loss(self, x: torch.Tensor):
		recon, mu, logvar = self.forward(x)
		recon_loss = F.l1_loss(recon, x, reduction="mean")
		kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
		loss = recon_loss + self.kl_weight * kl_loss
		return loss

	@torch.no_grad()
	def sample(self, batch_size: int, z: Optional[torch.Tensor] = None):
		if z is None:
			z = torch.randn(batch_size, self.latent_dim, device=self.device)
		return self.decode(z)

	def save(self, file_path):
		hparams = {
			"image_resolution": self.image_resolution,
			"ch": self.ch,
			"ch_mult": self.ch_mult,
			"latent_dim": self.latent_dim,
			"dropout": self.dropout,
			"kl_weight": self.kl_weight,
		}
		dic = {"hparams": hparams, "state_dict": self.state_dict()}
		torch.save(dic, file_path)

	def load(self, file_path):
		dic = torch.load(file_path, map_location="cpu", weights_only=False)
		state_dict = dic["state_dict"]
		self.load_state_dict(state_dict)
