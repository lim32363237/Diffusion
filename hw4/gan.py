from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
	def __init__(self, latent_dim: int = 128, base_ch: int = 64):
		super().__init__()
		self.latent_dim = latent_dim
		self.net = nn.Sequential(
			nn.ConvTranspose2d(latent_dim, base_ch * 8, 4, 1, 0, bias=False),
			nn.BatchNorm2d(base_ch * 8),
			nn.ReLU(True),
			nn.ConvTranspose2d(base_ch * 8, base_ch * 4, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch * 4),
			nn.ReLU(True),
			nn.ConvTranspose2d(base_ch * 4, base_ch * 2, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch * 2),
			nn.ReLU(True),
			nn.ConvTranspose2d(base_ch * 2, base_ch, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch),
			nn.ReLU(True),
			nn.ConvTranspose2d(base_ch, 3, 4, 2, 1, bias=False),
			nn.Tanh(),
		)
		self.apply(self._weights_init)

	@staticmethod
	def _weights_init(module):
		if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
			nn.init.normal_(module.weight.data, 0.0, 0.02)
			if getattr(module, "bias", None) is not None:
				nn.init.zeros_(module.bias.data)

	def forward(self, z: torch.Tensor) -> torch.Tensor:
		if z.ndim == 2:
			z = z[:, :, None, None]
		return self.net(z)


class Discriminator(nn.Module):
	def __init__(self, base_ch: int = 64):
		super().__init__()
		self.net = nn.Sequential(
			nn.Conv2d(3, base_ch, 4, 2, 1, bias=False),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(base_ch, base_ch * 2, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch * 2),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(base_ch * 2, base_ch * 4, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch * 4),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(base_ch * 4, base_ch * 8, 4, 2, 1, bias=False),
			nn.BatchNorm2d(base_ch * 8),
			nn.LeakyReLU(0.2, inplace=True),
			nn.Conv2d(base_ch * 8, 1, 4, 1, 0, bias=False),
		)
		self.apply(self._weights_init)

	@staticmethod
	def _weights_init(module):
		if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.BatchNorm2d)):
			nn.init.normal_(module.weight.data, 0.0, 0.02)
			if getattr(module, "bias", None) is not None:
				nn.init.zeros_(module.bias.data)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		logits = self.net(x)
		return logits.view(x.shape[0])


class GAN(nn.Module):
	def __init__(
		self,
		image_resolution: int = 64,
		latent_dim: int = 128,
		g_base_ch: int = 64,
		d_base_ch: int = 64,
		label_smoothing: float = 0.0,
	):
		super().__init__()
		assert image_resolution == 64, "Current GAN implementation supports 64x64 images."
		self.image_resolution = image_resolution
		self.latent_dim = latent_dim
		self.g_base_ch = g_base_ch
		self.d_base_ch = d_base_ch
		self.label_smoothing = label_smoothing

		self.generator = Generator(latent_dim=latent_dim, base_ch=g_base_ch)
		self.discriminator = Discriminator(base_ch=d_base_ch)

	@property
	def device(self):
		return next(self.parameters()).device

	def sample_noise(self, batch_size: int) -> torch.Tensor:
		return torch.randn(batch_size, self.latent_dim, device=self.device)

	@torch.no_grad()
	def sample(self, batch_size: int, z: Optional[torch.Tensor] = None) -> torch.Tensor:
		if z is None:
			z = self.sample_noise(batch_size)
		self.generator.eval()
		fake = self.generator(z)
		self.generator.train()
		return fake

	def get_d_loss(self, real: torch.Tensor) -> torch.Tensor:
		batch_size = real.shape[0]
		z = self.sample_noise(batch_size)

		with torch.no_grad():
			fake = self.generator(z)

		real_logits = self.discriminator(real)
		fake_logits = self.discriminator(fake)

		real_targets = torch.full_like(real_logits, 1.0 - self.label_smoothing)
		fake_targets = torch.zeros_like(fake_logits)

		real_loss = F.binary_cross_entropy_with_logits(real_logits, real_targets)
		fake_loss = F.binary_cross_entropy_with_logits(fake_logits, fake_targets)
		return real_loss + fake_loss

	def get_g_loss(self, batch_size: int) -> torch.Tensor:
		z = self.sample_noise(batch_size)
		fake = self.generator(z)
		fake_logits = self.discriminator(fake)
		targets = torch.ones_like(fake_logits)
		return F.binary_cross_entropy_with_logits(fake_logits, targets)

	def build_optimizers(self, lr_g: float = 2e-4, lr_d: float = 2e-4, betas=(0.5, 0.999)):
		opt_g = torch.optim.Adam(self.generator.parameters(), lr=lr_g, betas=betas)
		opt_d = torch.optim.Adam(self.discriminator.parameters(), lr=lr_d, betas=betas)
		return opt_g, opt_d

	def save(self, file_path):
		hparams = {
			"image_resolution": self.image_resolution,
			"latent_dim": self.latent_dim,
			"g_base_ch": self.g_base_ch,
			"d_base_ch": self.d_base_ch,
			"label_smoothing": self.label_smoothing,
		}
		dic = {
			"hparams": hparams,
			"state_dict": self.state_dict(),
		}
		torch.save(dic, file_path)

	def load(self, file_path):
		dic = torch.load(file_path, map_location="cpu", weights_only=False)
		self.load_state_dict(dic["state_dict"])
