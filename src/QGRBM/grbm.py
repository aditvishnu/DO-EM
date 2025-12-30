import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class GRBM(nn.Module):
    """Gaussian-Bernoulli Restricted Boltzmann Machines (GRBM)"""

    def __init__(
        self,
        visible_size,
        hidden_size,
        CD_step=1,
        CD_burnin=0,
        init_var=1e-0,
        inference_method="Gibbs",
        Langevin_step=10,
        Langevin_eta=1.0,
        is_anneal_Langevin=True,
        Langevin_adjust_step=0,
    ) -> None:
        super().__init__()
        # we use samples in [CD_burnin, CD_step) steps
        assert CD_burnin >= 0 and CD_burnin <= CD_step
        assert inference_method in ["Gibbs", "Langevin", "Gibbs-Langevin"]

        self.visible_size = visible_size
        self.hidden_size = hidden_size
        self.CD_step = CD_step
        self.CD_burnin = CD_burnin
        self.init_var = init_var
        self.inference_method = inference_method
        self.Langevin_step = Langevin_step
        self.Langevin_eta = Langevin_eta
        self.is_anneal_Langevin = is_anneal_Langevin
        self.Langevin_adjust_step = Langevin_adjust_step

        self.W = nn.Parameter(torch.Tensor(visible_size, hidden_size))
        self.b = nn.Parameter(torch.Tensor(hidden_size))
        self.g = nn.Parameter(torch.Tensor(hidden_size))
        self.mu = nn.Parameter(torch.Tensor(visible_size))
        self.log_var = nn.Parameter(torch.Tensor(visible_size))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(
            self.W,
            std=1.0 * self.init_var / np.sqrt(self.visible_size + self.hidden_size),
        )
        nn.init.constant_(self.b, 0.0)
        nn.init.constant_(self.g, 0.0)
        nn.init.constant_(self.mu, 0.0)
        nn.init.constant_(self.log_var, np.log(self.init_var))  # init variance = 1.0

    def get_var(self):
        return self.log_var.exp().clip(min=1e-8)

    def set_Langevin_eta(self, eta):
        self.Langevin_eta = eta

    def set_Langevin_adjust_step(self, step):
        self.Langevin_adjust_step = step

    @torch.no_grad()
    def energy_grad_param(self, v, hz, hx):
        # compute the gradient (parameter) of energy averaged over batch size
        var = self.get_var()
        grad = {}
        grad["W"] = -torch.einsum("bi,bj->ij", v / var, hz) / v.shape[0]
        grad["b"] = -hz.mean(dim=0)
        grad["g"] = -hx.mean(dim=0)
        grad["mu"] = ((self.mu - v) / var).mean(dim=0)
        grad["log_var"] = (
            -0.5 * (v - self.mu) ** 2 / var + ((v / var) * hz.mm(self.W.T))
        ).mean(dim=0)
        return grad


    @torch.no_grad()
    def prob_hz_given_v(self, v, var):
        logits = (v / var).mm(self.W) + self.b
        D = (logits**2 + self.g**2).sqrt()
        prob = (0.5 * (torch.nan_to_num(logits / D) * D.tanh() + 1)).clamp(0, 1)
        return prob

    @torch.no_grad()
    def prob_hx_given_v(self, v, var):
        logits = (v / var).mm(self.W) + self.b
        D = (logits**2 + self.g**2).sqrt()
        return (0.5 * ((torch.nan_to_num(self.g / D) * (D.tanh())) + 1)).clamp(0, 1)

    @torch.no_grad()
    def prob_v_given_h(self, h):
        return h.mm(self.W.T) + self.mu


    @torch.no_grad()
    def Gibbs_sampling_vh(self, v, num_steps=10, burn_in=0):
        samples, var = [], self.get_var()
        std = var.sqrt()
        p = self.prob_hz_given_v(v, var)
        hz = torch.bernoulli(p)
        hx = torch.bernoulli(self.prob_hx_given_v(v, var))
        for ii in range(num_steps):
            # backward sampling
            mu = self.prob_v_given_h(hz)
            v = mu + torch.randn_like(mu) * std

            # forward sampling
            p = self.prob_hz_given_v(v, var)
            hz = torch.bernoulli(p)
            hx = torch.bernoulli(self.prob_hx_given_v(v, var))

            if ii >= burn_in:
                samples += [(v, hz, hx)]

        return samples


    @torch.no_grad()
    def reconstruction(self, v):
        v, var = v.view(v.shape[0], -1), self.get_var()
        prob_hz = self.prob_hz_given_v(v, var)
        v_bar = self.prob_v_given_h(prob_hz)
        return F.mse_loss(v, v_bar)

    @torch.no_grad()
    def sampling(self, v_init, num_steps=1, save_gap=1):
        v_shape = v_init.shape
        v = v_init.view(v_shape[0], -1)
        var = self.get_var()

        # Use only Gibbs sampling
        samples = self.Gibbs_sampling_vh(v, num_steps=num_steps - 1)
        samples = [xx[0] for xx in samples]  # extract v
        

        # use conditional mean as the last sample
        hz = torch.bernoulli(self.prob_hz_given_v(samples[-1], var))
        mu = self.prob_v_given_h(hz)
        v_list = (
            [(0, v_init)]
            + [
                (ii + 1, samples[ii].view(v_shape).detach())
                for ii in range(num_steps - 1)
                if (ii + 1) % save_gap == 0
            ]
            + [(num_steps, mu.view(v_shape).detach())]
        )

        return v_list

    @torch.no_grad()
    def positive_grad(self, v):
        hz = torch.bernoulli(self.prob_hz_given_v(v, self.get_var()))
        hx = torch.bernoulli(self.prob_hx_given_v(v, self.get_var()))
        grad = self.energy_grad_param(v, hz, hx)
        return grad

    @torch.no_grad()
    def negative_grad(self, v):
        
        # Use only Gibbs
        samples = self.Gibbs_sampling_vh(
            v, num_steps=self.CD_step, burn_in=self.CD_burnin
        )
        v_neg = torch.cat([xx[0] for xx in samples], dim=0)
        hz_neg = torch.cat([xx[1] for xx in samples], dim=0)
        hx_neg = torch.cat([xx[2] for xx in samples], dim=0)
        grad = self.energy_grad_param(v_neg, hz_neg, hx_neg)
        
        return grad

    @torch.no_grad()
    def CD_grad(self, v):
        v = v.view(v.shape[0], -1)
        # postive gradient
        grad_pos = self.positive_grad(v)

        # negative gradient
        v_neg = torch.randn_like(v)
        grad_neg = self.negative_grad(v_neg)

        # compute update
        for name, param in self.named_parameters():
            param.grad = grad_pos[name] - grad_neg[name]
