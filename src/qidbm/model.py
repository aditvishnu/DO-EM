from copy import deepcopy

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Independent
import math

from .utils import float2bit, bit2float


class DBM(nn.Module):
    def __init__(self, size, nc, nh=None, bits=8, L=2):
        super().__init__()
        total_bit = nc * bits

        nv = nc * bits * size**2
        if nh is None:
            nh = nv
        self.weight = nn.ParameterList([nn.Parameter(torch.Tensor(nh, nv))])
        self.weight.extend([nn.Parameter(torch.Tensor(nh, nh)) for _ in range(L - 1)])
        self.bias = nn.ParameterList([nn.Parameter(torch.Tensor(nv))])
        self.bias.extend([nn.Parameter(torch.Tensor(nh)) for _ in range(L)])
        self.gamma = nn.ParameterList(
            [nn.Parameter(torch.Tensor(nh)) for _ in range(math.ceil(L / 2))]
        )

        self.nv = nv
        self.nh = nh
        self.size = size
        self.nc = nc
        self.bits = bits
        self.L = L
        self.Lq = math.ceil(L / 2)
        self.reset_parameters()

    def reset_parameters(self):
        for w in self.weight:
            nn.init.orthogonal_(w)

        for b in self.bias:
            nn.init.zeros_(b)

        for g in self.gamma:
            nn.init.zeros_(g)

    def forward(self, v):
        N = v.size(0)
        device = v.device

        # Positive phase
        v = float2bit(v, self.bits).flatten(1).float()

        if self.L == 1:
            if self.marginal:
                energy_pos = self.marginal_energy(v, None, True)
            else:
                v, h = self.gibbs_step(v, None, True, torch.ones(N, device=device))
                energy_pos = self.energy(v, h)
        else:
            hz = []
            hx = []
            for _ in range(self.L):
                h_i = torch.empty(N, self.nh, device=device).bernoulli_()
                hz.append(h_i)
            for _ in range(self.Lq):
                h_i = torch.empty(N, self.nh, device=device).bernoulli_()
                hx.append(h_i)
            v, hz, hx = self.local_search(v, hz, hx, True)
            # print('local',hx)
            v, hz, hx = self.gibbs_step(v, hz, hx, True)
            # print('gibbs',hx)
            energy_pos, v, hz, hx = self.coupling(v, hz, hx, True)
        # Negative phase

        v = torch.empty_like(v).bernoulli_()

        hz = []
        hx = []
        for _ in range(self.L):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hz.append(h_i)
        for _ in range(self.Lq):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hx.append(h_i)

        v, hz, hx = self.local_search(v, hz, hx)
        # print('local',hx)
        v, hz, hx = self.gibbs_step(v, hz, hx)
        # print('gibbs',hx)

        energy_neg, v, hz, hx = self.coupling(v, hz, hx)

        loss = energy_pos - energy_neg

        return loss

    @torch.no_grad()
    def local_search(self, v, hz, hx, fix_v=False):
        N = v.size(0)
        device = v.device

        rand_u = torch.rand(N, device=device)
        _v, _hz, _hx = deepcopy((v, hz, hx))
        v, hz, hx = self.gibbs_step(v, hz, hx, fix_v, rand_u=rand_u, T=0)

        converged = (
            torch.ones(N, dtype=torch.bool, device=device)
            if fix_v
            else torch.all(v == _v, 1)
        )
        for i in range(self.L):
            converged = converged.logical_and(torch.all(hz[i] == _hz[i], 1))
        for i in range(self.Lq):
            converged = converged.logical_and(torch.all(hx[i] == _hx[i], 1))

        while not converged.all():
            not_converged = converged.logical_not()
            _v = v[not_converged]
            _hz = [hz[i][not_converged] for i in range(self.L)]
            _hx = [hx[i][not_converged] for i in range(self.Lq)]
            M = _v.size(0)

            v_, hz_, hx_ = self.gibbs_step(
                _v, _hz, _hx, fix_v, rand_u=rand_u[not_converged], T=0
            )

            if fix_v:
                converged_ = torch.ones(M, dtype=torch.bool, device=device)
            else:
                converged_ = torch.all(v_ == _v, 1)
                v[not_converged] = v_

            for i in range(self.L):
                converged_ = converged_.logical_and(torch.all(hz_[i] == _hz[i], 1))
                hz[i][not_converged] = hz_[i]
            for i in range(self.Lq):
                converged_ = converged_.logical_and(torch.all(hx_[i] == _hx[i], 1))
                hx[i][not_converged] = hx_[i]

            converged[not_converged] = converged_

        return v, hz, hx

    def coupling(self, v, hz, hx, fix_v=False):
        N = v.size(0)
        device = v.device
        _v, _hz, _hx = deepcopy((v, hz, hx))

        v, hz, hx = self.mh_step(v, hz, hx, fix_v)
        energy = self.energy(v, hz, hx)

        converged = (
            torch.ones(N, dtype=torch.bool, device=device)
            if fix_v
            else torch.all(v == _v, 1)
        )
        for i in range(self.L):
            converged = converged.logical_and(torch.all(hz[i] == _hz[i], 1))
        for i in range(self.Lq):
            converged = converged.logical_and(torch.all(hx[i] == _hx[i], 1))

        while not converged.all():
            not_converged = converged.logical_not()
            _v = v[not_converged]
            _hz = [hz[i][not_converged] for i in range(self.L)]
            _hx = [hx[i][not_converged] for i in range(self.Lq)]
            M = _v.size(0)

            rand_v = None if fix_v else torch.rand_like(_v)
            rand_hz = [torch.rand_like(_hz[i]) for i in range(self.L)]
            rand_hx = [torch.rand_like(_hx[i]) for i in range(self.Lq)]
            rand_u = torch.rand(M, device=device)

            v_, hz_, hx_ = self.mh_step(
                _v, _hz, _hx, fix_v, rand_v, rand_hz, rand_hx, rand_u
            )
            energy[not_converged] += self.energy(v_, hz_, hx_) - self.energy(
                _v, _hz, _hx
            )

            if fix_v:
                converged_ = torch.ones(M, dtype=torch.bool, device=device)
            else:
                converged_ = torch.all(v_ == _v, 1)
                v[not_converged] = v_

            for i in range(self.L):
                converged_ = converged_.logical_and(torch.all(hz_[i] == _hz[i], 1))
                hz[i][not_converged] = hz_[i]
            for i in range(self.Lq):
                converged_ = converged_.logical_and(torch.all(hx_[i] == _hx[i], 1))
                hx[i][not_converged] = hx_[i]

            converged[not_converged] = converged_

        return energy, v, hz, hx

    def energy(self, v, hz, hx):
        # print(v.device,self.bias[0].device)
        energy = -torch.sum(v * self.bias[0].unsqueeze(0), 1)
        # print(hx[0].device,self.gamma[0].device)
        for i in range(self.Lq):
            energy -= torch.sum(hx[i] * self.gamma[i].unsqueeze(0), 1)
        for i in range(self.L):
            logits = F.linear(
                v if i == 0 else hz[i - 1], self.weight[i], self.bias[i + 1]
            )

            energy -= torch.sum(hz[i] * logits, 1)

        return energy

    @torch.no_grad()
    def gibbs_step(
        self,
        v,
        hz,
        hx,
        fix_v=False,
        rand_v=None,
        rand_hz=None,
        rand_hx=None,
        rand_u=None,
        rand_z=None,
        T=1,
    ):
        N = v.size(0)
        # print(T)
        device = v.device

        v_, hz_, hx_ = deepcopy((v, hz, hx))
        g = deepcopy(self.gamma)
        for i in range(len(g)):
            g[i] = g[i].to(device)

        if rand_u is None:
            rand_u = torch.rand(N, device=device)

        even = rand_u < 0.5
        odd = even.logical_not()

        if even.sum() > 0:
            if not fix_v:
                logits = F.linear(hz_[0][even], self.weight[0].t(), self.bias[0])

                if T == 0:
                    v_[even] = (logits >= 0).float()
                else:
                    logits /= T

                    if rand_v is None:
                        v_[even] = Independent(Bernoulli(logits=logits), 1).sample()
                    else:
                        v_[even] = (rand_v[even] < logits.sigmoid()).float()

            for i in range(1, len(hz), 2):
                logits = F.linear(hz_[i - 1][even], self.weight[i], self.bias[i + 1])
                if i + 1 < len(hz):
                    logits += F.linear(hz_[i + 1][even], self.weight[i + 1].t(), None)

                if T == 0:
                    hz_[i][even] = (logits >= 0).float()
                else:
                    logits /= T

                    if rand_hz is None:
                        hz_[i][even] = Independent(Bernoulli(logits=logits), 1).sample()
                    else:
                        hz_[i][even] = (rand_hz[i][even] < logits.sigmoid()).float()

            for i in range(0, len(hz), 2):
                logits = F.linear(
                    v_[even] if i == 0 else hz_[i - 1][even],
                    self.weight[i],
                    self.bias[i + 1],
                )
                if i + 1 < len(hz):
                    logits += F.linear(hz_[i + 1][even], self.weight[i + 1].t(), None)
                D = (logits**2 + g[i // 2] ** 2).sqrt()

                if T == 0:
                    hz_[i][even] = (logits >= 0).float()
                    hx_[i // 2][even] = (g[i // 2] >= 0).float()
                else:
                    logits /= T
                    D = (logits**2 + (g[i // 2] / T) ** 2).sqrt()

                    if rand_hz is None:
                        # print(torch.norm(D),torch.norm(logits),torch.norm(g[i//2]),torch.norm(self.bias[0]))
                        probs = (0.5 * ((logits / D) * (D.tanh()) + 1)).clamp(0, 1)
                        # print(torch.isnan(probs).any())
                        hz_[i][even] = Independent(Bernoulli(probs=probs), 1).sample()
                        probs = (0.5 * ((g[i // 2] / (T * D)) * (D.tanh()) + 1)).clamp(
                            0, 1
                        )
                        # print(torch.isnan(probs).any())
                        hx_[i // 2][even] = Independent(
                            Bernoulli(probs=probs), 1
                        ).sample()
                    else:
                        hz_[i][even] = (
                            rand_hz[i][even] < 0.5 * (((logits / D) * (D.tanh())) + 1)
                        ).float()
                        hx_[i // 2][even] = (
                            rand_hx[i][even]
                            < 0.5 * (((g[i // 2] / (T * D)) * (D.tanh())) + 1)
                        ).float()

        if odd.sum() > 0:
            for i in range(0, len(hz), 2):
                logits = F.linear(
                    v_[odd] if i == 0 else hz_[i - 1][odd],
                    self.weight[i],
                    self.bias[i + 1],
                )
                if i + 1 < len(hz):
                    logits += F.linear(hz_[i + 1][odd], self.weight[i + 1].t(), None)
                D = (logits**2 + g[i // 2] ** 2).sqrt()

                if T == 0:
                    hz_[i][odd] = (logits >= 0).float()
                    hx_[i // 2][odd] = (g[i // 2] >= 0).float()
                else:
                    logits /= T
                    D = (logits**2 + (g[i // 2] / T) ** 2).sqrt()

                    if rand_hz is None:
                        probs = (0.5 * ((logits / D) * (D.tanh()) + 1)).clamp(0, 1)
                        hz_[i][odd] = Independent(Bernoulli(probs=probs), 1).sample()
                        probs = (0.5 * ((g[i // 2] / (T * D)) * (D.tanh()) + 1)).clamp(
                            0, 1
                        )
                        hx_[i // 2][odd] = Independent(
                            Bernoulli(probs=probs), 1
                        ).sample()
                        # hz_[i][odd] = 2*(Independent(Bernoulli(probs=(0.5*(((logits/D)*(D.tanh()))+1)).clamp(0,1)), 1).sample())-1
                        # hx_[i//2][odd] = 2*(Independent(Bernoulli(probs=(0.5*(((g[i//2]/(T*D))*(D.tanh()))+1).clamp(0,1))), 1).sample())-1
                    else:
                        hz_[i][odd] = (
                            rand_hz[i][odd] < 0.5 * (((logits / D) * (D.tanh())) + 1)
                        ).float()
                        hx_[i // 2][odd] = (
                            rand_hx[i][odd]
                            < 0.5 * (((g[i // 2] / (T * D)) * (D.tanh())) + 1)
                        ).float()

            if not fix_v:
                logits = F.linear(hz_[0][odd], self.weight[0].t(), self.bias[0])

                if T == 0:
                    v_[odd] = (logits >= 0).float()
                else:
                    logits /= T

                    if rand_v is None:
                        v_[odd] = Independent(Bernoulli(logits=logits), 1).sample()
                    else:
                        v_[odd] = (rand_v[odd] < logits.sigmoid()).float()

            for i in range(1, len(hz), 2):
                logits = F.linear(hz_[i - 1][odd], self.weight[i], self.bias[i + 1])
                if i + 1 < len(hz):
                    logits += F.linear(hz_[i + 1][odd], self.weight[i + 1].t(), None)

                if T == 0:
                    hz_[i][odd] = (logits >= 0).float()
                else:
                    logits /= T

                    if rand_hz is None:
                        hz_[i][odd] = Independent(Bernoulli(logits=logits), 1).sample()
                    else:
                        hz_[i][odd] = (rand_hz[i][odd] < logits.sigmoid()).float()

        return v_, hz_, hx_

    @torch.no_grad()
    def mh_step(
        self,
        v,
        hz,
        hx,
        fix_v=False,
        rand_v=None,
        rand_hz=None,
        rand_hx=None,
        rand_u=None,
    ):
        N = v.size(0)
        device = v.device

        if fix_v:
            v_ = v
        else:
            if rand_v is None:
                v_ = torch.empty_like(v).bernoulli_()
            else:
                v_ = (rand_v < 0.5).float()

        if rand_hz is None:
            hz_ = [torch.empty_like(hz[i]).bernoulli_() for i in range(self.L)]
        else:
            hz_ = [(rand_hz[i] < 0.5).float() for i in range(self.L)]

        if rand_hx is None:
            hx_ = [torch.empty_like(hx[i]).bernoulli_() for i in range(self.Lq)]
        else:
            hx_ = [(rand_hx[i] < 0.5).float() for i in range(self.Lq)]

        log_ratio = self.energy(v, hz, hx) - self.energy(v_, hz_, hx_)

        if rand_u is None:
            accepted = log_ratio.exp().clamp(0, 1).bernoulli().bool()
        else:
            accepted = rand_u < log_ratio.exp()

        if not fix_v:
            v = torch.where(accepted.unsqueeze(1), v_, v)
        hz = [torch.where(accepted.unsqueeze(1), hz_[i], hz[i]) for i in range(self.L)]
        hx = [torch.where(accepted.unsqueeze(1), hx_[i], hx[i]) for i in range(self.Lq)]

        return v, hz, hx

    @torch.no_grad()
    def sample(self, N):
        device = next(self.parameters()).device

        v = torch.empty(N, self.nv, device=device).bernoulli_()
        hz = []
        hx = []
        # h = [torch.empty(N, self.nh,
        #                 device=device).bernoulli_() for _ in range(self.L)]
        for _ in range(self.L):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hz.append(h_i)
        for _ in range(self.Lq):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hx.append(h_i)
        v_mode, hz_mode, hx_mode = self.local_search(v, hz, hx)
        v_rand, hz_rand, hx_rand = self.gibbs_step(v_mode, hz_mode, hx_mode)

        v_mode = v_mode.unflatten(1, (self.nc, self.size, self.size, self.bits))
        v_mode = bit2float(v_mode.bool(), self.bits)

        v_rand = v_rand.unflatten(1, (self.nc, self.size, self.size, self.bits))
        v_rand = bit2float(v_rand.bool(), self.bits)

        return v_mode, v_rand

    @torch.no_grad()
    def reconstruct(self, v):
        N = v.size(0)
        device = v.device

        v = float2bit(v, self.bits).flatten(1).float()
        hz = []
        hx = []
        # h = [torch.empty(N, self.nh,
        #                 device=device).bernoulli_() for _ in range(self.L)]
        for _ in range(self.L):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hz.append(h_i)
        for _ in range(self.Lq):
            h_i = torch.empty(N, self.nh, device=device).bernoulli_()
            hx.append(h_i)

        v, hz, hx = self.local_search(v, hz, hx, True)
        v_mode, hz_mode, hx_mode = self.gibbs_step(v, hz, hx, T=0)
        v_rand, hz_rand, hx_rand = self.gibbs_step(v_mode, hz_mode, hx_mode)

        v_mode = v_mode.unflatten(1, (self.nc, self.size, self.size, self.bits))
        v_mode = bit2float(v_mode.bool(), self.bits)

        v_rand = v_rand.unflatten(1, (self.nc, self.size, self.size, self.bits))
        v_rand = bit2float(v_rand.bool(), self.bits)

        return v_mode, v_rand
