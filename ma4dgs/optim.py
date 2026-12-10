"""Adam, das Elemente mit Gradient genau 0 nicht verändert (Ansatz B, Baustein 3).

Herkunft der Idee und Semantik: 4DGS-Rekonstruktion von 4DAnyone
(ant-research/4DAnyone, Apache-2.0, Commit 9a3b3ca), `fdanyone/reconstruction/optimizer.py`,
Zeilen 24–48 (Python-Variante), und `fdanyone/reconstruction/cuda/adam.cuh`. Dieser
CUDA-Kernel ist laut `docs/THIRD_PARTY_NOTICES.md` dort angepasst aus EasyVolcap
(`easyvolcap/utils/src/fused_adam.cu`, Commit 9e5ef5e, MIT, 3D Vision Group, Zhejiang
University).

Eigene Umsetzung in PyTorch, kein Code kopiert. Unterschied zu torch.optim.Adam: Ist der
Gradient eines Elements genau 0, bleiben Wert, erstes und zweites Moment unverändert.
Gaußsche, die in einem Schritt zeitlich ausgeblendet (σ(t) unter der Culling-Schwelle) oder
nicht im Bild sind, werden also nicht von alten Momenten weitergeschoben. Das normale
Adam bewegt sie weiter (Ansaetze_schnelle_Bewegung.md, Abschnitt 1, Punkt 2).

Wie bei 4DAnyone zählt die Biaskorrektur alle Schritte des Parameters, auch die ohne
Gradient. β = (0,9, 0,999) und ε = 1e-15 wie dort und wie im eigenen Trainer. Die
Zustandsnamen sind die von torch.optim.Adam (`exp_avg`, `exp_avg_sq`), damit
`gsplat.strategy.ops._update_param_with_optimizer` die Momente bei der Relokation
zurücksetzen kann (ma4dgs/relocation.py).
"""

import math

import torch


class ZeroGradFrozenAdam(torch.optim.Optimizer):
    def __init__(self, params, lr: float, betas=(0.9, 0.999), eps: float = 1e-15):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("ZeroGradFrozenAdam unterstützt keine closure")
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                grad, m, v = p.grad, state["exp_avg"], state["exp_avg_sq"]
                active = grad != 0
                m.copy_(torch.where(active, m * beta1 + grad * (1 - beta1), m))
                v.copy_(torch.where(active, v * beta2 + grad.square() * (1 - beta2), v))
                bc1 = 1 - beta1 ** state["step"]
                bc2 = math.sqrt(1 - beta2 ** state["step"])
                update = m / (v.sqrt() / bc2 + group["eps"]) * (group["lr"] / bc1)
                p.sub_(torch.where(active, update, torch.zeros_like(update)))
