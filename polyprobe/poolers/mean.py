# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

import torch
from torch import Tensor

from .pooler import Pooler

logger = logging.getLogger(__name__)


class MeanPooler(Pooler):
    """Returns the mean logit from each list of probe results generated at
    different heads during processing of the same index tuple.
    """

    def reduce_impl(self, logits: Tensor, num_head_results: int) -> Tensor:
        return logits[:num_head_results, :].mean(dim=0)

    def reduce_all_prefixes_impl(
        self,
        logits: Tensor,
    ) -> Tensor:
        divisors = torch.arange(
            1,
            logits.shape[0] + 1,
            device=logits.device,
            dtype=logits.dtype,
        )

        return logits.cumsum(dim=0) / divisors[:, None]
