# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

from torch import Tensor

from .pooler import Pooler

logger = logging.getLogger(__name__)


class MaxPooler(Pooler):
    """Returns the maximum logit from each list of probe results generated at
    different heads during processing of the same index tuple.
    """

    def reduce_impl(self, logits: Tensor, num_head_results: int) -> Tensor:
        return logits[:num_head_results, :].amax(dim=0)

    def reduce_all_prefixes_impl(self, logits: Tensor) -> Tensor:
        return logits.cummax(dim=0).values
