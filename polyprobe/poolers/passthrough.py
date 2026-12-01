# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging

from torch import Tensor

from .pooler import Pooler

logger = logging.getLogger(__name__)


class PassthroughPooler(Pooler):
    """The pooler implementation that is used where pooling is not required."""

    def get_max_num_head_results(self) -> int:
        return 1

    def reduce_impl(self, logits: Tensor, num_head_results: int) -> Tensor:
        return logits[0]
