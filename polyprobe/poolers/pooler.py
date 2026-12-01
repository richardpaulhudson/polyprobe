# SPDX-FileCopyrightText: 2026 Richard Paul Hudson
#
# SPDX-License-Identifier: Apache-2.0

import logging
from abc import ABC, abstractmethod

import torch
from torch import Tensor

logger = logging.getLogger(__name__)


class Pooler(ABC):
    """A pooler combines the logits from probes at one or more heads. The *PassthroughPooler*
    implementation returns the first head when a single head is requested.
    """

    def get_max_num_head_results(self) -> int | None:
        """
        If an implementation is not able to pool all numbers of head results, it should
        override this method and return the maximum number.
        """
        return None

    def _validate_logits(self, logits: Tensor) -> None:
        logits_dim = len(logits.shape)
        if logits_dim != 2:
            raise ValueError(
                f"Poolers expect a 2D logit tensor, but the input was {logits_dim}D."
            )

    def reduce(self, logits: Tensor, num_head_results: int) -> Tensor:
        self._validate_logits(logits)
        max_num_head_results = self.get_max_num_head_results()
        if max_num_head_results is not None and max_num_head_results < num_head_results:
            raise ValueError(
                f"num_head_results=={num_head_results}, but the pooler {type(self).__name__} "
                f"can pool a maximum of {max_num_head_results} head results."
            )
        if num_head_results > logits.shape[0]:
            raise ValueError(
                f"num_head_results=={num_head_results}, but there are only {logits.shape[0]} "
                "head results to pool."
            )
        elif num_head_results < 1:
            raise ValueError(
                f"num_head_results=={num_head_results}, but must be a positive integer."
            )

        return self.reduce_impl(logits, num_head_results)

    @abstractmethod
    def reduce_impl(self, logits: Tensor, num_head_results: int) -> Tensor:
        """Reduce the first num_head_results rows of logits to one value per candidate."""

    def reduce_all_prefixes(self, logits: Tensor) -> Tensor:
        self._validate_logits(logits)
        return self.reduce_all_prefixes_impl(logits)

    def reduce_all_prefixes_impl(self, logits: Tensor) -> Tensor:
        """
        Pool logits over every non-empty prefix of heads.

        For an input whose first dimension indexes heads, returns the pooled
        logits obtained from the first head, the first two heads, and so on up
        to all heads. The first dimension of the returned tensor therefore
        indexes the number of heads pooled.

        Subclasses may override this method with a more efficient implementation.
        The default implementation calls *reduce()* repeatedly.

        Args:
            logits: Per-head logits, with heads along the first dimension.

        Returns:
            A tensor whose first dimension has size ``logits.shape[0]``, where
            element ``i`` contains the result of pooling the first ``i + 1`` heads.
        """
        max_num_head_results = self.get_max_num_head_results()
        if max_num_head_results:
            logits = logits[:max_num_head_results, :]
        return torch.stack(
            [
                self.reduce(logits, num_head_results)
                for num_head_results in range(1, logits.shape[0] + 1)
            ]
        )
