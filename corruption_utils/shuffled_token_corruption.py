from random import Random

import torch

from corruption_utils.base_corruption_method import CorruptionMethod, CorruptionOutput


class ShuffledTokenCorruption(CorruptionMethod):
    def __init__(
        self,
        corruption_methods_epoch_dict: dict[CorruptionMethod, int],
        seed: int,
    ) -> None:
        self.epoch_schedule = [
            method
            for method, count in corruption_methods_epoch_dict.items()
            for _ in range(count)
        ]
        Random(seed).shuffle(self.epoch_schedule)
        self.current_epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def current_method(self) -> CorruptionMethod:
        return self.epoch_schedule[self.current_epoch]

    def method_names(self) -> list[str]:
        return ["shuffled"]

    def __str__(self) -> str:
        return str(self.current_method())

    def __call__(
        self,
        clean_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> CorruptionOutput:
        return self.current_method()(
            clean_ids=clean_ids,
            attention_mask=attention_mask,
            timesteps=timesteps,
        )
