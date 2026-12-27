"""Eight-step ZipVoice sampling without a CUDA-to-CPU barrier per guidance decision."""

import torch


class VoiceSampler:
    def __init__(self, solver, device):
        from zipvoice.models.modules.solver import get_time_steps

        self.solver = solver
        self.fallback = solver.sample
        schedule = get_time_steps(num_step=8, t_shift=0.5, device=device)
        self.times = schedule
        self.deltas = schedule.diff()
        self.late = [v > 0.5 for v in schedule[:-1].tolist()]
        self.voice = 1.0
        self.text = 2.0

    def __call__(
        self,
        x,
        text_condition,
        speech_condition,
        padding_mask,
        num_step,
        guidance_scale,
        t_shift,
        **kwargs,
    ):
        if num_step != 8 or guidance_scale != 1.0 or t_shift != 0.5 or kwargs:
            return self.fallback(
                x,
                text_condition,
                speech_condition,
                padding_mask,
                num_step=num_step,
                guidance_scale=guidance_scale,
                t_shift=t_shift,
                **kwargs,
            )
        mask = torch.cat([padding_mask, padding_mask])
        text = torch.cat([torch.zeros_like(text_condition), text_condition])
        shared = torch.cat([speech_condition, speech_condition])
        conditioned = torch.cat([torch.zeros_like(speech_condition), speech_condition])
        for i, late in enumerate(self.late):
            negative, positive = self.solver.model.model_func(
                t=self.times[i],
                xt=torch.cat([x, x]),
                text_condition=text,
                speech_condition=conditioned if late else shared,
                padding_mask=mask,
            ).chunk(2)
            scale = self.voice if late else self.text
            velocity = (1 + scale) * positive - scale * negative
            x = x + velocity * self.deltas[i]
        return x
