from ..diffusion.fid import FID


class VAEFID(FID):
    """Frechet Inception Distance for images sampled from a VAE prior."""

    compute_on_validation = True

    def update_for_evaluation(self, model, task, outputs, batch):
        remaining = self.num_samples - self._num_samples_seen
        if remaining <= 0:
            return

        if isinstance(batch, (tuple, list)):
            images, labels = batch
            sampling_kwargs = {"class_labels": labels[:remaining]}
        else:
            images = batch
            sampling_kwargs = {}

        real = images[:remaining]
        generated = model.sample(real.shape[0], **sampling_kwargs)
        self.update(generated, real)
