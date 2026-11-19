from .vision_datamodule import VisionDataModule

class ImageDataModule(VisionDataModule):

    def __init__(self, root, target_type="label", **kwargs):
        super().__init__(target_type=target_type, **kwargs)
        self.root = root

    def create_dataset(self):
        """Build the image-folder dataset stored under ``root``.

        Returns:
            torchvision.datasets.ImageFolder: Dataset produced by ``DatasetBuilder``.
        """
        from ...datasets import DatasetBuilder

        return DatasetBuilder.build({
            "type": "image",
            "root": self.root,
        })