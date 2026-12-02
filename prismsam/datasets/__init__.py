"""
Dataset dispatch on the config field `data`: 'och' or 'ovis-{category}'
(e.g. 'ovis-dog'). Every driver (train, PR eval, sanity) goes through these two
functions so that dataset-specific code stays in och.py / ovis.py.
"""

from .. import paths


def train_dataset(data, fewshot_path, num_shots, num_prompts, augment, device):
    from . import och, ovis
    if data == "och":
        return och.OCHumanPromptDataset(ochuman_root=paths.get("ochuman_root"),
                                        fewshot_path=fewshot_path, num_shots=num_shots,
                                        num_prompts=num_prompts, augment=augment, device=device)
    if ovis.is_ovis(data):
        ovis.category_of(data)                      # validates the name
        return ovis.OVISPromptDataset(ovis_root=paths.get("ovis_root"), fewshot_path=fewshot_path,
                                      num_shots=num_shots, num_prompts=num_prompts,
                                      augment=augment, device=device)
    raise NotImplementedError(f"data={data!r}")


class TestAdapter:
    """records + image path + GT mask + shared instance_id for one evaluation dataset."""

    def __init__(self, data):
        from . import och, ovis
        self.data = data
        if data == "och":
            root = paths.get("ochuman_root")
            index = och.OchumanIndex.from_root(root)
            self.dataset, self.category = och.DATASET, och.CATEGORY
            self.image_path = lambda rec: och.image_path(root, rec)
            self.gt_mask = och.gt_mask
            self.instance_id = index.instance_id
        elif ovis.is_ovis(data):
            cat = ovis.category_of(data)
            index = ovis.OvisTestIndex(paths.get("ovis_root"), cat)
            self.dataset, self.category = data, cat
            self.image_path = index.image_path
            self.gt_mask = index.gt_mask
            self.instance_id = index.instance_id
        else:
            raise NotImplementedError(f"data={data!r}")

    @staticmethod
    def load_records(path):
        import json
        with open(path, encoding="utf-8") as f:
            return json.load(f)
