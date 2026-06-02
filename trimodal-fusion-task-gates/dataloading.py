import os
import io
import argparse
import zipfile
import pandas as pd

import torch
from tqdm import tqdm
from torch.utils.data import Dataset

from collections import defaultdict




class MultimodalCoreBTDataset(Dataset):
    def __init__(
        self,
        reports_csv,
        zip_path_mri,
        zip_path_histo,
        report_key='redacted_report',
        z_score=False,
        processor_mri=None,
        processor_histo=None,
    ):

        self.z_score = z_score

        if isinstance(reports_csv, str):
            reports_csv = [reports_csv]

        if isinstance(zip_path_mri, str):
            zip_path_mri = [zip_path_mri]

        if isinstance(zip_path_histo, str):
            zip_path_histo = [zip_path_histo]

        self.df = pd.concat(
            [
                pd.read_csv(csv_path, dtype={"subject_id": str})
                for csv_path in reports_csv
            ],
            ignore_index=True
        )

        self.df = self.df.drop_duplicates(subset="subject_id")

        self.mri_keys = self.df["subject_id"].astype(str).tolist()
        self.histo_keys = self.df["subject_id"].astype(str).tolist()
        self.report_keys = self.df["subject_id"].astype(str).tolist()

        # mri
        self.embeds_mri = {}

        for zp in zip_path_mri:

            embeds = processor_mri.load_embeddings_from_zip(zp)

            overlap = (
                set(self.embeds_mri.keys()) &
                set(embeds.keys())
            )

            if overlap:
                print(f"Warning MRI overlap: {len(overlap)}")

            self.embeds_mri.update(embeds)

        # histopathology
        self.embeds_histo = {}

        for zp in zip_path_histo:

            embeds = processor_histo.load_embeddings_from_zip(zp)

            overlap = (
                set(self.embeds_histo.keys()) &
                set(embeds.keys())
            )

            if overlap:
                print(f"Warning Histo overlap: {len(overlap)}")

            self.embeds_histo.update(embeds)

        # text
        self.reports = (
            self.df
            .set_index("subject_id")["redacted_report"]
            .to_dict()
        )
                

        self.mri_dim = next(iter(self.embeds_mri.values())).shape
        self.histo_dim = next(iter(self.embeds_histo.values())).shape

        self.subject_to_idx = {
            str(subject_id): idx
            for idx, subject_id in enumerate(self.df["subject_id"].astype(str))
        }


    def __len__(self):
        return len(self.mri_keys)

    def __getitem__(self, idx):

        mri_key = str(self.mri_keys[idx])
        histo_key = str(self.histo_keys[idx])
        report_key = str(self.report_keys[idx])

        # MRI
        if mri_key in self.embeds_mri:
            embed_mri = self.embeds_mri[mri_key].float()
            mri_mask = 1.0
        else:
            embed_mri = torch.zeros(self.mri_dim)
            mri_mask = 0.0

        # Histo
        if histo_key in self.embeds_histo:
            embed_histo = self.embeds_histo[histo_key].float()
            histo_mask = 1.0
        else:
            embed_histo = torch.zeros(self.histo_dim)
            histo_mask = 0.0

        if self.z_score:
            if mri_mask:
                embed_mri = (embed_mri - embed_mri.mean()) / (embed_mri.std() + 1e-8)
            if histo_mask:
                embed_histo = (embed_histo - embed_histo.mean()) / (embed_histo.std() + 1e-8)

        mask = torch.tensor([mri_mask, histo_mask], dtype=torch.float32)

        report = self.reports[report_key]

        return {
            "subject_id": mri_key,
            "embed_mri": embed_mri,
            "embed_histo": embed_histo,
            "mask": torch.tensor([mri_mask, histo_mask], dtype=torch.float32),
            "mri_mask": bool(mri_mask),
            "histo_mask": bool(histo_mask),
            "report": report,
        }

    def get_subject_data(self, subject_id):
        subject_id = str(subject_id)

        if subject_id not in self.subject_to_idx:
            raise KeyError(f"Subject '{subject_id}' not found")

        return self[self.subject_to_idx[subject_id]]


class ProcessorMRI:

    def __init__(self, pooling: str = 'mean'):
        """
        pooling:
            None   -> keep original tensor
            "mean" -> mean pool over tokens
            "max"  -> max pool over tokens
            "cls"  -> take first token
        """
        self.pooling = pooling

    def get_sample_name(self, path):
        return os.path.basename(path).replace('.pt', '')

    def pool_tensor(self, tensor: torch.Tensor):
        """
        Handles:
            [N_tokens, D]
            [D] (already pooled)
        """

        # Already pooled
        if tensor.dim() == 1:
            return tensor

        if tensor.dim() != 2:
            raise ValueError(f"Unexpected tensor shape: {tensor.shape}")

        if self.pooling is None:
            return tensor

        if self.pooling == "mean":
            return tensor.mean(dim=0)

        if self.pooling == "max":
            return tensor.max(dim=0).values

        if self.pooling == "cls":
            return tensor[0]

        raise ValueError(f"Unknown pooling method: {self.pooling}")

    def load_embeddings_from_zip(self, zip_path):

        loaded_tensors = {}

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:

            file_list = zip_ref.infolist()
            print(f"Found {len(file_list)} files in zip")

            for file_info in tqdm(file_list):
                if not file_info.filename.endswith('.pt'):
                    continue

                file_bytes = zip_ref.read(file_info.filename)
                byte_stream = io.BytesIO(file_bytes)

                tensor = torch.load(byte_stream, map_location="cpu")

                tensor = self.pool_tensor(tensor)

                sample_name = self.get_sample_name(file_info.filename).split('-mri_embedding')[0]

                loaded_tensors[sample_name] = tensor
        print(f"Loaded {len(loaded_tensors)} embeddings")
        print(f"Embeddings shape: {tensor.size()}") ###########
        return loaded_tensors



class ProcessorHistopathology:

    def __init__(self, aggregation="mean"):
        assert aggregation in ["mean", "median"]
        self.aggregation = aggregation

    def load_embeddings_from_zip(self, zip_path, split=None):
        study_to_tensors = defaultdict(list)

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            for file_info in tqdm(zip_ref.infolist()):
                if not file_info.filename.endswith('.pt'):
                    continue

                # load tensor
                file_bytes = zip_ref.read(file_info.filename)
                tensor = torch.load(io.BytesIO(file_bytes))['last_layer_embed']

                # C013_A1.5_HE.pt -> C013
                sample_name = os.path.basename(file_info.filename).replace('.pt', '')
                study_code = sample_name.split('-WSI')[0]

                study_to_tensors[study_code].append(tensor)

        # aggregate per study
        aggregated = {}
        for study_code, tensors in tqdm(study_to_tensors.items(), colour='red', total=len(study_to_tensors.items()
        )):
            aggregated[study_code] = {}
            stacked = torch.stack(tensors, dim=0)

            if self.aggregation == "mean":
                # aggregated[study_code]['last_layer_embed'] = stacked.mean(dim=0)
                aggregated[study_code] = stacked.mean(dim=0)
            else:
                # aggregated[study_code]['last_layer_embed'] = stacked.median(dim=0).values
                aggregated[study_code] = stacked.median(dim=0).values

        return aggregated


if __name__ == '__main__':

    reports_csv_path='/gscratch/kurtlab/CoreBT/experiments_mediqa/runs_ablations/test_reports.csv'
    processor_mri, processor_histo = ProcessorMRI(), ProcessorHistopathology()

    ds = MultimodalCoreBTDataset(
            reports_csv=reports_csv_path,
            zip_path_mri='/gscratch/scrubbed/juampablo/corebt_dataset/MRI_Embeddings_test.zip',
            zip_path_histo='/gscratch/scrubbed/juampablo/corebt_dataset/Pathology_Embeddings_test.zip',
            report_key='redacted_report',
            processor_mri=processor_mri,
            processor_histo=processor_histo,
        )

    sample = ds.get_subject_data("CoReBT-0001")

    for k, v in sample.items():
        if hasattr(v, "shape"):
            print(f"{k}: shape={tuple(v.shape)}, dtype={getattr(v, 'dtype', None)}")
        else:
            print(f"{k}: type={type(v).__name__}, value={v}")