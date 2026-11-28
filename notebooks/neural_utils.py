import json
import re
import random
import numpy as np
import torch

from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(filename):
    with (DATA_DIR / filename).open(encoding="utf-8") as f:
        return json.load(f)


def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def encode_text(text, vocab):
    return [
        vocab.get(token, vocab["<UNK>"])
        for token in tokenize(text)
    ]


class FolktaleDataset(Dataset):
    def __init__(self, records, vocab, label_to_id):
        self.sequences = [
            torch.tensor(
                encode_text(entry["text"], vocab),
                dtype=torch.long
            )
            for entry in records
        ]

        self.labels = [
            label_to_id[entry["label"]]
            for entry in records
        ]

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, index):
        return self.sequences[index], self.labels[index]


def collate_batch(batch):
    sequences, labels = zip(*batch)

    lengths = torch.tensor(
        [len(sequence) for sequence in sequences],
        dtype=torch.long
    )

    padded = pad_sequence(
        sequences,
        batch_first=True,
        padding_value=0
    )

    labels = torch.tensor(labels, dtype=torch.long)

    return padded, labels, lengths


def prepare_condition(condition):
    config = load_json(f"neural/config_{condition}.json")

    filenames = {
        "full": "train_full.json",
        "truncated": "train_truncated_500.json"
    }

    train_records = load_json(filenames[condition])
    val_records = load_json("validation_full.json")

    train_dataset = FolktaleDataset(
        train_records,
        config["vocab"],
        config["label_to_id"]
    )

    val_dataset = FolktaleDataset(
        val_records,
        config["vocab"],
        config["label_to_id"]
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        collate_fn=collate_batch,
        generator=torch.Generator().manual_seed(config["seed"])
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        collate_fn=collate_batch
    )

    return config, train_loader, val_loader