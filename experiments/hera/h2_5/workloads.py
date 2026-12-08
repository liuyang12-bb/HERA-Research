"""H2.5 CIFAR-10 model definitions and deterministic data order."""

import argparse
from hashlib import md5, sha256
import json
from pathlib import Path
import tarfile


CIFAR_MEMBER = "cifar-10-batches-bin/data_batch_1.bin"
CIFAR_ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
CLASSES = 10
CIFAR_ROWS = 10000
RECORD_BYTES = 3073
TOKEN_VOCAB = 128
SEQUENCE_LENGTH = 32
SAMPLE_ORDER = "first sequential train records; seed controls parameter initialization"
SEMANTICS = "FP32; fixed batch normalization statistics with trainable affine; no dropout; mean CE and SGD accumulation"
OPTIMIZER = "SGD(lr=0.01,momentum=0.9,weight_decay=0.0001)"


def sha_file(path):
    digest = sha256()
    with path.open("rb") as source:
        while data := source.read(1024 * 1024):
            digest.update(data)
    return digest.hexdigest()


def prepare_cifar(archive, output, *, source=None):
    m = md5(usedforsecurity=False)
    with archive.open("rb") as stream:
        while block := stream.read(1024*1024):
            m.update(block)
    if m.hexdigest() != CIFAR_ARCHIVE_MD5:
        raise ValueError("CIFAR-10 archive did not match original distribution checksum")
    with tarfile.open(archive, "r:gz") as table:
        member = table.getmember(CIFAR_MEMBER)
        if not member.isfile() or member.size != CIFAR_ROWS*RECORD_BYTES:
            raise ValueError("Unexpected CIFAR train member type or size")
        with table.extractfile(member) as stream:
            content = stream.read()
    if len(content) != CIFAR_ROWS*RECORD_BYTES or max(content[::RECORD_BYTES]) >= CLASSES:
        raise ValueError("Invalid CIFAR-10 labels or length")
    output.mkdir(parents=True, exist_ok=True)
    (output/"train.bin").write_bytes(content)
    metadata = {"dataset": "CIFAR-10", "split": "train", "member": CIFAR_MEMBER, "rows": CIFAR_ROWS,
                "archive_md5": CIFAR_ARCHIVE_MD5, "archive_sha256": sha_file(archive),
                "content_sha256": sha256(content).hexdigest(), "source_url": source}
    (output/"dataset.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8",newline="\n")
    return metadata


def dataset_info(data, model):
    if model == "tiny_transformer":
        return {"dataset": "REPRODUCIBLE_SEQUENCE_INPUT", "rule": "cyclic affine indexed byte tokens v1",
                "split": "generated_train", "vocabulary": TOKEN_VOCAB, "tokens_per_sample": SEQUENCE_LENGTH}
    if not data:
        raise ValueError("--data must contain the verified CIFAR train member")
    metadata = json.loads((data/"dataset.json").read_text(encoding="utf-8"))
    if (metadata["archive_md5"] != CIFAR_ARCHIVE_MD5 or metadata["member"] != CIFAR_MEMBER or
            metadata["rows"] != CIFAR_ROWS or metadata["content_sha256"] != sha_file(data/"train.bin")):
        raise ValueError("CIFAR train member provenance or content mismatch")
    return {key: value for key,value in metadata.items() if key != "source_url"}


class Cifar:
    def __init__(self, directory, count):
        if count > CIFAR_ROWS:
            raise ValueError("Configured training exceeds the prepared CIFAR member")
        self.path = directory/"train.bin"
        self.count = count
        self._records = None

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        import numpy as np
        import torch
        if self._records is None:
            self._records = np.memmap(self.path, dtype=np.uint8, mode="r", shape=(CIFAR_ROWS, RECORD_BYTES))
        row = self._records[index]
        pixels = row[1:].reshape(3,32,32).astype(np.float32)
        pixels *= (1/127.5)
        pixels -= 1.0
        return torch.from_numpy(pixels), int(row[0])


class Sequences:
    def __init__(self, count):
        self.count = count

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        import torch
        stride = (index % 11) + 1
        token = (torch.arange(SEQUENCE_LENGTH+1, dtype=torch.int64) * stride + index*37) % TOKEN_VOCAB
        return token[:-1].clone(), token[1:].clone()


def build_model(name):
    import torch
    from torch import nn
    if name == "tiny_transformer":
        class TinyTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.token = nn.Embedding(TOKEN_VOCAB,64)
                self.positions = nn.Embedding(SEQUENCE_LENGTH,64)
                encoder = nn.TransformerEncoderLayer(64,4,128,dropout=0.0,batch_first=True,norm_first=True)
                self.encoder = nn.TransformerEncoder(encoder,2,enable_nested_tensor=False)
                self.head = nn.Linear(64,TOKEN_VOCAB)

            def forward(self, x):
                seq = x.shape[1]
                positions = torch.arange(seq,device=x.device)
                mask = torch.ones((seq,seq),device=x.device,dtype=torch.bool).triu(1)
                return self.head(self.encoder(self.token(x)+self.positions(positions),mask=mask))
        return TinyTransformer()

    from torchvision import models
    if name == "resnet18_cifar":
        model = models.resnet18(weights=None,num_classes=CLASSES)
        model.conv1 = nn.Conv2d(3,64,kernel_size=3,stride=1,padding=1,bias=False)
        model.maxpool = nn.Identity()
    elif name == "mobilenet_v2_cifar":
        model = models.mobilenet_v2(weights=None,num_classes=CLASSES,dropout=0.0)
        model.features[0][0].stride = (1,1)
    else:
        raise ValueError(f"Unsupported model {name}")
    model.train()
    # Per-microbatch statistics would change the objective under accumulation.
    for module in model.modules():
        if isinstance(module,nn.BatchNorm2d):
            module.eval()
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--source-url")
    args = parser.parse_args()
    print(json.dumps(prepare_cifar(args.archive,args.out,source=args.source_url),indent=2))


if __name__ == "__main__":
    main()
