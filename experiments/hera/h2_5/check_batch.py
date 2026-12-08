"""CPU numerical check that microbatching preserves one fixed-BN optimizer update."""

import argparse
import copy
from pathlib import Path

from .collect import write_json
from .workloads import build_model


def check():
    import torch
    torch.set_num_threads(2)
    results = {}
    for name in ("resnet18_cifar","mobilenet_v2_cifar"):
        torch.manual_seed(25025)
        baseline = build_model(name)
        accumulated = copy.deepcopy(baseline)
        x = torch.rand(8,3,32,32)
        y = torch.arange(8)
        a,b = (torch.optim.SGD(model.parameters(),lr=.01,momentum=.9,weight_decay=.0001)
               for model in (baseline,accumulated))
        torch.nn.functional.cross_entropy(baseline(x),y).backward()
        a.step()
        for low in range(0,8,4):
            loss = torch.nn.functional.cross_entropy(accumulated(x[low:low+4]),y[low:low+4])
            (loss/2).backward()
        b.step()
        values = []
        for (key,left),(other,right) in zip(baseline.named_parameters(),accumulated.named_parameters(),strict=True):
            if key!=other:
                raise ValueError("Model architecture diverged")
            torch.testing.assert_close(left,right,atol=2e-6,rtol=1e-4)
            values.append(float((left.detach()-right.detach()).abs().max()))
        results[name] = {"same_global_batch":8,"microbatches":[8,4],"max_parameter_difference":max(values)}
    return {"data_class":"NUMERICAL_CHECK_ONLY","device":"CPU","results":results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    write_json(args.out,check())
    print("Both CPU full-batch and accumulated parameter updates agreed within FP32 tolerance.")


if __name__ == "__main__":
    main()
