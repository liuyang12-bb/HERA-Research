"""CUDA implementation of supervised softmax SGD using CuPy and NVRTC."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import importlib
import os
from pathlib import Path
import site
from time import perf_counter

CUDA_SOURCE = r"""
extern "C" __global__
void logits(const float *x, const float *w, float *z, int examples, int features) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= examples * 10) return;
    int example = i / 10;
    int label = i % 10;
    float value = 0.0f;
    for (int f = 0; f < features; ++f)
        value += x[example * features + f] * w[f * 10 + label];
    z[i] = value;
}

extern "C" __global__
void loss_error(float *z, const int *labels, float *loss, int examples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= examples) return;
    float *row = z + i * 10;
    float maximum = row[0];
    for (int c = 1; c < 10; ++c) maximum = fmaxf(maximum, row[c]);
    float total = 0.0f;
    for (int c = 0; c < 10; ++c) total += expf(row[c] - maximum);
    int target = labels[i];
    loss[i] = logf(total) + maximum - row[target];
    for (int c = 0; c < 10; ++c)
        row[c] = expf(row[c] - maximum) / total - (c == target ? 1.0f : 0.0f);
}

extern "C" __global__
void gradient(const float *x, const float *error, float *g, int examples, int features, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= features * 10) return;
    int f = i / 10;
    int c = i % 10;
    float value = 0.0f;
    for (int b = 0; b < examples; ++b)
        value += x[b * features + f] * error[b * 10 + c];
    g[i] += value * scale;
}

extern "C" __global__
void sgd(float *w, float *velocity, const float *g, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    velocity[i] = 0.9f * velocity[i] + g[i];
    w[i] -= 0.02f * velocity[i];
}
"""


@contextmanager
def cuda_backend(cache):
    os.environ.setdefault("CUPY_CACHE_DIR", str(cache))
    handles, paths = [], []
    original_path = os.environ.get("PATH", "")
    if os.name == "nt":
        for base in site.getsitepackages():
            for package in ("cuda_runtime", "cuda_nvrtc"):
                directory = Path(base) / "nvidia" / package
                dll = directory / "bin"
                if dll.is_dir():
                    handles.append(os.add_dll_directory(str(dll)))
                    paths.append(str(dll))
                if package == "cuda_runtime" and (directory / "include").is_dir():
                    os.environ.setdefault("CUDA_PATH", str(directory))
    if paths:
        os.environ["PATH"] = os.pathsep.join((*paths, original_path))
    try:
        yield importlib.import_module("cupy")
    finally:
        if paths:
            os.environ["PATH"] = original_path
        for handle in handles:
            handle.close()


class Loader:
    """Deterministic order with one bounded prefetched batch and optional loader threads."""

    def __init__(self, pixels, labels, variant, microbatch, workers, samples):
        import numpy as np
        self.np = np
        self.pixels = pixels.astype(np.float32) / 255 if variant == "host_ram" else pixels
        self.labels = labels
        self.variant = variant
        self.scale = {"gpu_compute": 8, "gpu_compute_cached": 8, "h2d": 8, "dataloader": 4, "host_ram": 1}[variant]
        self.features = pixels.shape[1] * pixels.shape[2] * self.scale**2
        self.cached = None
        if variant == "gpu_compute_cached":
            if samples > len(labels) or workers:
                raise ValueError("Cached compute requires enough rows and no loader workers")
            cached = pixels[:samples].repeat(self.scale, axis=1).repeat(self.scale, axis=2)
            self.cached = cached.reshape(samples, self.features).astype(np.float32)
            self.cached /= 255
            self.cached /= np.sqrt(self.features, dtype=np.float32)
        self.microbatch = microbatch
        self.index = 0
        self.workers = workers
        self.pool = ThreadPoolExecutor(max_workers=workers) if workers else None
        self.pending = self._prefetch() if self.cached is None else None

    def _image(self, idx):
        x = self.pixels[idx].astype(self.np.float32)
        if self.variant != "host_ram":
            x /= 255
        if self.scale != 1:
            x = x.repeat(self.scale, axis=0).repeat(self.scale, axis=1)
        if self.variant == "dataloader":
            for offset in range(18):
                x = self.np.sin(x + 0.17 * self.np.roll(x, offset + 1, axis=0))
        x /= self.np.sqrt(self.features, dtype=self.np.float32)
        return x.ravel()

    def _prefetch(self):
        start = self.index
        stop = start + self.microbatch
        if stop > len(self.labels):
            return None
        positions = range(start, stop)
        samples = self.pool.map(self._image, positions) if self.pool else map(self._image, positions)
        self.index = stop
        return samples, self.labels[start:stop]

    def batch(self):
        if self.cached is not None:
            start = self.index
            self.index += self.microbatch
            return self.cached[start:self.index], self.labels[start:self.index].astype(self.np.int32)
        samples, labels = self.pending
        images = self.np.stack(tuple(samples))
        self.pending = self._prefetch()
        return images, labels.astype(self.np.int32)

    def close(self):
        if self.pool:
            self.pool.shutdown(wait=True)


class Trainer:
    def __init__(self, cp, loader, global_batch, seed, pinned):
        import numpy as np
        self.cp, self.np = cp, np
        self.loader = loader
        self.pinned = pinned
        self.accumulate = global_batch // loader.microbatch
        self.examples, self.features, self.global_batch = loader.microbatch, loader.features, global_batch
        self.pool = cp.get_default_memory_pool()
        initial = np.random.default_rng(seed).normal(0, .01, size=(self.features, 10)).astype("float32")
        self.w = cp.asarray(initial)
        self.v = cp.zeros_like(self.w)
        self.g = cp.zeros_like(self.w)
        self.x = cp.empty((self.examples, self.features), dtype="float32")
        self.y = cp.empty(self.examples, dtype="int32")
        self.z = cp.empty((self.examples, 10), dtype="float32")
        self.loss = cp.empty((self.accumulate, self.examples), dtype="float32")
        self.module = cp.RawModule(code=CUDA_SOURCE, options=("--std=c++11",))
        self.kernels = {name: self.module.get_function(name) for name in ("logits", "loss_error", "gradient", "sgd")}
        self.peak_allocated = self.peak_reserved = 0

    def _launch(self, name, n, *args):
        self.kernels[name](((n + 127)//128,), (128,), args)

    def _pinned_copy(self, sample):
        if not self.pinned:
            return sample
        memory = self.cp.cuda.alloc_pinned_memory(sample.nbytes)
        out = self.np.frombuffer(memory, dtype=sample.dtype, count=sample.size).reshape(sample.shape)
        self.np.copyto(out, sample)
        return out

    def step(self):
        started = perf_counter()
        np, cp = self.np, self.cp
        self.g.fill(0)
        stages, alive = [], []
        pinned_bytes = 0
        for i in range(self.accumulate):
            x, y = (self._pinned_copy(sample) for sample in self.loader.batch())
            alive.append((x, y))  # Copies may still be in flight on the current stream.
            if self.pinned:
                pinned_bytes = max(pinned_bytes, x.nbytes + y.nbytes)
            a, b, c = cp.cuda.Event(), cp.cuda.Event(), cp.cuda.Event()
            a.record()
            self.x.set(x)
            self.y.set(y)
            b.record()
            features, examples = np.int32(self.features), np.int32(self.examples)
            self._launch("logits", self.examples * 10, self.x, self.w, self.z, examples, features)
            self._launch("loss_error", self.examples, self.z, self.y, self.loss[i], examples)
            self._launch("gradient", self.features * 10, self.x, self.z, self.g, examples, features,
                         np.float32(1 / self.global_batch))
            c.record()
            stages.append((a, b, c))
        opt_start, opt_end = cp.cuda.Event(), cp.cuda.Event()
        opt_start.record()
        self._launch("sgd", self.features * 10, self.w, self.v, self.g, np.int32(self.features * 10))
        opt_end.record()
        opt_end.synchronize()
        loss = float(self.loss.get().mean())
        self.peak_allocated = max(self.peak_allocated, self.pool.used_bytes())
        self.peak_reserved = max(self.peak_reserved, self.pool.total_bytes())
        return {"step_seconds": perf_counter() - started,
                "h2d_stream_seconds": sum(cp.cuda.get_elapsed_time(a,b) for a,b,_ in stages)/1000,
                "gpu_training_stream_seconds": (sum(cp.cuda.get_elapsed_time(b,c) for _,b,c in stages)
                                                + cp.cuda.get_elapsed_time(opt_start,opt_end))/1000,
                "one_pinned_microbatch_bytes": pinned_bytes, "cross_entropy": loss}
