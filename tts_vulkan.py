#!/usr/bin/env python3
"""tts_vulkan.py - run CosyVoice3's heavy networks on any Vulkan GPU, no CUDA or ROCm needed.

ONNX Runtime's WebGPU execution provider drives the GPU through Vulkan (Google's Dawn), so AMD
(Mesa RADV), Intel and NVIDIA cards all work. On the CPU, two networks take 94% of the time
(Core Ultra 7, 2026-12-17: LLM 45%, flow 49%, HiFT vocoder 4%); here they run on the GPU, and
the vocoder too, which would take a third of the time left:
- the LLM's Qwen2 decoder stack, with int8 weights, built by onnxruntime-genai's model builder;
  the KV cache stays on the GPU between tokens (4.6 ms per speech token on an RTX 5060 Laptop
  GPU, 98.7% the same top token as PyTorch fp32)
- the flow-matching DiT estimator in fp16 (sin/cos and the timestep embedding stay fp32); the
  attention mask is an input, so one model serves streaming and non-streaming synthesis
- the HiFT vocoder's convolution stack, in fp32 (fp16 overflows): 10x faster than the CPU
Everything else - text frontend, sampling, embeddings, the flow's encoder, the vocoder's f0
predictor and source - stays in PyTorch on the CPU. Needs Python >= 3.11 (onnxruntime >= 1.24.4,
onnxruntime-ep-webgpu).

    ./tts_vulkan.py devices              # the Vulkan devices, and the one the backend would use
    ./tts_vulkan.py export [MODEL_DIR]   # once per model (local_setup.sh does it): ONNX files in MODEL_DIR/vulkan/
    ./tts_vulkan.py check [MODEL_DIR]    # the GPU's results against PyTorch's, and its speed

Environment: TTS_VULKAN_ADAPTER - index of the GPU to use (default: the first discrete one; the
`check` command lists them). Integrated GPUs only on request: the one tested was slower than the CPU.
"""
import atexit
import ctypes
import functools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import weakref

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL = os.path.join(REPO_DIR, 'pretrained_models/Fun-CosyVoice3-0.5B')
EXPORT_VERSION = 2  # bump when the export changes, so old exports count as missing (2: HiFT added)
# the model builder needs a newer transformers than CosyVoice pins: it runs in its own throwaway env
BUILDER = ['onnxruntime-genai==0.20.0', 'transformers>=5,<6', 'onnx-ir', 'onnxscript', 'torch==2.11.0+cpu']
SOURCES = ('llm.pt', 'flow.pt', 'cosyvoice3.yaml')  # an export is stale once one of these changes

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402


def export_dir(model_dir):
    return os.path.join(model_dir, 'vulkan')


def _fingerprint(model_dir):
    return {name: [os.path.getsize(p), int(os.path.getmtime(p))] for name in SOURCES
            if os.path.exists(p := os.path.join(model_dir, name))}


def exported(model_dir):
    """Is there an up-to-date export for this model?"""
    try:
        with open(os.path.join(export_dir(model_dir), 'export.json')) as f:
            manifest = json.load(f)
    except (OSError, ValueError):
        return False
    return manifest.get('version') == EXPORT_VERSION and manifest.get('sources') == _fingerprint(model_dir)


# ---------- ONNX Runtime / WebGPU ----------

def _ort():
    """onnxruntime with the WebGPU plugin registered, or None if either is missing."""
    try:
        import onnxruntime as ort
        import onnxruntime_ep_webgpu as webgpu_ep
    except ImportError:
        return None
    if webgpu_ep.get_ep_name() not in {d.ep_name for d in ort.get_ep_devices()}:
        ort.register_execution_provider_library('webgpu', webgpu_ep.get_library_path())
        ort.set_default_logger_severity(3)  # Dawn's limit notices are no news
        atexit.register(_close_sessions)  # registered after onnxruntime's import: runs before its exit handlers
    return ort


_holders = weakref.WeakSet()  # the VulkanLLM and VulkanEstimator objects


def _close_sessions():
    """Close the GPU sessions (and their buffers) while ONNX Runtime and Dawn are still whole, not
    in the interpreter's final cleanup, whose order is arbitrary (one of 19 test runs ended there
    with glibc's "double free or corruption")."""
    for holder in list(_holders):
        holder.session = None


class _VkApplicationInfo(ctypes.Structure):
    _fields_ = [('sType', ctypes.c_int), ('pNext', ctypes.c_void_p), ('pApplicationName', ctypes.c_char_p),
                ('applicationVersion', ctypes.c_uint32), ('pEngineName', ctypes.c_char_p),
                ('engineVersion', ctypes.c_uint32), ('apiVersion', ctypes.c_uint32)]


class _VkInstanceCreateInfo(ctypes.Structure):
    _fields_ = [('sType', ctypes.c_int), ('pNext', ctypes.c_void_p), ('flags', ctypes.c_uint32),
                ('pApplicationInfo', ctypes.POINTER(_VkApplicationInfo)), ('enabledLayerCount', ctypes.c_uint32),
                ('ppEnabledLayerNames', ctypes.c_void_p), ('enabledExtensionCount', ctypes.c_uint32),
                ('ppEnabledExtensionNames', ctypes.c_void_p)]


class _VkPhysicalDeviceProperties(ctypes.Structure):  # the fields up to deviceName; `rest` covers the others
    _fields_ = [('apiVersion', ctypes.c_uint32), ('driverVersion', ctypes.c_uint32), ('vendorID', ctypes.c_uint32),
                ('deviceID', ctypes.c_uint32), ('deviceType', ctypes.c_int), ('deviceName', ctypes.c_char * 256),
                ('rest', ctypes.c_uint8 * 4096)]


_KINDS = {1: 'integrated', 2: 'discrete', 3: 'virtual', 4: 'CPU'}  # VkPhysicalDeviceType; 0 = other
_DAWN_RANK = {'discrete': 0, 'virtual': 0, 'integrated': 1, 'CPU': 2}  # high-performance order; other: 3


@functools.cache
def adapters():
    """[(adapter index, name, kind, PCI vendor id)] of the Vulkan devices, numbered like the WebGPU
    EP's adapterIndex: Dawn, the EP's WebGPU layer, sorts Vulkan's list (stable sort) by kind -
    discrete (and virtual) GPUs first, then integrated ones, then CPU renderers like llvmpipe. Asked
    from Vulkan itself because ONNX Runtime's device list calls only NVIDIA GPUs discrete. Empty if
    there is no Vulkan loader (libvulkan.so.1)."""
    try:
        vk = ctypes.CDLL('libvulkan.so.1')
    except OSError:
        return ()
    vk.vkCreateInstance.argtypes = [ctypes.POINTER(_VkInstanceCreateInfo), ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
    vk.vkEnumeratePhysicalDevices.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    vk.vkGetPhysicalDeviceProperties.argtypes = [ctypes.c_void_p, ctypes.POINTER(_VkPhysicalDeviceProperties)]
    vk.vkGetPhysicalDeviceProperties.restype = None
    vk.vkDestroyInstance.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    vk.vkDestroyInstance.restype = None
    app = _VkApplicationInfo(sType=0, pApplicationName=b'tts_vulkan', apiVersion=1 << 22)  # Vulkan 1.0
    create_info = _VkInstanceCreateInfo(sType=1, pApplicationInfo=ctypes.pointer(app))
    instance = ctypes.c_void_p()
    if vk.vkCreateInstance(ctypes.byref(create_info), None, ctypes.byref(instance)) != 0:
        return ()
    devices = []
    try:
        count = ctypes.c_uint32()
        vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), None)
        handles = (ctypes.c_void_p * count.value)()
        vk.vkEnumeratePhysicalDevices(instance, ctypes.byref(count), handles)
        for handle in handles[:count.value]:
            props = _VkPhysicalDeviceProperties()
            vk.vkGetPhysicalDeviceProperties(handle, ctypes.byref(props))
            devices.append((props.deviceName.decode(errors='replace'), _KINDS.get(props.deviceType, 'other'), props.vendorID))
    finally:
        vk.vkDestroyInstance(instance, None)
    return _dawn_order(devices)


def _dawn_order(devices):
    """Number Vulkan's (name, kind, vendor id) list the way Dawn does: a stable sort by kind."""
    ordered = sorted(devices, key=lambda d: _DAWN_RANK.get(d[1], 3))
    return tuple((index, *device) for index, device in enumerate(ordered))


def choose_adapter():
    """(adapter index, name, kind, PCI vendor id) of the GPU to use, or None: TTS_VULKAN_ADAPTER,
    else the first discrete GPU. Integrated GPUs are not chosen on their own - the one tested
    (Intel, in the Core Ultra 7 255HX) was slower than the CPU."""
    wanted = os.environ.get('TTS_VULKAN_ADAPTER')
    if wanted:
        return next((a for a in adapters() if str(a[0]) == wanted), None)
    return next((a for a in adapters() if a[2] in ('discrete', 'virtual')), None)


def ready(model_dir=DEFAULT_MODEL):
    """Why the Vulkan backend cannot run here (a message), or None if it can."""
    if _ort() is None:
        return 'onnxruntime-ep-webgpu is not installed (it needs Python >= 3.11)'
    if not adapters():
        return 'no Vulkan device found (Vulkan loader and driver installed? Debian/Ubuntu: libvulkan1 mesa-vulkan-drivers)'
    if choose_adapter() is None:
        found = ', '.join(f'{i}: {name} ({kind})' for i, name, kind, _ in adapters())
        if os.environ.get('TTS_VULKAN_ADAPTER'):
            return f'TTS_VULKAN_ADAPTER={os.environ["TTS_VULKAN_ADAPTER"]} is not a Vulkan device here ({found})'
        return f'no discrete Vulkan GPU ({found}; TTS_VULKAN_ADAPTER=N picks one of these)'
    if not exported(model_dir):
        return f'no up-to-date ONNX export in {export_dir(model_dir)} (run ./tts_vulkan.py export)'
    return None


def _ep_device(adapter):
    """The WebGPU EP device to pass to ONNX Runtime: it accepts one, and adapterIndex picks the GPU.
    Prefer the device of the same vendor, so its memory info (used for the KV cache) matches."""
    import onnxruntime_ep_webgpu as webgpu_ep
    devices = [d for d in _ort().get_ep_devices() if d.ep_name == webgpu_ep.get_ep_name()]
    if not devices:
        raise RuntimeError('ONNX Runtime lists no device for the WebGPU EP')
    return next((d for d in devices if d.device.vendor_id == adapter[3]), devices[0])


def _session(path, adapter):
    options = _ort().SessionOptions()
    # adapterIndex: one GPU per process - the first session picks it for all later ones
    options.add_provider_for_devices([_ep_device(adapter)], {'adapterIndex': str(adapter[0]), 'validationMode': 'basic'})
    return _ort().InferenceSession(path, sess_options=options)


class VulkanLLM:
    """Replacement for Qwen2Encoder.forward_one_step: the decoder stack on the GPU. The `cache`
    passed between steps holds the KV tensors, which never leave the GPU."""

    def __init__(self, path, adapter):
        ort = _ort()
        self.session = _session(path, adapter)
        _holders.add(self)
        self.gpu = _ep_device(adapter).memory_info(ort.OrtDeviceMemoryType.DEFAULT)
        self.names = [i.name[len('past_key_values.'):] for i in self.session.get_inputs() if i.name.startswith('past_key_values.')]
        with open(os.path.join(os.path.dirname(path), 'genai_config.json')) as f:
            config = json.load(f)['model']['decoder']
        self.kv_heads, self.head_dim = config['num_key_value_heads'], config['head_size']
        self.ort = ort

    def _kv(self, length):
        return self.ort.OrtValue.ortvalue_from_shape_and_type([1, self.kv_heads, length, self.head_dim], np.float16,
                                                              memory_info=self.gpu)

    def forward_one_step(self, xs, masks, cache=None):
        past, length = cache if cache is not None else ({n: self._kv(0) for n in self.names}, 0)
        total = length + xs.shape[1]
        io = self.session.io_binding()
        io.bind_output('hidden_states', 'cpu')
        io.bind_cpu_input('inputs_embeds', xs.detach().to(torch.float16).cpu().numpy())
        io.bind_cpu_input('attention_mask', np.ones((1, total), np.int64))
        present = {}
        for n in self.names:
            io.bind_ortvalue_input(f'past_key_values.{n}', past[n])
            present[n] = self._kv(total)
            io.bind_ortvalue_output(f'present.{n}', present[n])
        self.session.run_with_iobinding(io)
        hidden = torch.from_numpy(io.get_outputs()[0].numpy().astype(np.float32))
        return hidden, (present, total)


class VulkanEstimator(torch.nn.Module):
    """Replacement for the flow's DiT estimator (same call), run on the GPU."""

    def __init__(self, path, adapter, dit):
        super().__init__()
        self.session = _session(path, adapter)
        _holders.add(self)
        self.static_chunk_size, self.out_channels = dit.static_chunk_size, dit.out_channels

    def forward(self, x, mask, mu, t, spks=None, cond=None, streaming=False):
        attn_mask = _attention_mask(x, mask, streaming, self.static_chunk_size)
        feeds = {'x': x, 'mu': mu, 't': t, 'spks': spks, 'cond': cond}
        feeds = {k: v.detach().float().cpu().numpy() for k, v in feeds.items()}
        feeds['attn_mask'] = attn_mask.cpu().numpy()
        return torch.from_numpy(self.session.run(None, feeds)[0]).to(x.dtype)


class VulkanHiFT:
    """Replacement for CausalHiFTGenerator.decode: its convolution stack (upsampling, residual
    blocks, source fusion) runs on the GPU, in fp32 - in fp16 it overflows. conv_pre, the source's
    STFT and the final ISTFT (n_fft 16) stay in PyTorch: they are cheap, and conv_pre works
    differently when streaming."""

    def __init__(self, path, adapter, hift):
        self.session = _session(path, adapter)
        _holders.add(self)
        self.hift = hift

    def decode(self, x, s=torch.zeros(1, 1, 0), finalize=True):  # same as CausalHiFTGenerator.decode
        h = self.hift
        s_real, s_imag = h._stft(s.squeeze(1))
        if finalize:
            x = h.conv_pre(x)
        else:
            x = h.conv_pre(x[:, :, :-h.conv_pre_look_right], x[:, :, -h.conv_pre_look_right:])
            cut = int(np.prod(h.upsample_rates) * h.conv_pre_look_right)
            s_real, s_imag = s_real[:, :, :-cut], s_imag[:, :, :-cut]
        feeds = {'x': x, 's_stft': torch.cat([s_real, s_imag], dim=1)}
        y = torch.from_numpy(self.session.run(None, {k: v.detach().float().numpy() for k, v in feeds.items()})[0])
        bins = h.istft_params['n_fft'] // 2 + 1
        speech = h._istft(torch.exp(y[:, :bins, :]), torch.sin(y[:, bins:, :]))
        if not finalize:
            speech = speech[:, :-int(np.prod(h.upsample_rates) * h.istft_params['hop_len'])]
        return torch.clamp(speech, -h.audio_limit, h.audio_limit)


def _attention_mask(x, mask, streaming, static_chunk_size):
    """The mask DiT.forward builds ([b, 1, t, t] bool), for x as the estimator gets it ([b, c, t])."""
    from cosyvoice.utils.mask import add_optional_chunk_mask
    xs = x.transpose(1, 2)
    if streaming:
        return add_optional_chunk_mask(xs, mask.bool(), False, False, 0, static_chunk_size, -1).unsqueeze(dim=1)
    return add_optional_chunk_mask(xs, mask.bool(), False, False, 0, 0, -1).repeat(1, xs.size(1), 1).unsqueeze(dim=1)


BACKENDS = ('auto', 'cuda', 'vulkan', 'cpu')


def _auto_model(model_dir, fp16):
    """CosyVoice's AutoModel, for a local model directory only: AutoModel takes a directory that
    does not exist for a ModelScope model id and asks ModelScope's servers for it."""
    if not os.path.isfile(os.path.join(model_dir, 'llm.pt')):
        raise FileNotFoundError(f'no CosyVoice model in {model_dir} (./local_setup.sh downloads it)')
    from cosyvoice.cli.cosyvoice import AutoModel
    return AutoModel(model_dir=model_dir, fp16=fp16)


def load_model(model_dir=DEFAULT_MODEL, backend='auto'):
    """Load CosyVoice; returns (AutoModel, backend, device description). backend: 'cuda' (also
    PyTorch's ROCm builds), 'vulkan', 'cpu', or 'auto': CUDA if PyTorch sees a GPU, else Vulkan if
    ready(), else the CPU. For 'vulkan' and 'cpu' on a machine with CUDA, hide it before PyTorch
    starts (CUDA_VISIBLE_DEVICES=): CosyVoice moves everything to a GPU it sees."""
    if backend not in BACKENDS:
        raise ValueError(f'backend must be one of {", ".join(BACKENDS)}, not {backend!r}')
    if backend == 'auto':
        backend = 'cuda' if torch.cuda.is_available() else 'vulkan' if ready(model_dir) is None else 'cpu'
    if backend == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('backend cuda: PyTorch sees no GPU')
        return _auto_model(model_dir, fp16=True), 'cuda', torch.cuda.get_device_name(0)
    if torch.cuda.is_available():
        raise RuntimeError(f'backend {backend}: hide CUDA before PyTorch starts (CUDA_VISIBLE_DEVICES=)')
    model = _auto_model(model_dir, fp16=False)
    if backend == 'vulkan':
        return model, 'vulkan', enable(model, model_dir)
    return model, 'cpu', f'CPU, {torch.get_num_threads()} threads'


def enable(model, model_dir=DEFAULT_MODEL):
    """Move the LLM decoder stack and the flow estimator of a loaded AutoModel (on the CPU, fp32)
    to the Vulkan GPU; frees their PyTorch weights. Returns the GPU's description."""
    problem = ready(model_dir)
    if problem:
        raise RuntimeError(f'Vulkan backend unavailable: {problem}')
    adapter = choose_adapter()
    out = export_dir(model_dir)
    encoder = model.model.llm.llm  # Qwen2Encoder; its embed_tokens stays in use
    encoder.forward_one_step = VulkanLLM(os.path.join(out, 'llm', 'model.onnx'), adapter).forward_one_step
    encoder.model.model.layers = torch.nn.ModuleList()  # the decoder stack now runs on the GPU
    decoder = model.model.flow.decoder
    decoder.estimator = VulkanEstimator(os.path.join(out, 'flow_estimator.onnx'), adapter, decoder.estimator)
    hift = model.model.hift
    hift.decode = VulkanHiFT(os.path.join(out, 'hift.onnx'), adapter, hift).decode
    return f'{adapter[1]} (Vulkan adapter {adapter[0]})'


# ---------- export ----------

class _DiTWithMask(torch.nn.Module):
    """DiT.forward with the attention mask as an input instead of the streaming flag (same math)."""

    def __init__(self, dit):
        super().__init__()
        self.dit = dit

    def forward(self, x, mu, t, spks, cond, attn_mask):
        d = self.dit
        x, mu, cond = x.transpose(1, 2), mu.transpose(1, 2), cond.transpose(1, 2)
        t = d.time_embed(t)
        x = d.input_embed(x, cond, mu, spks)
        rope = d.rotary_embed.forward_from_seq_len(x.shape[1])
        residual = x
        for block in d.transformer_blocks:
            x = block(x, t, mask=attn_mask, rope=rope)
        if d.long_skip_connection is not None:
            x = d.long_skip_connection(torch.cat((x, residual), dim=-1))
        return d.proj_out(d.norm_out(x, t)).transpose(1, 2)


class _HiFTBody(torch.nn.Module):
    """CausalHiFTGenerator.decode from conv_pre's output to conv_post's (same math)."""

    def __init__(self, hift):
        super().__init__()
        self.hift = hift

    def forward(self, x, s_stft):
        h = self.hift
        for i in range(h.num_upsamples):
            x = h.ups[i](F.leaky_relu(x, h.lrelu_slope))
            if i == h.num_upsamples - 1:
                x = h.reflection_pad(x)
            x = x + h.source_resblocks[i](h.source_downs[i](s_stft))
            x = sum(h.resblocks[i * h.num_kernels + j](x) for j in range(h.num_kernels)) / h.num_kernels
        return h.conv_post(F.leaky_relu(x))


def _export_hift(model, out):
    hift = model.model.hift.float().eval()
    frames, g = 100, torch.Generator().manual_seed(0)
    with torch.no_grad():
        x = hift.conv_pre(torch.randn(1, 80, frames, generator=g))
        s_stft = torch.randn(1, hift.istft_params['n_fft'] + 2, frames * int(np.prod(hift.upsample_rates)) + 1, generator=g)
        torch.onnx.export(_HiFTBody(hift), (x, s_stft), os.path.join(out, 'hift.onnx'), dynamo=False, opset_version=18,
                          do_constant_folding=True, input_names=['x', 's_stft'], output_names=['y'],
                          dynamic_axes={'x': {2: 'frames'}, 's_stft': {2: 'samples'}, 'y': {2: 'samples'}})


def _estimator_inputs(dit, seq_len, streaming=False, seed=0):
    g = torch.Generator().manual_seed(seed)
    x, mu, cond = (torch.rand(2, 80, seq_len, generator=g) for _ in range(3))
    t, spks, mask = torch.rand(2, generator=g), torch.rand(2, 80, generator=g), torch.ones(2, 1, seq_len)
    return x, mask, mu, t, spks, cond, _attention_mask(x, mask, streaming, dit.static_chunk_size)


def _export_flow(model, out, work):
    import onnx
    from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
    dit = model.model.flow.decoder.estimator.float().eval()
    x, mask, mu, t, spks, cond, attn_mask = _estimator_inputs(dit, 256)
    with torch.no_grad():
        assert torch.equal(_DiTWithMask(dit)(x, mu, t, spks, cond, attn_mask), dit(x, mask, mu, t, spks, cond)), \
            'DiT.forward changed: _DiTWithMask no longer matches it'
        fp32 = os.path.join(work, 'flow_estimator.fp32.onnx')
        torch.onnx.export(_DiTWithMask(dit), (x, mu, t, spks, cond, attn_mask), fp32, dynamo=False, opset_version=18,
                          do_constant_folding=True, input_names=['x', 'mu', 't', 'spks', 'cond', 'attn_mask'],
                          output_names=['out'],
                          dynamic_axes={'x': {2: 'seq'}, 'mu': {2: 'seq'}, 'cond': {2: 'seq'}, 'out': {2: 'seq'},
                                        'attn_mask': {2: 'seq', 3: 'seq'}})
    graph = onnx.load(fp32)
    keep = [n.name for n in graph.graph.node if '/time_embed/' in n.name]  # large angles: fp16 is too coarse
    fp16 = convert_float_to_float16(graph, keep_io_types=True, op_block_list=list(DEFAULT_OP_BLOCK_LIST) + ['Sin', 'Cos', 'Range'],
                                    node_block_list=keep)
    onnx.save(fp16, os.path.join(out, 'flow_estimator.onnx'))


def _export_llm(model, model_dir, out, work):
    hf = os.path.join(work, 'qwen2')
    model.model.llm.llm.model.float().save_pretrained(hf, safe_serialization=True)
    for name in ('tokenizer_config.json', 'vocab.json', 'merges.txt'):  # the builder insists on a tokenizer
        shutil.copy(os.path.join(model_dir, 'CosyVoice-BlankEN', name), hf)
    built = os.path.join(work, 'llm')
    with_args = [arg for pkg in BUILDER for arg in ('--with', pkg)]
    subprocess.run(['uv', 'run', '--isolated', '--no-project', '--python', '3.12', '--quiet',
                    '--extra-index-url', 'https://download.pytorch.org/whl/cpu', *with_args,
                    'python', '-m', 'onnxruntime_genai.models.builder', '-i', hf, '-o', built, '-p', 'int8', '-e', 'webgpu',
                    '-c', os.path.join(work, 'cache'), '--extra_options', 'exclude_embeds=true', 'exclude_lm_head=true'],
                   check=True)
    os.makedirs(os.path.join(out, 'llm'), exist_ok=True)
    for name in ('model.onnx', 'model.onnx.data', 'genai_config.json'):
        shutil.move(os.path.join(built, name), os.path.join(out, 'llm', name))


def export(model_dir=DEFAULT_MODEL):
    """Write MODEL_DIR/vulkan/: flow_estimator.onnx, hift.onnx, llm/model.onnx(+.data), export.json."""
    t0 = time.time()
    model = _auto_model(model_dir, fp16=False)
    out = export_dir(model_dir)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    with tempfile.TemporaryDirectory(dir=model_dir, prefix='.vulkan-export-') as work:  # GBs: not in a RAM-backed /tmp
        print('exporting the flow estimator (fp16)...', flush=True)
        _export_flow(model, out, work)
        print('exporting the HiFT vocoder (fp32)...', flush=True)
        _export_hift(model, out)
        print('building the LLM decoder (int8, onnxruntime-genai model builder)...', flush=True)
        _export_llm(model, model_dir, out, work)
    with open(os.path.join(out, 'export.json'), 'w') as f:
        json.dump({'version': EXPORT_VERSION, 'sources': _fingerprint(model_dir)}, f, indent=1)
    print(f'exported to {out} in {time.time() - t0:.0f}s')


# ---------- check ----------

# limits for `check`, well above the rounding of fp16, fp32 and int8 (RTX 5060 Laptop: 0.006,
# 0.00002, 98.7%)
MAX_FLOW_DIFFERENCE = 0.03
MAX_HIFT_DIFFERENCE = 0.01
MIN_SAME_TOKEN = 0.9

def check(model_dir=DEFAULT_MODEL):
    """List the GPUs; compare the GPU's estimator and LLM outputs with PyTorch's; time them."""
    for index, name, kind, _ in adapters():
        print(f'Vulkan adapter {index}: {name} ({kind})')
    problem = ready(model_dir)
    if problem:
        sys.exit(f'Vulkan backend unavailable: {problem}')
    model = _auto_model(model_dir, fp16=False)
    dit = model.model.flow.decoder.estimator.float().eval()
    adapter = choose_adapter()
    print(f'using adapter {adapter[0]}: {adapter[1]}')
    estimator = VulkanEstimator(os.path.join(export_dir(model_dir), 'flow_estimator.onnx'), adapter, dit)
    failed = []
    for streaming in (False, True):
        x, mask, mu, t, spks, cond, _ = _estimator_inputs(dit, 400, streaming, seed=1)
        with torch.no_grad():
            ref = dit(x, mask, mu, t, spks, cond, streaming=streaming)
        estimator(x, mask, mu, t, spks, cond, streaming=streaming)  # first run compiles shaders
        t0 = time.time()
        got = estimator(x, mask, mu, t, spks, cond, streaming=streaming)
        ms = (time.time() - t0) * 1000
        rel = (got - ref).norm() / ref.norm()
        name = f'flow estimator ({"streaming" if streaming else "whole utterance"}, 400 frames)'
        print(f'{name}: {ms:.0f} ms per call, relative difference to PyTorch {rel:.4f}')
        if not rel < MAX_FLOW_DIFFERENCE:
            failed.append(f'{name} differs from PyTorch by {rel:.4f} (fp16 rounding alone: about 0.006)')
    # HiFT: the whole vocoder with the GPU's decode against PyTorch's, on the same mel and source noise
    hift = model.model.hift.float().eval()
    vocoder = VulkanHiFT(os.path.join(export_dir(model_dir), 'hift.onnx'), adapter, hift)
    mel = torch.randn(1, 80, 500, generator=torch.Generator().manual_seed(3)) * 2 - 5  # 10 s of audio
    for finalize in (True, False):
        runs = {}
        for name in ('torch', 'gpu', 'gpu'):  # the GPU's first run compiles shaders
            if name == 'gpu':
                hift.decode = vocoder.decode
            torch.manual_seed(5)
            t0 = time.time()
            runs[name] = hift.inference(speech_feat=mel, finalize=finalize)[0], time.time() - t0
            hift.__dict__.pop('decode', None)  # back to PyTorch's
        (ref, cpu_s), (got, gpu_s) = runs['torch'], runs['gpu']
        rel = ((got - ref).norm() / ref.norm()).item()
        name = f'HiFT vocoder ({"whole utterance" if finalize else "streaming"}, 10 s of audio)'
        print(f'{name}: {1000 * gpu_s:.0f} ms (on the CPU alone: {1000 * cpu_s:.0f} ms), relative difference {rel:.5f}')
        if not rel < MAX_HIFT_DIFFERENCE:
            failed.append(f'{name} differs from PyTorch by {rel:.5f} (fp32 rounding alone: about 0.00002)')
    # LLM: record a real generation with PyTorch, then give the GPU the same inputs - random vectors
    # would exaggerate the int8/fp16 difference (they look nothing like the model's embeddings)
    import tts_client
    prompt_wav, prompt_text = tts_client.voice('british_male')
    model_input = model.frontend.frontend_zero_shot('The build has finished, and all of the tests have passed.',
                                                    prompt_text, prompt_wav, model.sample_rate, '')
    encoder, steps = model.model.llm.llm, []
    torch_step = encoder.forward_one_step

    def recording_step(xs, masks, cache=None):
        ys, new_cache = torch_step(xs, masks, cache)
        steps.append((xs, ys))
        return ys, new_cache

    encoder.forward_one_step = recording_step
    length = lambda key: torch.tensor([model_input[key].shape[1]], dtype=torch.int32)  # noqa: E731
    torch.manual_seed(0)
    with torch.no_grad():
        for _ in model.model.llm.inference(text=model_input['text'], text_len=length('text'),
                                           prompt_text=model_input['prompt_text'], prompt_text_len=length('prompt_text'),
                                           prompt_speech_token=model_input['llm_prompt_speech_token'],
                                           prompt_speech_token_len=length('llm_prompt_speech_token'),
                                           embedding=model_input['llm_embedding'], uuid='check'):
            pass
    llm = VulkanLLM(os.path.join(export_dir(model_dir), 'llm', 'model.onnx'), adapter)
    head, cache, same, rels, times = model.model.llm.llm_decoder, None, [], [], []
    with torch.no_grad():
        for xs, ys in steps:
            t0 = time.time()
            h, cache = llm.forward_one_step(xs, None, cache)
            times.append(time.time() - t0)
            same.append(head(h[:, -1]).argmax().item() == head(ys[:, -1]).argmax().item())
            rels.append(((h[:, -1] - ys[:, -1]).norm() / ys[:, -1].norm()).item())
    print(f'LLM decoder: {1000 * np.median(times[1:]):.1f} ms per token; on the inputs of a real generation '
          f'({len(steps)} steps) the same top speech token as PyTorch in {np.mean(same):.1%}, '
          f'median relative difference {np.median(rels):.4f}')
    if not np.mean(same) >= MIN_SAME_TOKEN:
        failed.append(f'the LLM picks the same top speech token as PyTorch in only {np.mean(same):.1%} of the steps '
                      f'(int8 rounding alone: about 98%)')
    if failed:
        sys.exit('Vulkan backend check FAILED - this GPU or driver computes wrong results:\n  ' + '\n  '.join(failed)
                 + '\nUntil that is solved, run on the CPU: TTS_BACKEND=cpu ./tts_daemon.sh restart, ./speak.py --device cpu')
    print('Vulkan backend check passed')


def devices():
    """List the Vulkan devices and say which one the backend would use; exit status 1 if none."""
    for index, name, kind, _ in adapters():
        print(f'Vulkan adapter {index}: {name} ({kind})')
    adapter = choose_adapter() if _ort() is not None else None
    if adapter is None:
        sys.exit(f'no GPU for the Vulkan backend: {ready()}')
    print(f'the Vulkan backend uses adapter {adapter[0]}: {adapter[1]}')


if __name__ == '__main__':
    sys.path.insert(0, REPO_DIR)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # export and check compare with PyTorch on the CPU, in fp32
    command = sys.argv[1] if len(sys.argv) > 1 else ''
    target = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_MODEL
    if command == 'devices':
        devices()
    elif command == 'export':
        export(target)
    elif command == 'check':
        check(target)
    else:
        sys.exit(__doc__)
