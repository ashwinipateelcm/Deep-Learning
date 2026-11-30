import torch
import copy
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


from torchvision import models
from data import test_loader, calib_loader, train_loader, evaluate
from model import build_model

def ste_round(x):
    return x + (torch.round(x) - x).detach()

def fold_bn(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Sequential):
            for i in range(len(m) - 1):
                if isinstance(m[i], nn.Conv2d) and isinstance(m[i+1], nn.BatchNorm2d):
                    conv, bn = m[i], m[i+1]
                    s = bn.weight.data / torch.sqrt(bn.running_var + bn.eps)
                    conv.weight.data = conv.weight.data * s.view(-1, 1, 1, 1)
                    bias = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels)
                    conv.bias = nn.Parameter(bias * s + bn.bias.data - bn.running_mean * s)
                    m[i+1] = nn.Identity()
    return model

def quantize_weight(w, bits):
    # w: conv weight tensor, shape (out_channels, in_channels, kh, kw)
    qmax = 2**(bits-1) - 1
    scale = w.abs().amax(dim=tuple(range(1, w.dim())), keepdim=True) / qmax
    q = ste_round(w / scale).clamp(-qmax, qmax)
    return q, scale

# test on random data:
#w = torch.randn(4, 3, 3, 3)
#q, scale = quantize_weight(w, 4)
#print(q.min(), q.max())
#print((q * scale - w).abs().max())

def layer_bits(name, layer, w_bits, dw_bits):
    if name == "features.0.0" or isinstance(layer, nn.Linear):
        return 8
    if layer.groups > 1:
        return dw_bits
    return w_bits

def quantize_model_weights(model, w_bits, dw_bits):
    qmodel = copy.deepcopy(model)
    for name, module in qmodel.named_modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            bits = layer_bits(name, module, w_bits, dw_bits)
            q, scale = quantize_weight(module.weight.data, bits)
            module.weight.data = q * scale
    return qmodel

#if __name__ == "__main__":
#    model = models.mobilenet_v2(num_classes=10)
#    model.features[0][0].stride = (1, 1)
#    model.load_state_dict(torch.load("baseline.pt"))

#    print("fp32:", evaluate(model, test_loader))
#    for bits in [8, 4, 2]:
#        print(bits, evaluate(quantize_model_weights(model, bits), test_loader))

def quantize_activation(x, bits, x_min, x_max):
    qmax = 2**bits - 1
    scale = (x_max - x_min) / qmax
    zero_point = torch.round(-x_min / scale).clamp(0, qmax)
    q = ste_round(x / scale + zero_point).clamp(0, qmax)
    return (q - zero_point) * scale # rebuilt values (fake quantization)

def model_memory(qat):
    # qat: model whose Conv2d/Linear layers were replaced by QuantLayer
    weight_bytes = 0
    scale_bytes = 0
    other_bytes = 0
    for m in qat.modules():
        if isinstance(m, QuantLayer):
            q, scale = quantize_weight(m.layer.weight.data, m.bits)
            weight_bytes += pack_weights(q, m.bits).nbytes
            scale_bytes += 4 * m.layer.weight.shape[0]
            if m.layer.bias is not None:
                other_bytes += 4 * m.layer.bias.numel()
            other_bytes += 8
    return weight_bytes, scale_bytes, other_bytes

def fp32_memory(model):
    return sum(p.numel() * 4 for p in model.parameters())

def activation_memory(model, a_bits):
    # model: folded fp32 model; one image goes through it
    sizes = []
    def hook(module, inputs):
        sizes.append(inputs[0].numel())
    handles = []
    for m in model.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            handles.append(m.register_forward_pre_hook(hook))
    model.eval()
    with torch.no_grad():
        model(torch.randn(1, 3, 32, 32))
    for h in handles:
        h.remove()
    fp32_bytes = sum(s * 4 for s in sizes)
    q_bytes = sum(s * a_bits / 8 for s in sizes) + 8 * len(sizes)
    return fp32_bytes, q_bytes

def calibrate(model, loader, num_batches=20):
    ranges = {}   # layer -> [min, max]
    def make_hook(layer):
        def hook(module, inputs):
            x = inputs[0]
            lo, hi = x.min().item(), x.max().item()
            if layer not in ranges:
                ranges[layer] = [lo, hi]
            else:
                ranges[layer][0] = min(ranges[layer][0], lo)
                ranges[layer][1] = max(ranges[layer][1], hi)
        return hook
    handles = []
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            handles.append(layer.register_forward_pre_hook(make_hook(layer)))
    model.eval()
    with torch.no_grad():
        for i, (images, labels) in enumerate(loader):
            if i >= num_batches:
                break
            model(images)
    for h in handles:
        h.remove()
    return ranges

def pack_weights(q, bits):
    vals = (q.round().long().flatten() + 2**(bits - 1)).numpy().astype(np.uint8)
    shifts = np.arange(bits)
    bitmat = ((vals[:, None] >> shifts) & 1).astype(np.uint8)
    return np.packbits(bitmat.flatten())

def unpack_weights(packed, bits, n):
    flat = np.unpackbits(packed)[: n * bits]
    bitmat = flat.reshape(n, bits)
    vals = bitmat.dot(1 << np.arange(bits))
    return torch.tensor(vals.astype(np.int64) - 2**(bits - 1))

def add_activation_quantization(model, ranges, bits):
    def make_hook(lo, hi):
        def hook(module, inputs):
            return (quantize_activation(inputs[0], bits, lo, hi),)
        return hook
    for layer in model.modules():
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            lo, hi = torch.tensor(ranges[layer][0]), torch.tensor(ranges[layer][1])
            layer.register_forward_pre_hook(make_hook(lo, hi))
    return model

def model_size_bytes(model, w_bits) :
    total = 0
    for name, p in model.named_parameters():
        if p.dim() == 4 and w_bits < 32:
            total += p.numel() * w_bits / 8
            total += 4 * p.shape[0]
        else:
            total += p.numel() * 4
    return total

class  QuantLayer(nn.Module):
    def __init__(self, layer, bits, lo, hi, a_bits):
        super().__init__()
        self.layer = layer
        self.bits, self.a_bits = bits, a_bits
        self.lo, self.hi = torch.tensor(lo), torch.tensor(hi)
    def forward(self, x):
        x = quantize_activation(x, self.a_bits, self.lo, self.hi)
        q, scale = quantize_weight(self.layer.weight, self.bits)
        w = q * scale
        if isinstance(self.layer, nn.Conv2d):
            return nn.functional.conv2d(x, w, self.layer.bias, self.layer.stride,
                                self.layer.padding, self.layer.dilation, self.layer.groups)
        return nn.functional.linear(x, w, self.layer.bias)

def make_qat_model(model, loader, w_bits, dw_bits, a_bits):
    qat = copy.deepcopy(model)
    ranges = calibrate(qat, loader)
    for name, layer in list(qat.named_modules()):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            bits = layer_bits(name, layer, w_bits, dw_bits)
            lo, hi = ranges[layer]
            qlayer = QuantLayer(layer, bits, lo, hi, a_bits)
            parent = qat
            for n in name.split(".")[:-1]:
                parent = getattr(parent, n)
            setattr(parent, name.split(".")[-1], qlayer)
    return qat

def qat_finetune(qat, loader, epochs, lr=0.005, max_batches=None):
    optimizer = torch.optim.SGD(qat.parameters(), lr=lr, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    for epoch in range(epochs):
        qat.train()
        for i, (images, labels) in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            out = qat(images)
            loss = loss_fn(out, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print("qat epoch", epoch + 1, "loss", loss.item())
    return qat



if __name__ == "__main__":
    #model = models.mobilenet_v2(num_classes=10)
    #model.features[0][0].stride = (1, 1)
    model = build_model()
    model.load_state_dict(torch.load("baseline_v1.pt"))
    print("fp32:", evaluate(model, test_loader))

    folded = fold_bn(model)
    print("folded:", evaluate(model, test_loader))

    qat = make_qat_model(model, calib_loader, 8, 8, 8)
    print("qat model eval:", evaluate(qat, test_loader))

    qat = qat_finetune(qat, train_loader, 1, max_batches=20)
    print("qat after 20 batches:", evaluate(qat, test_loader))

    w_b, s_b, o_b = model_memory(qat)
    ov = s_b + o_b
    print("packed weights KB:", w_b / 1024, "overhead KB:", ov / 1024)
    print("total MB:", (w_b + ov) / 1e6, "ratio:", fp32_memory(model) / (w_b + ov))
    
    fp_a, q_a = activation_memory(model, 8)
    print("act fp32 KB:", fp_a / 1024, "act 8-bit KB:", q_a / 1024, "ratio:", fp_a / q_a)

    qmodel = quantize_model_weights(model, 8, 8)
    ranges = calibrate(qmodel, calib_loader)
    qmodel = add_activation_quantization(qmodel, ranges, 8)
    print("w8 a8:", evaluate(qmodel, test_loader))

    fp32_size = model_size_bytes(model, 32)
    q8_size = model_size_bytes(model, 8)
    print("fp32 MB:", fp32_size / 1e6)
    print("8-bit MB:", q8_size / 1e6)
    print("ratio:", fp32_size / q8_size)


    q = torch.randint(-3, 4, (5, 7))
    p = pack_weights(q, 3)
    r = unpack_weights(p, 3, 35).view(5, 7)
    print(torch.equal(q, r), p.nbytes)


    x = torch.randn(1, 3, 8, 8)
    print((quantize_activation(x, 8, x.min(), x.max()) - x).abs().max())   # small
    print((quantize_activation(x, 2, x.min(), x.max()) - x).abs().max())   # larger

