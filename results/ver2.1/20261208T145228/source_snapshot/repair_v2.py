from pathlib import Path
import shutil
import re
root=Path(__file__).resolve().parent
old=root.parent/'earlybird-ts-research-v1.1'
for folder in ('utils','training','earlybird','pruning','evaluation','analysis'):
    for p in (old/folder).glob('*.py'):
        shutil.copy2(p,root/folder/p.name)
for src,dst in [('cifar_experiment.py','mnist_experiment.py'),('cifar_compaction_experiment.py','mnist_compaction_experiment.py')]:
    s=(old/src).read_text(encoding='utf-8')
    for a,b in [('cifar_experiment','mnist_experiment'),('data.cifar10','data.mnist'),('data/cifar10','data/mnist'),('models.cifar_vgg','models.mnist_lenet'),('create_vgg16_bn','create_lenet_bn'),('structurally_prune_vgg16','structurally_prune_lenet'),('estimate_vgg16','estimate_lenet'),('CIFAR VGG16-BN','MNIST LeNet-BN'),('CIFAR-10','MNIST'),('Ver.1.1','Ver.2.0'),('v1_1','v2_0'),('(1, 3, 32, 32)','(1, 1, 32, 32)')]: s=s.replace(a,b)
    s=s.replace('deterministic=False','deterministic=bool(config.get("reproducibility", {}).get("deterministic", True))')
    if src=='cifar_compaction_experiment.py':
        start=s.index('    relative = config["ts"]["relative_to_tm"]',s.index('def run_compaction_suite'))
        end=s.index('    modes =',start)
        s=s[:start]+'''    # Keep requested offsets explicit; clamp to a valid transition boundary.
    epochs = int(config["experiment"]["epochs"])
    conditions = {f"C{i+1}_tm_{offset:+d}": max(1, min(epochs-1, tm+offset))
                  for i, offset in enumerate(config["ts"]["offsets"])}
'''+s[end:]
    (root/dst).write_text(s,encoding='utf-8')
p=root/'models/mnist_lenet.py'
s=p.read_text()
for a,b in [('def _init_(', 'def __init__('),('super()._init_()', 'super().__init__()'),('BatchNoam2d','BatchNorm2d'),('self.module()','self.modules()'),('def foward','def forward'),('self.flatten(1)','x.flatten(1)'),('structrally_prune_lenet','structurally_prune_lenet'),('track_running_states','track_running_stats'),('MNISTLeNetBN._new_','MNISTLeNetBN.__new__'),('nn.Module._init_','nn.Module.__init__')]: s=s.replace(a,b)
s=s.replace('parameter_slices[f"{conv_name}.bias"] = ((0, output_idx),)\n            conv =','parameter_slices[f"{bn_name}.bias"] = ((0, output_idx),)\n            conv =')
start=s.index('    last_idx = input_idx.to(model.classifier.weight.device)')
end=s.index('    if return_parameter_slices:',start)
s=s[:start]+'''    first = model.classifier[0]
    last_idx = flatten_channel_indices(input_idx, 25).to(first.weight.device)
    channel_indices["classifier.0.input"] = last_idx.detach().cpu()
    parameter_slices["classifier.0.weight"] = ((1, last_idx),)
    parameter_slices["classifier.0.bias"] = ()
    compact.classifier = copy.deepcopy(model.classifier)
    linear = nn.Linear(last_idx.numel(), first.out_features, bias=True).to(first.weight.device, first.weight.dtype)
    with torch.no_grad():
        linear.weight.copy_(first.weight.index_select(1, last_idx))
        linear.bias.copy_(first.bias)
    compact.classifier[0] = linear
'''+s[end:]
s+='\n\ndef flatten_channel_indices(indices, spatial_size=25):\n    return (indices[:, None] * spatial_size + torch.arange(spatial_size, device=indices.device)).flatten()\n'
p.write_text(s)
p=root/'data/mnist.py'; s=p.read_text().replace('((0.1307), (0.3081))','((0.1307,), (0.3081,))').replace('eval_transform = ([transforms.ToTensor(), normalize])','eval_transform = transforms.Compose([transforms.Pad(2), transforms.ToTensor(), normalize])'); p.write_text(s)
p=root/'configs/default.yaml'; s=p.read_text().replace('epochs: 14','epochs: 30').replace('kwargs: 64','kwargs: {batch_size: 64}'); p.write_text(s)
for name in ('earlybird.yaml','ts_compaction.yaml'):
    s=(old/'configs'/name).read_text().replace('[1, 3, 32, 32]','[1, 1, 32, 32]')
    if name=='ts_compaction.yaml':
        start=s.index('ts:\n'); end=s.index('compaction:',start)
        s=s[:start]+'ts:\n  offsets: [-10, -5, 0, 5, 10]\n  boundary_policy: clamp_to_1_through_epochs_minus_1\n'+s[end:]
        s+='\ndata:\n  root: .cache/mnist\n'
    (root/'configs'/name).write_text(s)
