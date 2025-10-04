import torch

from torchinfo import summary
from models.rsnet import rsnet18
from models.resnet import ResNet
from models.cnn import CNN
from models.resnet_new import ResNet_new
from thop import profile, clever_format
from models.cnn_new import CNN_new

input_tensor = torch.randn(2, 2, 102, 62).cuda()
# model = rsnet18(input_layer=2).cuda()
# model = ResNet(input_layer=2).cuda()
# model = CNN(input_layer=2).cuda()
model = ResNet_new(input_layer=2).cuda()
# model = CNN_new(input_layer=2).cuda()
# print(model)
output, _ = model(input_tensor)
print(output.shape)
summary(model, input_size=(2, 2, 102, 62))
flops3, params3 = profile(model, inputs=(input_tensor,))
flops, params = clever_format([flops3/2, params3], '%.3f')
#
print(f"运算量：{flops}, 参数量：{params}")
