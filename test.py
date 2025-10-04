import matplotlib.pyplot as plt
import numpy as np

# 创建一些示例数据
x = np.random.rand(100)
y = np.random.rand(100)
z = np.random.rand(100)

# 创建3D图形对象
fig = plt.figure(figsize=(10, 8))
ax = fig.add_subplot(111, projection='3d')

# 绘制散点图
scatter = ax.scatter(x, y, z)

# 设置轴标签
ax.set_xlabel('X轴 - how2matplotlib.com')
ax.set_ylabel('Y轴 - how2matplotlib.com')
ax.set_zlabel('Z轴 - how2matplotlib.com')

# 设置标题
ax.set_title('基础3D散点图 - how2matplotlib.com')

plt.show()
