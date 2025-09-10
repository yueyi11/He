"""
Authors:
- Yingqi Jia (yingqij2@illinois.edu)
- Ke Liu (liuke@pku.edu.cn)
- Xiaojia Shelly Zhang (zhangxs@illinois.edu)

Sponsor:
- David C. Crawford Faculty Scholar Award from the Department of Civil and
  Environmental Engineering and Grainger College of Engineering at the
  University of Illinois

Citations:
- Jia, Y., Liu, K., Zhang, X.S., 2024. Modulate stress distribution with
  bio-inspired irregular architected materials towards optimal tissue support.
  Nature Communications 15, 4072. https://doi.org/10.1038/s41467-024-47831-2
- Jia, Y., Liu, K., Zhang, X.S., 2024. Topology optimization of irregular
  multiscale structures with tunable responses using a virtual growth rule.
  Computer Methods in Applied Mechanics and Engineering 425, 116864.
  https://doi.org/10.1016/j.cma.2024.116864
"""

from collections import Counter
import numpy as np
import pyvista

from utils.remove_repeated_nodes import remove_repeated_nodes
def compute_final_frequency(block_count, num_elem, aug_candidates, candidates):
    """This function is used to compute frequency distribution of designs."""
    reduced_list = aug_candidates.copy()
    for n, item in enumerate(reduced_list):
        reduced_list[n] = item[:item.index(" ")]
    counter = dict(Counter(reduced_list))

    frequency = np.zeros((num_elem, len(candidates)))
    k = 0
    for n, item in enumerate(candidates):
        frequency[:, n] = np.sum(block_count[:, k:k+counter[item]], axis=1)
        k += counter[item]
    frequency /= np.sum(frequency, axis=1).reshape(-1, 1)
    return frequency



# def compute_final_frequency(block_count, num_elem, aug_candidates, candidates):
#     """This function is used to compute frequency distribution of designs.加了权重"""
#     reduced_list = aug_candidates.copy()
#     for n, item in enumerate(reduced_list):
#         reduced_list[n] = item[:item.index(" ")] if " " in item else item
#     counter = dict(Counter(reduced_list))
#
#     frequency = np.zeros((num_elem, len(candidates)))
#     k = 0
#     for n, item in enumerate(candidates):
#         frequency[:, n] = np.sum(block_count[:, k:k+counter[item]], axis=1)
#         k += counter[item]
#
#     # 归一化频率
#     frequency /= np.sum(frequency, axis=1).reshape(-1, 1)
#
#     # 目标构建块的索引
#     target_indices = [candidates.index("skew"), candidates.index("v")]
#
#     # 为目标构建块分配更高的权重
#     weight_factor = 2.0  # 可以根据需要调整权重因子
#     frequency[:, target_indices] *= weight_factor
#
#     # 再次归一化，确保频率总和为 1
#     frequency /= np.sum(frequency, axis=1).reshape(-1, 1)
#
#     return frequency

def plot_microstructure_2d(full_mesh, block_lib, block_nodes, names,
                           block_size, solid=[], void=[], color="#96ADFC",
                           save_path="", fig_name="microstructure.jpg"):
    node_count = 0
    k = 0
    element_count = np.zeros(full_mesh.size, dtype=int)
    element_list, node_list = [], []
    for y in range(full_mesh.shape[0]):
        for x in range(full_mesh.shape[1]):
            block = full_mesh[y][x]
            parent = block[:block.index(" ")]
            index = names.tolist().index(block)

            elements = block_lib[parent]["elements"].copy()
            elements[:, 1:] += node_count
            nodes = block_nodes[index].copy()

            nodes[:, 0] += block_size * x
            nodes[:, 1] -= block_size * y  # Note here it should minus
            node_count += nodes.shape[0]

            element_list.extend(elements.tolist())
            node_list.extend(nodes.tolist())

            element_count[k] = elements.shape[0]
            k += 1

    elements = np.array(element_list)
    nodes = np.array(node_list)
    nodes, elements = remove_repeated_nodes(nodes, elements[:, 1:], precision=6)
    elements = np.hstack((
        np.full((elements.shape[0], 1), elements.shape[1]), elements,
    )).astype(int)
    cell_types = np.full(elements.shape[0], 9, dtype=int)

    pyvista.OFF_SCREEN = True
    pyvista.set_plot_theme("document")
    # pyvista.start_xvfb()
    figsize = 2000
    plotter = pyvista.Plotter(window_size=[figsize, figsize])
    grid = pyvista.UnstructuredGrid(elements, cell_types, nodes)
    plotter.add_mesh(grid, color=color, lighting=True,
                     show_edges=False, show_scalar_bar=False)

    plotter.background_color = "white"
    plotter.view_xy()
    plotter.show_axes()

    plotter.screenshot(save_path+fig_name, window_size=[figsize, figsize])
    plotter.close()


    return elements, cell_types, nodes, element_count



# def plot_microstructure_2d(full_mesh, block_lib, block_nodes, names,
#                            block_size, solid=[], void=[], color="",
#                            save_path="", fig_name="microstructure.jpg"):  # 不同构建块不同颜色
#     node_count = 0
#     k = 0
#     element_count = np.zeros(full_mesh.size, dtype=int)
#     element_list, node_list, block_colors = [], [], []  # 新增 block_colors 用于存储每个块的颜色
#
#     # 定义颜色映射字典
#     color_map = {
#         "cross": "#FF0000",  # Red
#         "line": "#00FF00",  # Green
#         "t": "#0000FF",  # Blue
#         "corner": "#FFFF00",  # Yellow
#         "sine_cross": "#8f212b", # red1
#         "sine_t": "#515183"
#     }
#     # pyvista.start_xvfb()
#     for y in range(full_mesh.shape[0]):
#         for x in range(full_mesh.shape[1]):
#             block = full_mesh[y][x]
#             parent = block[:block.index(" ")]  # 获取块的标识符
#             index = names.tolist().index(block)
#
#             # 获取块的元素和节点数据
#             elements = block_lib[parent]["elements"].copy()
#             elements[:, 1:] += node_count
#             nodes = block_nodes[index].copy()
#
#             # 调整节点位置
#             nodes[:, 0] += block_size * x
#             nodes[:, 1] -= block_size * y
#             node_count += nodes.shape[0]
#
#             # 将当前块的元素和节点添加到全局列表中
#             element_list.extend(elements.tolist())
#             node_list.extend(nodes.tolist())
#
#             # 记录当前块的元素数量
#             element_count[k] = elements.shape[0]
#             k += 1
#
#             # 获取当前块的颜色
#             block_color = color_map.get(parent, color)  # 默认为指定的颜色
#
#             # 为每个元素分配颜色
#             block_colors.extend([block_color] * elements.shape[0])  # 为每个元素设置颜色
#
#     # 转换元素和节点数据为 numpy 数组
#     elements = np.array(element_list)
#     nodes = np.array(node_list)
#     nodes, elements = remove_repeated_nodes(nodes, elements[:, 1:], precision=6)
#     elements = np.hstack((
#         np.full((elements.shape[0], 1), elements.shape[1]), elements,
#     )).astype(int)
#     cell_types = np.full(elements.shape[0], 9, dtype=int)
#
#     # 创建网格
#     grid = pyvista.UnstructuredGrid(elements, np.full(elements.shape[0], 9, dtype=int), nodes)
#
#     # 将颜色数据作为 cell_data 传递给网格
#     grid.cell_data["colors"] = np.array(block_colors)
#     plotter = pyvista.Plotter(window_size=[2000, 2000], off_screen=True)
#
#     # 绘制时根据 cell_data 的颜色显示网格
#     plotter.add_mesh(grid, scalars="colors", lighting=True, show_edges=False, show_scalar_bar=False)
#
#     # 设置背景色和坐标轴
#     plotter.background_color = "white"
#     plotter.view_xy()
#     plotter.show_axes()
#
#     # 保存截图
#     plotter.screenshot(save_path + fig_name, window_size=[2000, 2000])
#     plotter.close()
#
#     return elements, cell_types, nodes, element_count  # 返回元素和节点数据

# import numpy as np
# import pyvista
# import matplotlib.colors as mcolors  # 新增，用于 hex → RGB
#
#
# def plot_microstructure_2d(full_mesh, block_lib, block_nodes, names,
#                            block_size, solid=[], void=[], color="",
#                            save_path="", fig_name="microstructure.jpg"):  # 不同构建块不同颜色
#     node_count = 0
#     k = 0
#     element_count = np.zeros(full_mesh.size, dtype=int)
#     element_list, node_list, block_colors = [], [], []  # block_colors 存储 RGB
#
#     # 定义颜色映射字典（hex 格式）
#     color_map = {
#         "cross": "#B23A48",  # Red
#         "line": "#5C6BC0",  # blue
#         "t": "#4CAF50",  # green
#         "corner": "#A1887F",  # Yellow
#         "sine_cross": "#8D6E63",  # 棕色
#         "sine_t": "#515183",
#         "skew": "#96ADFC"
#     }
#
#     for y in range(full_mesh.shape[0]):
#         for x in range(full_mesh.shape[1]):
#             block = full_mesh[y][x]
#             parent = block[:block.index(" ")]  # 获取块的标识符
#             index = names.tolist().index(block)
#
#             # 获取块的元素和节点数据
#             elements = block_lib[parent]["elements"].copy()
#             elements[:, 1:] += node_count
#             nodes = block_nodes[index].copy()
#
#             # 调整节点位置
#             nodes[:, 0] += block_size * x
#             nodes[:, 1] -= block_size * y
#             node_count += nodes.shape[0]
#
#             # 将当前块的元素和节点添加到全局列表中
#             element_list.extend(elements.tolist())
#             node_list.extend(nodes.tolist())
#
#             # 记录当前块的元素数量
#             element_count[k] = elements.shape[0]
#             k += 1
#
#             # 获取当前块的颜色（hex 转换为 RGB）
#             block_color = color_map.get(parent, color)  # 默认为指定的颜色
#             rgb_color = mcolors.to_rgb(block_color)  # 转换为 (R,G,B) [0-1]
#
#             # 为每个元素分配 RGB 颜色
#             block_colors.extend([rgb_color] * elements.shape[0])
#
#     # 转换元素和节点数据为 numpy 数组
#     elements = np.array(element_list)
#     nodes = np.array(node_list)
#     nodes, elements = remove_repeated_nodes(nodes, elements[:, 1:], precision=6)
#     elements = np.hstack((
#         np.full((elements.shape[0], 1), elements.shape[1]), elements,
#     )).astype(int)
#     cell_types = np.full(elements.shape[0], 9, dtype=int)
#
#     # 创建网格
#     grid = pyvista.UnstructuredGrid(elements, np.full(elements.shape[0], 9, dtype=int), nodes)
#
#     # 将颜色数据作为 cell_data 传递给网格 (N,3) RGB
#     block_colors = np.array(block_colors)
#     grid.cell_data["colors"] = block_colors
#
#     plotter = pyvista.Plotter(window_size=[2000, 2000], off_screen=True)
#
#     # 使用 rgb=True 直接显示 RGB 颜色
#     plotter.add_mesh(grid, scalars=block_colors, rgb=True, lighting=True,
#                      show_edges=False, show_scalar_bar=False)
#
#     # 设置背景色和坐标轴
#     plotter.background_color = "white"
#     plotter.view_xy()
#     plotter.show_axes()
#
#     # 保存截图
#     plotter.screenshot(save_path + fig_name, window_size=[2000, 2000])
#     plotter.close()
#
#     return elements, cell_types, nodes, element_count  # 返回元素和节点数据


'''full_mesh = np.array([["corner", "cross"], ["block3", "block4"]])
block_lib = {
    "corner": {"elements": np.array([[4, 0, 5, 4, 1],[4, 4, 5, 3, 2]])},
    "cross": {"elements": np.array([ [4, 0, 1, 2, 3],
                [4, 0, 4, 5, 1],
                [4, 1, 6, 7, 2],
                [4, 3, 2, 8, 9],
                [4, 0, 3, 10, 11]])},
    "block3": {"elements": np.array([[13, 14, 15], [16, 17, 18]])},
    "block4": {"elements": np.array([[19, 20, 21], [22, 23, 24]])},
}
block_nodes = [
    np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
    np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
    np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
    np.array([[0, 0], [1, 0], [0, 1], [1, 1]]),
]
names = ["block1", "block2", "block3", "block4"]
block_size = 1.0

# 调用函数
elements, cell_types, nodes, element_count = plot_microstructure_2d(
    full_mesh, block_lib, block_nodes, names, block_size
)

print('Hello world')

def plot_microstructure_3d(full_mesh, block_lib, block_nodes, names,
                           block_size, solid=[], void=[], color="#96ADFC",
                           save_path="", fig_name="microstructure.jpg"):
    node_count = 0
    k = 0
    element_count = np.zeros(full_mesh.size, dtype=int)
    element_list, node_list = [], []

    for z in range(full_mesh.shape[0]):
        for y in range(full_mesh.shape[1]):
            for x in range(full_mesh.shape[2]):
                block = full_mesh[z][y][x]
                parent = block[:block.index(" ")]
                index = names.tolist().index(block)

                elements = block_lib[parent]["elements"].copy()
                elements[:, 1:] += node_count
                nodes = block_nodes[index].copy()

                nodes[:, 0] -= block_size * x  # Note here it should minus
                nodes[:, 1] += block_size * y
                nodes[:, 2] += block_size * z
                node_count += nodes.shape[0]

                element_list.extend(elements.tolist())
                node_list.extend(nodes.tolist())

                element_count[k] = elements.shape[0]
                k += 1

    elements = np.array(element_list)
    nodes = np.array(node_list)
    nodes, elements = remove_repeated_nodes(nodes, elements[:, 1:], precision=6)
    elements = np.hstack((
        np.full((elements.shape[0], 1), elements.shape[1]), elements,
    )).astype(int)
    cell_types = np.full(elements.shape[0], 12, dtype=int)

    pyvista.OFF_SCREEN = True
    pyvista.set_plot_theme("document")
    pyvista.start_xvfb()
    figsize = 2000
    plotter = pyvista.Plotter(window_size=[figsize, figsize])
    grid = pyvista.UnstructuredGrid(elements, cell_types, nodes)
    plotter.add_mesh(grid, color=color, lighting=True,
                     show_edges=False, show_scalar_bar=False)

    plotter.background_color = "white"
    plotter.show_axes()

    plotter.screenshot(save_path+fig_name, window_size=[figsize, figsize])
    plotter.close()

    return elements, cell_types, nodes, element_count'''

def plot_microstructure_3d(full_mesh, block_lib, block_nodes, names,
                           block_size, solid=[], void=[], color="#96ADFC",
                           save_path="", fig_name="microstructure.jpg"):
    node_count = 0
    k = 0
    element_count = np.zeros(full_mesh.size, dtype=int)
    element_list, node_list = [], []

    for z in range(full_mesh.shape[0]):
        for y in range(full_mesh.shape[1]):
            for x in range(full_mesh.shape[2]):
                block = full_mesh[z][y][x]
                parent = block[:block.index(" ")]
                index = names.tolist().index(block)

                elements = block_lib[parent]["elements"].copy()
                elements[:, 1:] += node_count
                nodes = block_nodes[index].copy()

                nodes[:, 0] -= block_size * x  # Note here it should minus
                nodes[:, 1] += block_size * y
                nodes[:, 2] += block_size * z
                node_count += nodes.shape[0]

                element_list.extend(elements.tolist())
                node_list.extend(nodes.tolist())

                element_count[k] = elements.shape[0]
                k += 1

    elements = np.array(element_list)
    nodes = np.array(node_list)
    nodes, elements = remove_repeated_nodes(nodes, elements[:, 1:], precision=6)
    elements = np.hstack((
        np.full((elements.shape[0], 1), elements.shape[1]), elements,
    )).astype(int)
    cell_types = np.full(elements.shape[0], 12, dtype=int)

    pyvista.OFF_SCREEN = True
    pyvista.set_plot_theme("document")
    # pyvista.start_xvfb()
    figsize = 2000
    plotter = pyvista.Plotter(window_size=[figsize, figsize])
    grid = pyvista.UnstructuredGrid(elements, cell_types, nodes)
    plotter.add_mesh(grid, color=color, lighting=True,
                     show_edges=False, show_scalar_bar=False)

    plotter.background_color = "white"
    plotter.show_axes()

    plotter.screenshot(save_path+fig_name, window_size=[figsize, figsize])
    plotter.close()

    return elements, cell_types, nodes, element_count

def plot_microstructure_gif(fill_sequence, elements, cell_types, nodes,
                            element_count, dim=3, color="#96ADFC",
                            save_path="", gif_name="microstructure.gif"):
    pyvista.OFF_SCREEN = True
    pyvista.set_plot_theme("document")
    # pyvista.start_xvfb()
    figsize = 2000
    plotter = pyvista.Plotter(window_size=[figsize, figsize])

    fill_sequence = fill_sequence.astype(int)
    start = np.sum(element_count[:fill_sequence[0]]).astype(int)
    end = np.sum(element_count[:fill_sequence[0]+1]).astype(int)
    elem_list = np.arange(start, end).tolist()
    grid = pyvista.UnstructuredGrid(
        elements[elem_list], cell_types[elem_list], nodes)
    plotter.add_mesh(grid, color=color, lighting=True, show_edges=False,
                     show_scalar_bar=False, name="mesh_actor")
    plotter.background_color = "white"
    if dim == 2:
        plotter.view_xy()
    plotter.open_gif(save_path+gif_name, framerate=24)
    plotter.write_frame()

    for n in fill_sequence[1:]:
        start = np.sum(element_count[:n]).astype(int)
        end = np.sum(element_count[:n+1]).astype(int)
        elem_list.extend(np.arange(start, end).tolist())
        grid = pyvista.UnstructuredGrid(
            elements[elem_list], cell_types[elem_list], nodes)
        plotter.add_mesh(grid, color=color, lighting=True,
                         show_edges=False, show_scalar_bar=False,
                         name="mesh_actor")
        plotter.write_frame()
    plotter.close()
